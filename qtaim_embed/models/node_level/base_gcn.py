# baseline GNN model for node-level regression
import logging
from copy import deepcopy
import numpy as np

logger = logging.getLogger(__name__)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import lr_scheduler

import pytorch_lightning as pl
from torch_geometric.nn import HeteroConv, GATConv
from torch_geometric.data import HeteroData
from torchmetrics.wrappers import MultioutputWrapper
import torchmetrics

from qtaim_embed.utils.models import _split_batched_output, get_layer_args
from qtaim_embed.models.layers import (
    GraphConvDropoutBatch,
    ResidualBlock,
    UnifySize,
    EDGE_TYPE_MAP,
)
from qtaim_embed.models.encoders import attach_encoder, check_encoder_hparams, encode_atom_inputs
from qtaim_embed.models.layers_dense import DenseHeteroBatch, DenseResidualBlock, to_dense_hetero
from qtaim_embed.models.node_level.vector_head import AtomVectorHead
from qtaim_embed.models.metrics import EpochLoss
from qtaim_embed.models.optim import build_adam
import torch.autograd.profiler as profiler

from typing import List, Tuple, Dict, Optional


class GCNNodePred(pl.LightningModule):
    """
    Basic GNN model for node-level regression
    Takes
        atom_input_size: int, dimension of atom features
        bond_input_size: int, dimension of bond features
        global_input_size: int, dimension of global features
        target_dict: dict, dictionary of targets
        n_conv_layers: int, number of convolution layers
        conv_fn: str "GraphConvDropoutBatch"
        dropout: float, dropout rate
        batch_norm: bool, whether to use batch norm
        activation: str, activation function
        bias: bool, whether to use bias
        norm: str, normalization type
        aggregate: str, aggregation type
        lr: float, learning rate
        scheduler_name: str, scheduler type
        weight_decay: float, weight decay
        lr_plateau_patience: int, patience for lr scheduler
        lr_scale_factor: float, scale factor for lr scheduler
        loss_fn: str, loss function
        resid_n_graph_convs: int, number of graph convolutions per residual block
        scalers: list, list of scalers applied to each node type
        encoder_fn: str, optional 3D encoder ("none", "schnet", "dimenetpp",
            "equivariant"); requires atom.pos/atom.z on the graphs and
            compiled=False. Output is concatenated onto atom features ahead
            of UnifySize.
        encoder_hidden: int, encoder output width added to the atom input dim
        encoder_cutoff: float, radius-graph cutoff in Angstrom
        encoder_n_interactions: int, number of encoder interaction blocks
        encoder_num_gaussians: int, schnet RBF size
        encoder_num_radial: int, dimenetpp/equivariant radial basis size
        encoder_lmax: int, max spherical harmonic l (equivariant only)
        encoder_max_neighbors: int, nearest-neighbor cap (dimenetpp only)
        encoder_tp: str, equivariant tensor product, "channelwise" (default) or "fully_connected"
        encoder_max_z: int, atomic-number embedding rows in the encoder (119 covers the table)
        dense_grid: int, ResidualBlockDense pads molecules to multiples of this many atoms/bonds
        bn_before_activation: bool, conv -> BN -> activation -> dropout instead of BN last (see docs/research/2026-09-tm-react-eval-divergence.md)
        global_aggr: str, "sum" (GraphConv add) or "mean" for the a2g / b2g relations into the global node
        compile_mode: str, torch.compile mode for the dense conv stack: "reduce-overhead" (CUDA graphs, default) or "default" (plain inductor; required with accumulate_grad_batches > 1, whose accumulated .grad tensors alias CUDA-graph outputs)
        vector_targets: list of str, names of per-atom vector targets read from atom.vec_labels (N, n_targets, 3), in stored order; empty (default) builds no vector head. Needs encoder_fn "equivariant" with encoder_lmax >= 1 and conv_fn "GraphConvDropoutBatch"
        vector_scales: list of float, one positive scale per vector target; the loss compares prediction and label / scale (no mean shift, which would break equivariance)
        vector_columns: list of int, column of atom.vec_labels for each vector target; None (default) means the stored columns are exactly the targets, in order. Needed to train on a subset of the stored targets
        vector_loss_weight: float, weight of the vector loss added to the scalar loss
        monitor: str, metric the LR scheduler steps on and the train script checkpoints on; None (default) means "val_loss" with vector_targets (scalar + vector loss) and "val_mae" without (scalar heads only, as before)
        vector_head_hidden: int, hidden width of the vector head's gate MLP

    """

    def __init__(
        self,
        atom_input_size: int = 12,
        bond_input_size: int = 8,
        global_input_size: int = 3,
        n_conv_layers: int = 3,
        target_dict: Dict[str, List[str]] = {"atom": "extra_feat_bond_esp_total"},
        conv_fn: str = "GraphConvDropoutBatch",
        resid_n_graph_convs: Optional[int] = None,
        dropout: float = 0.2,
        batch_norm: bool = True,
        activation: Optional[str] = None,
        bias: bool = True,
        norm: str = "both",
        aggregate: str = "sum",
        lr: float = 1e-3,
        embedding_size: int = 16,
        hidden_size: int = 128,
        num_heads_gat: int = 4,
        dropout_feat_gat: float = 0.2,
        dropout_attn_gat: float = 0.2,
        residual_gat: bool = True,
        scheduler_name: str = "reduce_on_plateau",
        weight_decay: float = 0.0,
        lr_plateau_patience: int = 5,
        lr_scale_factor: float = 0.5,
        loss_fn: str = "mse",
        compiled: bool = False,
        encoder_fn: str = "none",
        encoder_hidden: int = 64,
        encoder_cutoff: float = 5.0,
        encoder_n_interactions: int = 3,
        encoder_num_gaussians: int = 50,
        encoder_num_radial: int = 6,
        encoder_lmax: int = 1,
        encoder_max_neighbors: int = 16,
        encoder_tp: str = "channelwise",
        encoder_max_z: int = 119,
        dense_grid: int = 16,
        bn_before_activation: bool = False,
        global_aggr: str = "sum",
        compile_mode: str = "reduce-overhead",
        vector_targets: Optional[List[str]] = None,
        vector_scales: Optional[List[float]] = None,
        vector_loss_weight: float = 1.0,
        vector_head_hidden: int = 128,
        vector_columns: Optional[List[int]] = None,
        monitor: Optional[str] = None,
    ):
        super().__init__()
        self.learning_rate = lr

        if "atom" not in target_dict or target_dict["atom"] == []:
            target_dict["atom"] = [None]
        if "bond" not in target_dict or target_dict["bond"] == []:
            target_dict["bond"] = [None]
        if "global" not in target_dict or target_dict["global"] == []:
            target_dict["global"] = [None]

        output_dims = 0
        # print("target dict", target_dict)
        for k, v in target_dict.items():
            if v != [None]:
                output_dims += len(v)

        assert conv_fn in ["GraphConvDropoutBatch", "ResidualBlock", "ResidualBlockDense", "GATConv"], (
            "conv_fn must be either GraphConvDropoutBatch, GATConv or ResidualBlock"
            + f"but got {conv_fn}"
        )

        if conv_fn in ("ResidualBlock", "ResidualBlockDense"):
            assert resid_n_graph_convs is not None, (
                "resid_n_graph_convs must be specified for ResidualBlock"
                + f"but got {resid_n_graph_convs}"
            )

        check_encoder_hparams(encoder_fn, compiled, conv_fn)

        vector_targets = list(vector_targets or [])
        vector_scales = [float(s) for s in (vector_scales or [])]
        if vector_targets:
            assert encoder_fn == "equivariant" and encoder_lmax >= 1, (
                "vector_targets need encoder_fn='equivariant' with encoder_lmax >= 1, "
                f"got encoder_fn={encoder_fn!r}, encoder_lmax={encoder_lmax}"
            )
            assert conv_fn == "GraphConvDropoutBatch", (
                f"vector_targets are implemented for conv_fn='GraphConvDropoutBatch', got {conv_fn!r}"
            )
            assert len(vector_scales) == len(vector_targets) and all(s > 0 for s in vector_scales), (
                f"vector_scales must hold one positive scale per vector target, got {vector_scales}"
            )
            assert vector_columns is None or (
                len(vector_columns) == len(vector_targets) and all(c >= 0 for c in vector_columns)
            ), f"vector_columns must hold one column index per vector target, got {vector_columns}"

        # resolved in place: save_hyperparameters() below records the init locals
        monitor = monitor or ("val_loss" if vector_targets else "val_mae")

        params = {
            "atom_input_size": atom_input_size,
            "bond_input_size": bond_input_size,
            "global_input_size": global_input_size,
            "conv_fn": conv_fn,
            "target_dict": target_dict,
            "output_dims": output_dims,
            "dropout": dropout,
            "batch_norm_tf": batch_norm,
            "activation": activation,
            "bias": bias,
            "norm": norm,
            "aggregate": aggregate,
            "n_conv_layers": n_conv_layers,
            "lr": lr,
            "weight_decay": weight_decay,
            "lr_plateau_patience": lr_plateau_patience,
            "lr_scale_factor": lr_scale_factor,
            "scheduler_name": scheduler_name,
            "loss_fn": loss_fn,
            "num_heads": num_heads_gat,
            "feat_drop": dropout_feat_gat,
            "attn_drop": dropout_attn_gat,
            "residual": residual_gat,
            "resid_n_graph_convs": resid_n_graph_convs,
            "hidden_size": hidden_size,
            "embedding_size": embedding_size,
            "compiled": compiled,
            "encoder_fn": encoder_fn,
            "encoder_hidden": encoder_hidden,
            "encoder_cutoff": encoder_cutoff,
            "encoder_n_interactions": encoder_n_interactions,
            "encoder_num_gaussians": encoder_num_gaussians,
            "encoder_num_radial": encoder_num_radial,
            "encoder_lmax": encoder_lmax,
            "encoder_max_neighbors": encoder_max_neighbors,
            "encoder_tp": encoder_tp,
            "encoder_max_z": encoder_max_z,
            "dense_grid": dense_grid,
            "bn_before_activation": bn_before_activation,
            "global_aggr": global_aggr,
            "compile_mode": compile_mode,
            "vector_targets": vector_targets,
            "vector_scales": vector_scales,
            "vector_loss_weight": vector_loss_weight,
            "vector_head_hidden": vector_head_hidden,
            "vector_columns": None if vector_columns is None else [int(c) for c in vector_columns],
            "monitor": monitor,
        }

        self.hparams.update(params)
        self.save_hyperparameters()

        # convert string activation to function
        # checkpoints store the module (not the name) because hparams is
        # mutated after save_hyperparameters; accept both on reload
        if isinstance(self.hparams.activation, str):
            self.hparams.activation = getattr(torch.nn, self.hparams.activation)()

        self.encoder, encoder_width = attach_encoder(self.hparams)

        input_size = {
            "atom": self.hparams.atom_input_size + encoder_width,
            "bond": self.hparams.bond_input_size,
            "global": self.hparams.global_input_size,
        }

        self.embedding = UnifySize(
            input_dim=input_size,
            output_dim=self.hparams.embedding_size,
        )

        self.conv_layers = nn.ModuleList()

        # All short edge type names used for building HeteroConv dicts
        edge_types = ["a2b", "b2a", "a2g", "g2a", "b2g", "g2b", "a2a", "b2b", "g2g"]

        if self.hparams.conv_fn == "GraphConvDropoutBatch":
            for i in range(self.hparams.n_conv_layers):
                embedding_in = True
                layer_args = get_layer_args(
                    self.hparams,
                    i,
                    activation=self.hparams.activation,
                    embedding_in=embedding_in,
                )

                conv_dict = {
                    EDGE_TYPE_MAP[et]: GraphConvDropoutBatch(**layer_args[et])
                    for et in edge_types
                }
                self.conv_layers.append(
                    HeteroConv(conv_dict, aggr=self.hparams.aggregate)
                )

        elif self.hparams.conv_fn in ("ResidualBlock", "ResidualBlockDense"):
            block_cls = (
                DenseResidualBlock
                if self.hparams.conv_fn == "ResidualBlockDense"
                else ResidualBlock
            )
            layer_tracker = 0

            while layer_tracker < self.hparams.n_conv_layers:
                if (
                    layer_tracker + self.hparams.resid_n_graph_convs
                    > self.hparams.n_conv_layers - 1
                ):
                    # print("triggered output_layer args")
                    layer_ind = -1
                else:
                    layer_ind = layer_tracker

                layer_args = get_layer_args(
                    self.hparams,
                    layer_ind,
                    embedding_in=True,
                    activation=self.hparams.activation,
                )

                output_block = False

                if layer_ind == -1:
                    output_block = True

                self.conv_layers.append(
                    block_cls(
                        layer_args,
                        resid_n_graph_convs=self.hparams.resid_n_graph_convs,
                        aggregate=self.hparams.aggregate,
                        output_block=output_block,
                    )
                )

                layer_tracker += self.hparams.resid_n_graph_convs

        elif self.hparams.conv_fn == "GATConv":
            for i in range(self.hparams.n_conv_layers):

                layer_args = get_layer_args(
                    self.hparams,
                    i,
                    activation=self.hparams.activation,
                    embedding_in=True,
                )

                conv_dict = {
                    EDGE_TYPE_MAP[et]: GATConv(**layer_args[et])
                    for et in edge_types
                }
                self.conv_layers.append(
                    HeteroConv(conv_dict, aggr=self.hparams.aggregate)
                )

        self.conv_layers = nn.ModuleList(self.conv_layers)
        self._dense_blocks_fn = self._run_dense_blocks
        # print(self.conv_layers)
        self.vector_head = None
        if self.hparams.vector_targets:
            n_vec = len(self.hparams.vector_targets)
            # gate input: the atom state entering the last conv layer
            state_size = (
                self.hparams.hidden_size
                if self.hparams.n_conv_layers > 1
                else self.hparams.embedding_size
            )
            self.vector_head = AtomVectorHead(
                state_size, self.hparams.encoder_hidden, n_vec, self.hparams.vector_head_hidden
            )
            self.register_buffer(
                "vector_scale", torch.tensor(self.hparams.vector_scales, dtype=torch.float32)
            )
            # rank-synced epoch statistics, all as sums: the scalar loss times the
            # label rows of its batch and those rows, and per vector target the
            # squared and absolute scaled errors and the number of labelled atoms.
            # The epoch values are then means over label rows and over labelled
            # atoms, whatever the size and label coverage of each batch.
            # nan_strategy="disable": a NaN loss must reach the epoch value. The
            # default drops the NaN update while the atom count is still added,
            # which would log a diverged vector head as loss 0 and let val_loss
            # pick that epoch. No MeanMetric here: with "disable" it ignores its
            # weights (torchmetrics 1.9.0).
            kinds = ["charge_sum", "charge_cnt"]
            kinds += [f"{kind}{t}" for t in range(n_vec) for kind in ("sse", "sae", "cnt")]
            self.vec_metrics = torch.nn.ModuleDict(
                {
                    f"{kind}_{m}": torchmetrics.SumMetric(nan_strategy="disable")
                    for m in ("train", "val", "test")
                    for kind in kinds
                }
            )
        self.target_dict = target_dict

        self.loss = self.loss_function()

        logger.debug("Number of output dims: %d", output_dims)

        # create multioutput wrapper for metrics
        self.train_r2 = MultioutputWrapper(
            torchmetrics.R2Score(), num_outputs=output_dims
        )
        self.train_torch_l1 = MultioutputWrapper(
            torchmetrics.MeanAbsoluteError(), num_outputs=output_dims
        )
        self.train_torch_mse = MultioutputWrapper(
            torchmetrics.MeanSquaredError(squared=False), num_outputs=output_dims
        )
        self.val_r2 = MultioutputWrapper(
            torchmetrics.R2Score(), num_outputs=output_dims
        )
        self.val_torch_l1 = MultioutputWrapper(
            torchmetrics.MeanAbsoluteError(), num_outputs=output_dims
        )
        self.val_torch_mse = MultioutputWrapper(
            torchmetrics.MeanSquaredError(squared=False), num_outputs=output_dims
        )
        self.test_r2 = MultioutputWrapper(
            torchmetrics.R2Score(), num_outputs=output_dims
        )
        self.test_torch_l1 = MultioutputWrapper(
            torchmetrics.MeanAbsoluteError(), num_outputs=output_dims
        )
        self.test_torch_mse = MultioutputWrapper(
            torchmetrics.MeanSquaredError(squared=False), num_outputs=output_dims
        )

        # Rank-synced epoch loss. The per-step {mode}_loss log stays rank-local
        # so the progress bar never sits on a collective (see shared_step); this
        # metric is all-reduced inside the epoch-end hook instead, next to the
        # other torchmetrics, and overrides that key so EarlyStopping and the
        # sweeps monitor the whole validation set rather than rank 0's shard.
        self.loss_metrics = torch.nn.ModuleDict(
            {f"m_{m}": EpochLoss() for m in ("train", "val", "test")}
        )

        if compiled and hasattr(torch.version, "hip") and torch.version.hip is not None:
            import warnings
            warnings.warn("torch.compile disabled on ROCm (no benefit, potential instability)")
            compiled = False

        if self.hparams.conv_fn == "ResidualBlockDense":
            # compile only the padded block stack: shapes are static per bucket,
            # the encoder and the padding step stay eager. Bucketed loaders
            # produce ~25 distinct shapes, above dynamo's default cache of 8.
            if compiled:
                torch._dynamo.config.cache_size_limit = max(
                    torch._dynamo.config.cache_size_limit, 64
                )
                self._dense_blocks_fn = torch.compile(
                    self._run_dense_blocks, mode=compile_mode, dynamic=False
                )
            self.forward_fn = self.compiled_forward
        else:
            self.forward_fn = (
                torch.compile(self.compiled_forward, dynamic=True)
                if compiled
                else self.compiled_forward
            )

    def compiled_forward(self, graph: HeteroData, inputs: dict) -> dict:
        """
        Forward pass with JIT compatibility
        """
        return self._forward_impl(graph, inputs)[0]

    def forward_with_vectors(self, graph: HeteroData, inputs: dict, unscale: bool = False):
        """(scalar outputs per node type, atom vectors (N, n_targets, 3)).

        The vectors are in scaled units (label / vector_scales), or in label
        units with unscale=True.
        """
        assert self.vector_head is not None, "model was built without vector_targets"
        feats, vec = self._forward_impl(graph, inputs, with_vectors=True)
        if unscale:
            vec = vec * self.vector_scale.to(vec.dtype)[None, :, None]
        return feats, vec

    def _forward_impl(self, graph: HeteroData, inputs: dict, with_vectors: bool = False):
        enc_vectors = atom_state = None
        if with_vectors:
            inputs, enc_vectors = encode_atom_inputs(self.encoder, graph, inputs, return_vectors=True)
        else:
            inputs = encode_atom_inputs(self.encoder, graph, inputs)
        feats = self.embedding(inputs)

        # Extract edge_index_dict from PyG HeteroData graph
        edge_index_dict = graph.edge_index_dict

        if self.hparams.conv_fn == "ResidualBlockDense":
            feats = self._dense_conv_stack(graph, feats)
            conv_iter = ()
        else:
            conv_iter = enumerate(self.conv_layers)
        for ind, conv in conv_iter:
            if with_vectors and ind == len(self.conv_layers) - 1:
                atom_state = feats["atom"]
            feats = conv(feats, edge_index_dict)

            if self.hparams.conv_fn == "GATConv":
                for k in list(feats.keys()):
                    v = feats[k]
                    reshape_dim = (
                        self.hparams.num_heads * self.hparams.hidden_size
                        if ind < self.hparams.n_conv_layers - 1
                        else len(self.target_dict[k])
                    )
                    feats[k] = v.reshape(-1, reshape_dim)

        filtered_feats = {}
        for k, v in feats.items():
            if self.hparams.target_dict[k] != [None]:
                filtered_feats[k] = v
        feats = filtered_feats

        vec = self.vector_head(atom_state, enc_vectors) if with_vectors else None
        return feats, vec

    def _dense_conv_stack(self, graph, feats):
        """conv_fn="ResidualBlockDense": pad to (N_b, B_b) blocks, run the blocks
        (as one compiled CUDA graph when compiled=True), return flat features."""
        # eval always runs the eager blocks (cuDNN batch norm on the valid rows,
        # no recompiles for ragged eval batches); training uses the compiled
        # CUDA graphs when compiled=True, keyed by the bucket's stamped shape
        fn = self._dense_blocks_fn if self.training else self._run_dense_blocks
        eager = fn == self._run_dense_blocks
        if not eager and self.hparams.get("compile_mode", "reduce-overhead") == "reduce-overhead":
            # new iteration for cudagraph trees: outputs of the previous replay
            # may now be overwritten (to_flat copies everything we keep)
            torch.compiler.cudagraph_mark_step_begin()
        dense = to_dense_hetero(graph, feats, grid=self.hparams.dense_grid,
                                shape=getattr(graph, "dense_shape", None), with_valid=eager)
        xa, xb, xg = fn(
            dense.x["atom"], dense.x["bond"], dense.x["global"],
            dense.inc_a2b, dense.inc_b2a, dense.mask["atom"], dense.mask["bond"],
            dense.valid["atom"] if eager else None, dense.valid["bond"] if eager else None,
        )
        return dense.to_flat({"atom": xa, "bond": xb, "global": xg})

    def _run_dense_blocks(self, xa, xb, xg, inc_a2b, inc_b2a, ma, mb, va=None, vb=None):
        # tensor-only signature so torch.compile sees static shapes per bucket
        dense = DenseHeteroBatch(x={}, mask={"atom": ma, "bond": mb}, inc_a2b=inc_a2b,
                                 inc_b2a=inc_b2a, num_graphs=xa.shape[0],
                                 valid=None if va is None else {"atom": va, "bond": vb})
        x = {"atom": xa, "bond": xb, "global": xg}
        for conv in self.conv_layers:
            x = conv(dense, x)
        return x["atom"], x["bond"], x["global"]

    def forward(self, graph: HeteroData, inputs: dict) -> dict:
        """
        Forward pass
        """
        return self.forward_fn(graph, inputs)

    def feature_at_each_layer(model, graph, feats):
        """
        Get the features at each layer before the final fully-connected layer.

        This is used for feature visualization to see how the model learns.

        Returns:
            dict: (layer_idx, feats), each feats is a list of
        """

        layer_idx = 0
        atom_feats, bond_feats, global_feats = {}, {}, {}

        feats = encode_atom_inputs(model.encoder, graph, feats)
        feats = model.embedding(feats)
        bond_feats[layer_idx] = _split_batched_output(graph, feats["bond"], "bond")
        atom_feats[layer_idx] = _split_batched_output(graph, feats["atom"], "atom")
        global_feats[layer_idx] = _split_batched_output(
            graph, feats["global"], "global"
        )

        layer_idx += 1

        # gated layer
        for layer in model.conv_layers[:-1]:
            feats = layer(graph, feats)
            # store bond feature of each molecule
            bond_feats[layer_idx] = _split_batched_output(graph, feats["bond"], "bond")

            atom_feats[layer_idx] = _split_batched_output(graph, feats["atom"], "atom")

            global_feats[layer_idx] = _split_batched_output(
                graph, feats["global"], "global"
            )
            layer_idx += 1

        return bond_feats, atom_feats, global_feats

    def shared_step(self, batch: tuple, mode: str):
        batch_graph, batch_label = batch
        logits_list = []
        labels_list = []
        # Extract node features from PyG HeteroData
        feat_dict = {ntype: batch_graph[ntype].feat for ntype in batch_graph.node_types}
        vec_pred = None
        if self.vector_head is not None:
            logits, vec_pred = self.forward_with_vectors(batch_graph, feat_dict)
        else:
            logits = self.forward(
                batch_graph, feat_dict
            )  # returns a dict of node types
        with profiler.record_function("Post Forward"):
            max_nodes = -1

            for target_type, target_list in self.hparams.target_dict.items():
                if target_list != [None] and len(target_list) > 0:
                    labels = batch_label[target_type]
                    logits_temp = logits[target_type]
                    if max_nodes < logits_temp.shape[0]:
                        max_nodes = logits_temp.shape[0]
                    logits_list.append(logits_temp)
                    labels_list.append(labels)
            logits_list = [
                F.pad(i, (0, 0, 0, max_nodes - i.shape[0])) for i in logits_list
            ]  # unify node size
            labels_list = [
                F.pad(i, (0, 0, 0, max_nodes - i.shape[0])) for i in labels_list
            ]  # unify node size

            logits = torch.cat(logits_list, dim=1)
            labels = torch.cat(labels_list, dim=1)

            # compute loss
            all_loss = self.compute_loss(logits, labels)

            # compat with older torchmetrics
            if isinstance(all_loss, list):
                all_loss = torch.stack(all_loss)

        loss = all_loss.sum()
        if vec_pred is not None:
            self.vec_metrics[f"charge_sum_{mode}"].update(loss.detach() * len(labels))
            self.vec_metrics[f"charge_cnt_{mode}"].update(len(labels))
            # a batch whose graphs all lack vector labels adds no vector loss: a
            # validation or test set without them is scored on the scalar heads
            # only, and a partly labelled train set may draw such a batch. A
            # train epoch without any vector label is an error (_epoch_vector_loss).
            if "vec_labels" in batch_graph["atom"]:
                loss = loss + self._vector_loss(vec_pred, batch_graph["atom"].vec_labels, mode)

        # log loss
        self.log(
            f"{mode}_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=len(labels),
            # rank-local on purpose: with sync_dist=True the rank-0 progress bar
            # all-reduces this value before on_*_epoch_end while the other ranks
            # are already inside the torchmetrics all-gather, and DDP deadlocks
            # (2026-09-09 smoke). The synced metrics come from torchmetrics.
            sync_dist=False,
        )
        self.loss_metrics[f"m_{mode}"].update(loss.detach(), weight=len(labels))
        self.update_metrics(logits, labels, mode)

        return loss

    def _vector_loss(self, pred, target, mode: str):
        """Weighted, masked MSE of the scaled atom vectors.

        One MSE per target over the atoms whose label is finite, summed over
        targets; a target with no labelled atom in the batch contributes 0. Also
        accumulates the per-target error sums and labelled-atom counts behind the
        epoch values logged by _log_epoch_loss.
        """
        columns = getattr(self.hparams, "vector_columns", None)
        if columns is not None:
            target = target[:, columns]
        if target.shape != pred.shape:
            raise ValueError(
                f"atom.vec_labels has shape {tuple(target.shape)} after column selection but the "
                f"model predicts {tuple(pred.shape)}; set vector_columns to pick the stored "
                f"columns of {self.hparams.vector_targets}"
            )
        target = target.to(pred.dtype)
        scale = self.vector_scale.to(pred.dtype)
        ok = torch.isfinite(target).all(dim=2)
        diff = (pred - torch.nan_to_num(target, posinf=0.0, neginf=0.0) / scale[None, :, None]) * ok.unsqueeze(2)
        n_ok = ok.sum(dim=0)
        denom = 3.0 * n_ok.clamp(min=1)
        sse = (diff**2).sum(dim=(0, 2))
        vec_loss = (sse / denom).sum()
        sae = diff.detach().abs().sum(dim=(0, 2))
        for t in range(len(self.hparams.vector_targets)):
            self.vec_metrics[f"sse{t}_{mode}"].update(sse[t].detach())
            self.vec_metrics[f"sae{t}_{mode}"].update(sae[t])
            self.vec_metrics[f"cnt{t}_{mode}"].update(n_ok[t])
        return self.hparams.vector_loss_weight * vec_loss

    def loss_function(self):
        """
        Initialize loss function
        """
        if self.hparams.loss_fn == "mse":
            # make multioutput wrapper for mse
            loss_multi = MultioutputWrapper(
                torchmetrics.MeanSquaredError(), num_outputs=self.hparams.output_dims
            )
        elif self.hparams.loss_fn == "smape":
            loss_multi = MultioutputWrapper(
                torchmetrics.SymmetricMeanAbsolutePercentageError(),
                num_outputs=self.hparams.output_dims,
            )
        elif self.hparams.loss_fn == "mae":
            loss_multi = MultioutputWrapper(
                torchmetrics.MeanAbsoluteError(), num_outputs=self.hparams.output_dims
            )
        else:
            loss_multi = MultioutputWrapper(
                torchmetrics.MeanSquaredError(), num_outputs=self.hparams.output_dims
            )

        loss_fn = loss_multi
        return loss_fn

    def compute_loss(self, target: torch.Tensor, pred: torch.Tensor):
        """
        Compute loss
        """
        return self.loss(target, pred)

    def training_step(self, batch: tuple, batch_idx: int):
        """
        Train step
        """
        with torch.profiler.record_function("Forward Train Step"):
            return self.shared_step(batch, mode="train")

    def optimizer_step(
        self,
        epoch: int,
        batch_idx: int,
        optimizer: torch.optim.Optimizer,
        optimizer_idx: int,
    ):
        """
        Optimizer step
        """
        with torch.profiler.record_function("Optimizer Step"):
            super().optimizer_step(epoch, batch_idx, optimizer, optimizer_idx)

    def validation_step(self, batch: tuple, batch_idx: int):
        """
        Val step
        """
        with torch.profiler.record_function("Forward Val Step"):
            return self.shared_step(batch, mode="val")

    def test_step(self, batch: tuple, batch_idx: int):
        with torch.profiler.record_function("Forward Test Step"):
            return self.shared_step(batch, mode="test")

    def backward(self, loss):
        with torch.profiler.record_function("Backward Pass"):
            super().backward(loss)

    def on_train_epoch_end(self):
        """
        Training epoch end
        """
        self._log_epoch_loss("train")
        r2, mae, mse = self.compute_metrics(mode="train")

        if isinstance(r2, list):
            r2 = torch.stack(r2)
        if isinstance(mae, list):
            mae = torch.stack(mae)
        if isinstance(mse, list):
            mse = torch.stack(mse)

        # get epoch number
        if self.trainer.current_epoch == 0:
            self.log("val_mae", 10000000.0, prog_bar=False, sync_dist=False)
            # same placeholder for another monitor, but only if validation has
            # not logged it (e.g. check_val_every_n_epoch > 1): the plateau
            # scheduler needs the key at its first step
            monitor = getattr(self.hparams, "monitor", None) or "val_mae"
            if monitor != "val_mae" and monitor not in self.trainer.callback_metrics:
                self.log(monitor, 10000000.0, prog_bar=False, sync_dist=False)

        # TorchMetrics .compute() already syncs across ranks; sync_dist=False avoids double-sync
        self.log("train_r2", r2.median(), prog_bar=False, sync_dist=False)
        self.log("train_mae", mae.mean(), prog_bar=False, sync_dist=False)
        self.log("train_mse", mse.mean(), prog_bar=True, sync_dist=False)

        for target_type, target_list in self.target_dict.items():
            if target_list != [None] and len(target_list) > 0:
                for i, target in enumerate(target_list):
                    self.log(
                        f"train_r2_{target_type}_{target}",
                        r2[i],
                        prog_bar=False,
                        sync_dist=False,
                    )
                    self.log(
                        f"train_mae_{target_type}_{target}",
                        mae[i],
                        prog_bar=False,
                        sync_dist=False,
                    )

    def on_validation_epoch_end(self):
        """
        Validation epoch end
        """
        self._log_epoch_loss("val")
        r2, mae, mse = self.compute_metrics(mode="val")

        if isinstance(r2, list):
            r2 = torch.stack(r2)
        if isinstance(mae, list):
            mae = torch.stack(mae)
        if isinstance(mse, list):
            mse = torch.stack(mse)

        r2_median = r2.median().type(torch.float32)
        self.log("val_r2", r2_median, prog_bar=True, sync_dist=False)
        self.log("val_mae", mae.mean(), prog_bar=False, sync_dist=False)
        self.log("val_mse", mse.mean(), prog_bar=True, sync_dist=False)

        # log each target r2 and mae
        for target_type, target_list in self.target_dict.items():
            if target_list != [None] and len(target_list) > 0:
                for i, target in enumerate(target_list):
                    self.log(
                        f"val_r2_{target_type}_{target}",
                        r2[i],
                        prog_bar=False,
                        sync_dist=False,
                    )
                    self.log(
                        f"val_mae_{target_type}_{target}",
                        mae[i],
                        prog_bar=False,
                        sync_dist=False,
                    )

    def on_test_epoch_end(self):
        """
        Test epoch end
        """
        self._log_epoch_loss("test")
        r2, mae, mse = self.compute_metrics(mode="test")

        # compat with older torchmetrics
        if isinstance(r2, list):
            r2 = torch.stack(r2)
        if isinstance(mae, list):
            mae = torch.stack(mae)
        if isinstance(mse, list):
            mse = torch.stack(mse)

        self.log("test_r2", r2.median(), prog_bar=False, sync_dist=False)
        self.log("test_mae", mae.mean(), prog_bar=False, sync_dist=False)
        self.log("test_mse", mse.mean(), prog_bar=False, sync_dist=False)

        for target_type, target_list in self.target_dict.items():
            if target_list != [None] and len(target_list) > 0:
                for i, target in enumerate(target_list):
                    self.log(
                        f"test_r2_{target_type}_{target}",
                        r2[i],
                        prog_bar=False,
                        sync_dist=False,
                    )
                    self.log(
                        f"test_mae_{target_type}_{target}",
                        mae[i],
                        prog_bar=False,
                        sync_dist=False,
                    )

    def update_metrics(self, pred: torch.Tensor, target: torch.Tensor, mode: str):
        """
        Update metrics using torchmetrics interfaces
        """
        with torch.profiler.record_function("update metrics"):
            if mode == "train":
                self.train_r2.update(pred, target)
                self.train_torch_l1.update(pred, target)
                self.train_torch_mse.update(pred, target)
            elif mode == "val":
                self.val_r2.update(pred, target)
                self.val_torch_l1.update(pred, target)
                self.val_torch_mse.update(pred, target)

            elif mode == "test":
                self.test_r2.update(pred, target)
                self.test_torch_l1.update(pred, target)
                self.test_torch_mse.update(pred, target)

    def _log_epoch_loss(self, mode: str):
        """Log the rank-synced epoch loss from inside the epoch-end hook.

        Overrides the rank-local per-step `{mode}_loss` with the all-reduced
        mean. compute() is a collective, so every rank must reach it.
        """
        loss, weight = self.loss_metrics[f"m_{mode}"].compute()
        self.loss_metrics[f"m_{mode}"].reset()
        if self.vector_head is not None:
            loss = self._epoch_vector_loss(mode)
        # weight > 0: the epoch saw data. A non-finite loss is logged as well, so
        # a diverged epoch replaces the rank-local value instead of hiding behind it
        if weight > 0:
            self.log(f"{mode}_loss", loss, prog_bar=True, sync_dist=False)

    def _epoch_vector_loss(self, mode: str):
        """Epoch loss of a model with a vector head, and its parts.

        Logs {mode}_loss_charge (the scalar loss, comparable with runs that have
        no vector head), {mode}_loss_vec (per target, the MSE over every labelled
        atom of the epoch, summed over targets) and {mode}_vec_mae_<target> in
        label units. Returns scalar + vector_loss_weight * vector, which is what
        {mode}_loss reports; with no vector label in the epoch it is the scalar
        loss alone.
        """

        def take(key):
            metric = self.vec_metrics[f"{key}_{mode}"]
            value = metric.compute()
            metric.reset()
            return value

        charge_sum, charge_cnt = take("charge_sum"), take("charge_cnt")
        charge = charge_sum / charge_cnt
        if charge_cnt > 0:
            self.log(f"{mode}_loss_charge", charge, prog_bar=False, sync_dist=False)
        vec_loss, any_labels = torch.zeros_like(charge), False
        for t, target in enumerate(self.hparams.vector_targets):
            sse, sae, cnt = take(f"sse{t}"), take(f"sae{t}"), take(f"cnt{t}")
            if cnt > 0:
                any_labels = True
                vec_loss = vec_loss + sse / (3.0 * cnt)
                self.log(
                    f"{mode}_vec_mae_{target}",
                    sae * self.vector_scale[t] / (3.0 * cnt),
                    prog_bar=False,
                    sync_dist=False,
                )
        if not any_labels:
            if mode == "train":
                raise ValueError(
                    f"the model has vector_targets {self.hparams.vector_targets} but no graph of "
                    "the training epoch carried a finite atom.vec_labels; train on graphs that have them"
                )
            return charge
        self.log(f"{mode}_loss_vec", vec_loss, prog_bar=False, sync_dist=False)
        return charge + self.hparams.vector_loss_weight * vec_loss

    def compute_metrics(self, mode):
        """
        Compute metrics using torchmetrics interfaces
        """

        _nan = torch.full((self.hparams.output_dims,), float("nan"))

        if mode == "train":
            try:
                r2 = self.train_r2.compute()
            except ValueError:
                r2 = _nan
            try:
                torch_l1 = self.train_torch_l1.compute()
            except ValueError:
                torch_l1 = _nan
            try:
                torch_mse = self.train_torch_mse.compute()
            except ValueError:
                torch_mse = _nan
            self.train_r2.reset()
            self.train_torch_l1.reset()
            self.train_torch_mse.reset()

        elif mode == "val":
            try:
                r2 = self.val_r2.compute()
            except ValueError:
                r2 = _nan
            try:
                torch_l1 = self.val_torch_l1.compute()
            except ValueError:
                torch_l1 = _nan
            try:
                torch_mse = self.val_torch_mse.compute()
            except ValueError:
                torch_mse = _nan
            self.val_r2.reset()
            self.val_torch_l1.reset()
            self.val_torch_mse.reset()

        elif mode == "test":
            try:
                r2 = self.test_r2.compute()
            except ValueError:
                r2 = _nan
            try:
                torch_l1 = self.test_torch_l1.compute()
            except ValueError:
                torch_l1 = _nan
            try:
                torch_mse = self.test_torch_mse.compute()
            except ValueError:
                torch_mse = _nan
            self.test_r2.reset()
            self.test_torch_l1.reset()
            self.test_torch_mse.reset()

        return r2, torch_l1, torch_mse

    def on_fit_start(self):
        # restored checkpoints bypass the config check in build_trainer
        if (
            self.hparams.get("compiled")
            and self.hparams.conv_fn == "ResidualBlockDense"
            and self.hparams.get("compile_mode", "reduce-overhead") == "reduce-overhead"
            and self.trainer.accumulate_grad_batches > 1
        ):
            raise ValueError(
                'compiled ResidualBlockDense with accumulate_grad_batches > 1 needs compile_mode="default" '
                "(CUDA-graph outputs alias the accumulated .grad tensors)"
            )

    def configure_optimizers(self):
        params = filter(lambda p: p.requires_grad, self.parameters())
        optimizer = build_adam(
            self, params, lr=self.hparams.lr, weight_decay=self.hparams.weight_decay
        )

        scheduler = self._config_lr_scheduler(optimizer)

        lr_scheduler = {
            "scheduler": scheduler,
            "monitor": getattr(self.hparams, "monitor", None) or "val_mae",
        }

        return [optimizer], [lr_scheduler]

    def _config_lr_scheduler(self, optimizer):
        scheduler_name = self.hparams["scheduler_name"].lower()

        if scheduler_name == "reduce_on_plateau":
            scheduler = lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=self.hparams.lr_scale_factor,
                patience=self.hparams.lr_plateau_patience,
            )

        elif scheduler_name == "none":
            scheduler = None
        else:
            raise ValueError(f"Not supported lr scheduler: {scheduler_name}")

        return scheduler

    @torch.no_grad()
    def evaluate_manually(self, test_dataloader, scaler_list):
        """
        Evaluate a set of data manually
        Takes
            feats: dict, dictionary of batched features
            scaler_list: list, list of scalers
        """
        r2_dict = {}
        mae_dict = {}
        r2_eval = {}
        mae_eval = {}
        pred_dict = {}
        label_dict = {}
        # print("target dict: ", self.target_dict)

        for target_type, target_list in self.target_dict.items():
            if target_list != [None] and len(target_list) > 0:

                r2_eval[target_type] = MultioutputWrapper(
                    torchmetrics.R2Score(),
                    num_outputs=len(self.target_dict[target_type]),
                )
                mae_eval[target_type] = MultioutputWrapper(
                    torchmetrics.MeanAbsoluteError(),
                    num_outputs=len(self.target_dict[target_type]),
                )
                pred_dict[target_type] = []
                label_dict[target_type] = []

        # batch_graph, batch_label = batch
        for batch_graph, batched_label in test_dataloader:
            # Extract node features from PyG HeteroData
            feat_dict = {ntype: batch_graph[ntype].feat for ntype in batch_graph.node_types}
            preds = self.forward(batch_graph, feat_dict)
            # detach every tensor in dictionary
            preds_unscaled = {k: deepcopy(v.detach()) for k, v in preds.items()}
            # print("preds shape", preds_unscaled["atom"].shape)
            labels_unscaled = deepcopy(batched_label)

            for scaler in scaler_list:
                labels_unscaled = scaler.inverse_feats(labels_unscaled)
                preds_unscaled = scaler.inverse_feats(preds_unscaled)

            # max_nodes = -1
            for target_type, target_list in self.target_dict.items():
                if target_list != [None] and len(target_list) > 0:
                    r2_eval[target_type].update(
                        preds_unscaled[target_type], labels_unscaled[target_type]
                    )
                    mae_eval[target_type].update(
                        preds_unscaled[target_type], labels_unscaled[target_type]
                    )
                    pred_dict[target_type].append(preds_unscaled[target_type].numpy())
                    label_dict[target_type].append(labels_unscaled[target_type].numpy())

        for target_type, target_list in self.target_dict.items():
            if target_list != [None] and len(target_list) > 0:
                r2_dict[target_type] = r2_eval[target_type].compute()
                mae_dict[target_type] = mae_eval[target_type].compute()
                pred_dict[target_type] = np.concatenate(pred_dict[target_type])
                label_dict[target_type] = np.concatenate(label_dict[target_type])

        return r2_dict, mae_dict, pred_dict, label_dict
