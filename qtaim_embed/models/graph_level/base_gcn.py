# baseline GNN model for graph-level regression
import logging
from copy import deepcopy
import torch

logger = logging.getLogger(__name__)
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import lr_scheduler

import pytorch_lightning as pl
from torch_geometric.nn import HeteroConv, GATConv
from torch_geometric.data import HeteroData
from torchmetrics.wrappers import MultioutputWrapper
import torchmetrics

from qtaim_embed.utils.models import (
    get_layer_args,
    link_fmt_to_node_fmt,
    _split_batched_output,
)

from qtaim_embed.models.layers import (
    GraphConvDropoutBatch,
    ResidualBlock,
    UnifySize,
    Set2SetThenCat,
    SumPoolingThenCat,
    WeightAndSumThenCat,
    GlobalAttentionPoolingThenCat,
    MeanPoolingThenCat,
    WeightAndMeanThenCat,
    EDGE_TYPE_MAP,
)
from qtaim_embed.models.encoders import attach_encoder, check_encoder_hparams, encode_atom_inputs
from qtaim_embed.models.layers_dense import DenseHeteroBatch, DenseResidualBlock, to_dense_hetero
from qtaim_embed.models.metrics import EpochLoss
from qtaim_embed.models.optim import build_adam

from typing import List, Tuple, Dict, Optional


class GCNGraphPred(pl.LightningModule):
    """
    Basic GNN model for graph-level regression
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
        embedding_size: int, size of embedding layer
        global_pooling: str, type of global pooling
        compiled: bool, whether the model is compiled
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
    """

    def __init__(
        self,
        atom_input_size: int = 12,
        bond_input_size: int = 8,
        global_input_size: int = 3,
        n_conv_layers: int = 3,
        target_dict: dict = {"atom": "E"},
        conv_fn: str = "GraphConvDropoutBatch",
        global_pooling: str = "WeightAndSumThenCat",
        resid_n_graph_convs: int = None,
        num_heads_gat: int = 2,
        dropout_feat_gat: float = 0.2,
        dropout_attn_gat: float = 0.2,
        hidden_size: int = 128,
        residual_gat: bool = True,
        dropout: float = 0.2,
        batch_norm: bool = True,
        activation: str = "ReLU",
        bias: bool = True,
        norm: str = "both",
        aggregate: str = "sum",
        lr: float = 1e-3,
        scheduler_name: str = "reduce_on_plateau",
        weight_decay: float = 0.0,
        lr_plateau_patience: int = 5,
        lr_scale_factor: float = 0.5,
        loss_fn: str = "mse",
        embedding_size: int = 128,
        fc_layer_size: List[int] = [128, 64],
        fc_dropout: float = 0.0,
        fc_batch_norm: bool = True,
        lstm_iters: int = 3,
        lstm_layers: int = 1,
        pooling_ntypes: List[str] = ["atom", "bond"],
        pooling_ntypes_direct: List[str] = ["global"],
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
    ):
        super().__init__()
        self.learning_rate = lr

        # output_dims = 0
        # for k, v in target_dict.items():
        #    output_dims += len(v)

        assert (
            conv_fn == "GraphConvDropoutBatch"
            or conv_fn == "ResidualBlock"
            or conv_fn == "ResidualBlockDense"
            or conv_fn == "GATConv"
        ), (
            "conv_fn must be either GraphConvDropoutBatch, GATConv or ResidualBlock"
            + f"but got {conv_fn}"
        )

        if conv_fn in ("ResidualBlock", "ResidualBlockDense"):
            assert resid_n_graph_convs is not None, (
                "resid_n_graph_convs must be specified for ResidualBlock"
                + f"but got {resid_n_graph_convs}"
            )

        check_encoder_hparams(encoder_fn, compiled, conv_fn)

        assert global_pooling in [
            "WeightAndSumThenCat",
            "SumPoolingThenCat",
            "GlobalAttentionPoolingThenCat",
            "Set2SetThenCat",
            "MeanPoolingThenCat",
            "WeightAndMeanThenCat",
        ], (
            "global_pooling must be one of: WeightAndSumThenCat, SumPoolingThenCat, MeanPoolingThenCat, "
            "WeightAndMeanThenCat, GlobalAttentionPoolingThenCat, Set2SetThenCat, "
            + f"but got {global_pooling}"
        )

        params = {
            "atom_input_size": atom_input_size,
            "bond_input_size": bond_input_size,
            "global_input_size": global_input_size,
            "conv_fn": conv_fn,
            "target_dict": target_dict,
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
            "resid_n_graph_convs": resid_n_graph_convs,
            "embedding_size": embedding_size,
            "fc_layer_size": fc_layer_size,
            "fc_dropout": fc_dropout,
            "fc_batch_norm": fc_batch_norm,
            "n_fc_layers": len(fc_layer_size),
            "global_pooling": global_pooling,
            "ntypes_pool": pooling_ntypes,
            "ntypes_pool_direct_cat": pooling_ntypes_direct,
            "lstm_iters": lstm_iters,
            "lstm_layers": lstm_layers,
            "num_heads": num_heads_gat,
            "feat_drop": dropout_feat_gat,
            "attn_drop": dropout_attn_gat,
            "residual": residual_gat,
            "hidden_size": hidden_size,
            "ntasks": len(target_dict["global"]),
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
        }

        self.hparams.update(params)
        self.save_hyperparameters()

        # convert string activation to function
        if self.hparams.activation is not None:
            self.activation = getattr(torch.nn, self.hparams.activation)()
        else:
            self.activation = None

        self.encoder, encoder_width = attach_encoder(self.hparams)

        input_size = {
            "atom": self.hparams.atom_input_size + encoder_width,
            "bond": self.hparams.bond_input_size,
            "global": self.hparams.global_input_size,
        }
        # print("input size", input_size)
        self.embedding = UnifySize(
            input_dim=input_size,
            output_dim=self.hparams.embedding_size,
        )
        # self.embedding_output_size = self.hparams.embedding_size

        self.conv_layers = nn.ModuleList()

        # All short edge type names used for building HeteroConv dicts
        edge_types = ["a2b", "b2a", "a2g", "g2a", "b2g", "g2b", "a2a", "b2b", "g2g"]

        if self.hparams.conv_fn == "GraphConvDropoutBatch":
            for i in range(self.hparams.n_conv_layers):
                layer_args = get_layer_args(
                    self.hparams, i, activation=self.activation, embedding_in=True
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
            # embedding_in = True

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
                    activation=self.activation,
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
                    self.hparams, i, activation=self.activation, embedding_in=True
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
        # print("conv layer out modes", self.conv_layers[-1].mods)

        # print("conv layer out feats", self.conv_layers[-1].out_feats)
        # conv_out_size = self.conv_layers[-1].out_feats

        if self.hparams.conv_fn == "GraphConvDropoutBatch":
            conv_out_size = {}
            for triplet_key, conv_module in self.conv_layers[-1].convs.items():
                short_name = triplet_key[1]  # e.g., ("atom", "a2b", "bond") -> "a2b"
                conv_out_size[short_name] = conv_module.out_feats

        elif self.hparams.conv_fn in ("ResidualBlock", "ResidualBlockDense"):
            conv_out_size = self.conv_layers[-1].out_feats

        elif self.hparams.conv_fn == "GATConv":
            conv_out_size = {}
            for triplet_key, conv_module in self.conv_layers[-1].convs.items():
                short_name = triplet_key[1]
                conv_out_size[short_name] = conv_module.out_channels

        self.conv_out_size = link_fmt_to_node_fmt(conv_out_size)

        ####################### readout starts here ######################
        if self.hparams.global_pooling == "WeightAndSumThenCat":
            readout_fn = WeightAndSumThenCat
        elif self.hparams.global_pooling == "SumPoolingThenCat":
            readout_fn = SumPoolingThenCat
        elif self.hparams.global_pooling == "GlobalAttentionPoolingThenCat":
            readout_fn = GlobalAttentionPoolingThenCat
        elif self.hparams.global_pooling == "Set2SetThenCat":
            readout_fn = Set2SetThenCat
        elif self.hparams.global_pooling == "MeanPoolingThenCat":
            readout_fn = MeanPoolingThenCat
        elif self.hparams.global_pooling == "WeightAndMeanThenCat":
            readout_fn = WeightAndMeanThenCat

        list_in_feats = []
        for type_feat in self.hparams.pooling_ntypes:
            list_in_feats.append(self.conv_out_size[type_feat])

        self.readout_out_size = 0

        if self.hparams.global_pooling == "Set2SetThenCat":

            self.readout = readout_fn(
                n_iters=self.hparams.lstm_iters,
                n_layers=self.hparams.lstm_layers,
                in_feats=list_in_feats,
                ntypes=self.hparams.pooling_ntypes,
                ntypes_direct_cat=self.hparams.ntypes_pool_direct_cat,
            )
            for i in self.hparams.pooling_ntypes:
                if i not in self.hparams.ntypes_pool_direct_cat:
                    self.readout_out_size += self.conv_out_size[i] * 2
                else:
                    self.readout_out_size += self.conv_out_size[i]

        else:
            # print("other readout used")
            self.readout = readout_fn(
                ntypes=self.hparams.pooling_ntypes,
                in_feats=list_in_feats,
                ntypes_direct_cat=self.hparams.ntypes_pool_direct_cat,
            )

            for i in self.hparams.pooling_ntypes:
                if i in self.hparams.ntypes_pool_direct_cat:
                    self.readout_out_size += self.conv_out_size[i]
                else:
                    self.readout_out_size += self.conv_out_size[i]
        # if self.hparams.conv_fn == "GATConv":
        # self.readout_out_size = self.hparams.hidden_size * self.hparams.num_heads
        # print("readout out size", self.readout_out_size)
        # self.readout_out_size = readout_out_size
        self.loss = self.loss_function()
        ####################### fc starts here ######################
        self.fc_layers = nn.ModuleList()

        input_size = self.readout_out_size
        # print("readout in size", input_size)
        for i in range(self.hparams.n_fc_layers):
            out_size = self.hparams.fc_layer_size[i]
            self.fc_layers.append(nn.Linear(input_size, out_size))

            if self.hparams.fc_batch_norm:
                self.fc_layers.append(nn.BatchNorm1d(out_size))

            if self.activation is not None:
                self.fc_layers.append(self.activation)

            if self.hparams.fc_dropout > 0:
                self.fc_layers.append(nn.Dropout(self.hparams.fc_dropout))
            input_size = out_size

        self.fc_layers.append(nn.Linear(input_size, self.hparams.ntasks))

        # print("number of output dims", output_dims)
        logger.info("Number of tasks: %d", self.hparams.ntasks)

        # create multioutput wrapper for metrics
        self.train_r2 = MultioutputWrapper(
            torchmetrics.R2Score(), num_outputs=self.hparams.ntasks
        )
        self.train_torch_l1 = MultioutputWrapper(
            torchmetrics.MeanAbsoluteError(), num_outputs=self.hparams.ntasks
        )
        self.train_torch_mse = MultioutputWrapper(
            torchmetrics.MeanSquaredError(squared=False),
            num_outputs=self.hparams.ntasks,
        )
        self.val_r2 = MultioutputWrapper(
            torchmetrics.R2Score(), num_outputs=self.hparams.ntasks
        )
        self.val_torch_l1 = MultioutputWrapper(
            torchmetrics.MeanAbsoluteError(), num_outputs=self.hparams.ntasks
        )
        self.val_torch_mse = MultioutputWrapper(
            torchmetrics.MeanSquaredError(squared=False),
            num_outputs=self.hparams.ntasks,
        )
        self.test_r2 = MultioutputWrapper(
            torchmetrics.R2Score(), num_outputs=self.hparams.ntasks
        )
        self.test_torch_l1 = MultioutputWrapper(
            torchmetrics.MeanAbsoluteError(), num_outputs=self.hparams.ntasks
        )
        self.test_torch_mse = MultioutputWrapper(
            torchmetrics.MeanSquaredError(squared=False),
            num_outputs=self.hparams.ntasks,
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

    def compiled_forward(self, graph: HeteroData, feat: dict):
        """
        Core forward computation.

        Args:
            graph: PyG HeteroData batch containing edge_index for each edge type
                and batch vectors for each node type.
            feat: dict mapping node type names to feature tensors.
        """
        feat = encode_atom_inputs(self.encoder, graph, feat)
        feats = self.embedding(feat)

        # Build edge_index_dict with triplet keys from the PyG HeteroData batch
        edge_index_dict = {
            et: graph[et].edge_index
            for et in graph.edge_types
        }

        if self.hparams.conv_fn == "ResidualBlockDense":
            feats = self._dense_conv_stack(graph, feats)
            conv_iter = ()
        else:
            conv_iter = enumerate(self.conv_layers)
        for ind, conv in conv_iter:
            feats = conv(feats, edge_index_dict)

            if self.hparams.conv_fn == "GATConv":
                reshaped_feats = {}
                for k, v in feats.items():
                    if ind < self.hparams.n_conv_layers - 1:
                        reshaped_feats[k] = v.view(
                            v.size(0),
                            self.hparams.num_heads * self.hparams.hidden_size,
                        )
                    else:
                        reshaped_feats[k] = v.view(
                            v.size(0), self.conv_out_size[k],
                        )
                feats = reshaped_feats

        # Build batch_dict for pooling layers
        batch_dict = {
            nt: graph[nt].batch
            for nt in graph.node_types
        }

        readout_feats = self.readout(feats, batch_dict)
        for layer in self.fc_layers:
            readout_feats = layer(readout_feats)

        return readout_feats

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

    def forward(self, graph: HeteroData, feat: dict):
        """
        Forward pass.

        Args:
            graph: PyG HeteroData batch.
            feat: dict mapping node type names to feature tensors.
        """
        return self.forward_fn(graph, feat)

    def loss_function(self):
        """
        Initialize loss function
        """
        if self.hparams.ntasks > 1:
            loss_fn = nn.ModuleList()
            for i in range(self.hparams.ntasks):
                if self.hparams.loss_fn == "mse":
                    loss_fn.append(torchmetrics.MeanSquaredError())
                elif self.hparams.loss_fn == "smape":
                    loss_fn.append(torchmetrics.SymmetricMeanAbsolutePercentageError())
                elif self.hparams.loss_fn == "mae":
                    loss_fn.append(torchmetrics.MeanAbsoluteError())
                else:
                    loss_fn.append(torchmetrics.MeanSquaredError())

        else:
            if self.hparams.loss_fn == "mse":
                loss_fn = torchmetrics.MeanSquaredError()

            elif self.hparams.loss_fn == "smape":
                loss_fn = torchmetrics.SymmetricMeanAbsolutePercentageError()
            elif self.hparams.loss_fn == "mae":
                loss_fn = torchmetrics.MeanAbsoluteError()
            else:
                loss_fn = torchmetrics.MeanSquaredError()

        return loss_fn

    def compute_loss(self, target: torch.Tensor, pred: torch.Tensor):
        """
        Compute loss
        """
        # print("target type: ", type(target))
        # print("pred type: ", type(pred))
        if self.hparams.ntasks > 1:
            loss = 0
            # print("target shape", target.shape)
            # print("pred shape", pred.shape)
            for i in range(self.hparams.ntasks):
                loss += self.loss[i](target[:, i], pred[:, i])
            return loss
        return self.loss(target, pred)

    def feature_at_each_layer(self, graph, feats):
        """
        Get the features at each layer before the final fully-connected layer.

        This is used for feature visualization to see how the model learns.

        Args:
            graph: PyG HeteroData batch.
            feats: dict mapping node type names to feature tensors.

        Returns:
            dict: (layer_idx, feats), each feats is a list of
        """

        layer_idx = 0
        atom_feats, bond_feats, global_feats = {}, {}, {}

        feats = encode_atom_inputs(self.encoder, graph, feats)
        feats = self.embedding(feats)
        bond_feats[layer_idx] = _split_batched_output(graph, feats["bond"], "bond")
        atom_feats[layer_idx] = _split_batched_output(graph, feats["atom"], "atom")
        global_feats[layer_idx] = _split_batched_output(
            graph, feats["global"], "global"
        )

        layer_idx += 1

        # Build edge_index_dict with triplet keys from the PyG HeteroData batch
        edge_index_dict = {
            et: graph[et].edge_index
            for et in graph.edge_types
        }

        # gated layer
        for layer in self.conv_layers[:-1]:
            if self.hparams.conv_fn == "ResidualBlockDense":
                dense = to_dense_hetero(graph, feats, grid=self.hparams.dense_grid)
                feats = dense.to_flat(layer(dense, dense.x))
            else:
                feats = layer(feats, edge_index_dict)

            # store bond feature of each molecule
            bond_feats[layer_idx] = _split_batched_output(graph, feats["bond"], "bond")

            atom_feats[layer_idx] = _split_batched_output(graph, feats["atom"], "atom")

            global_feats[layer_idx] = _split_batched_output(
                graph, feats["global"], "global"
            )
            layer_idx += 1

    def shared_step(self, batch: tuple, mode: str, scalers: Optional[list] = None):

        batch_graph, batch_label = batch
        # Extract node features from PyG HeteroData batch
        feat_dict = {
            nt: batch_graph[nt].feat
            for nt in batch_graph.node_types
            if hasattr(batch_graph[nt], "feat")
        }
        logits = self.forward(batch_graph, feat_dict)
        labels = batch_label["global"]
        # print("labels shape: ", labels.shape)
        # print("logits shape: ", logits.shape)
        all_loss = self.compute_loss(pred=logits, target=labels)
        logits = logits.view(-1, self.hparams.ntasks)
        labels = labels.view(-1, self.hparams.ntasks)
        if isinstance(all_loss, list):
            all_loss = torch.stack(all_loss)
        # log loss
        self.log(
            f"{mode}_loss",
            all_loss.sum(),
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
        self.loss_metrics[f"m_{mode}"].update(all_loss.sum().detach(), weight=len(labels))
        self.update_metrics(logits, labels, mode)

        return all_loss

    def training_step(self, batch: tuple, batch_idx: int):
        """
        Train step
        """
        loss = self.shared_step(batch, mode="train")
        return {"train_loss": loss, "loss": loss}

    def validation_step(self, batch: tuple, batch_idx: int):
        """
        Val step
        """
        return {"val_loss": self.shared_step(batch, mode="val")}

    def test_step(self, batch, batch_idx, scalers=None):
        # Todo
        return {"test_loss": self.shared_step(batch, mode="test", scalers=scalers)}

    def on_train_epoch_end(self):
        """
        Training epoch end
        """
        self._log_epoch_loss("train")
        r2, mae, mse = self.compute_metrics(mode="train")

        # get epoch number
        if isinstance(r2, list):
            r2 = torch.stack(r2)
        if isinstance(mae, list):
            mae = torch.stack(mae)
        if isinstance(mse, list):
            mse = torch.stack(mse)

        if self.trainer.current_epoch < 2:
            self.log("val_mae", 10**10, prog_bar=False)
        # TorchMetrics .compute() already syncs across ranks; sync_dist=False avoids double-sync
        self.log("train_r2", r2.median(), prog_bar=False, sync_dist=False)
        self.log("train_mae", mae.mean(), prog_bar=False, sync_dist=False)
        self.log("train_mse", mse.mean(), prog_bar=True, sync_dist=False)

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

    def on_test_epoch_end(self):
        """
        Test epoch end
        """
        self._log_epoch_loss("test")
        r2, mae, mse = self.compute_metrics(mode="test")
        if isinstance(r2, list):
            r2 = torch.stack(r2)
        if isinstance(mae, list):
            mae = torch.stack(mae)
        if isinstance(mse, list):
            mse = torch.stack(mse)
        self.log("test_r2", r2.median(), prog_bar=False, sync_dist=False)
        self.log("test_mae", mae.mean(), prog_bar=False, sync_dist=False)
        self.log("test_mse", mse.mean(), prog_bar=False, sync_dist=False)

    def update_metrics(self, pred: torch.Tensor, target: torch.Tensor, mode: str):
        """
        Update metrics using torchmetrics interfaces
        """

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
        # weight > 0: the epoch saw data. A non-finite loss is logged as well, so
        # a diverged epoch replaces the rank-local value instead of hiding behind it
        if weight > 0:
            self.log(f"{mode}_loss", loss, prog_bar=True, sync_dist=False)

    def compute_metrics(self, mode: str):
        """
        Compute metrics using torchmetrics interfaces
        """

        _nan = torch.full((self.hparams.ntasks,), float("nan"))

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

        lr_scheduler = {"scheduler": scheduler, "monitor": "val_mae"}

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
    def evaluate_manually(self, dataloader, scaler_list, per_atom=False):
        """
        Evaluate a set of data manually
        Takes
            feats: dict, dictionary of batched features
            scaler_list: list, list of scalers
        """
        # batch_graph, batch_label = batch

        # batch_label = batch_label["global"]
        preds_list_raw = []
        labels_list_raw = []
        n_atom_list = []

        self.eval()

        for batch_graph, batched_labels in dataloader:
            # Extract node features from PyG HeteroData batch
            feat_dict = {
                nt: batch_graph[nt].feat
                for nt in batch_graph.node_types
                if hasattr(batch_graph[nt], "feat")
            }
            preds = self.forward(batch_graph, feat_dict)
            preds_raw = deepcopy(preds.detach())
            labels_raw = deepcopy(batched_labels)["global"]

            preds_list_raw.append(preds_raw)
            labels_list_raw.append(labels_raw)

            if per_atom:
                n_atoms = torch.bincount(batch_graph["atom"].batch)
                n_atom_list.append(n_atoms)

        preds_raw = torch.cat(preds_list_raw, dim=0)
        labels_raw = torch.cat(labels_list_raw, dim=0)

        if per_atom:
            n_atom_list = torch.cat(n_atom_list, dim=0)

        for scaler in scaler_list[::-1]:
            labels_unscaled = scaler.inverse_feats({"global": labels_raw})[
                "global"
            ].view(-1, self.hparams.ntasks)
            preds_unscaled = scaler.inverse_feats({"global": preds_raw})["global"].view(
                -1, self.hparams.ntasks
            )

        if per_atom:
            abs_diff = torch.abs(preds_unscaled - labels_unscaled)

            # n_atoms = batch_graph.batch_num_nodes("atom")
            # n_mols = batch_graph.batch_size
            abs_diff = torch.abs(preds_unscaled - labels_unscaled)
            n_atoms = n_atom_list
            y = labels_unscaled
            y_pred = preds_unscaled
            r2_manual = torchmetrics.functional.r2_score(y_pred, y)
            logger.debug("r2 manual: %s", r2_manual)
            mae_per_atom = torch.mean(abs_diff / n_atom_list)
            # mae_per_molecule = torch.mean(abs_diff)
            ewt_prop = torch.sum(abs_diff < 0.043) / len(abs_diff)
            # rmse_per_molecule = torch.mean(torch.sqrt(torch.mean(abs_diff**2)))
            mse_per_atom = abs_diff**2 / n_atom_list
            mean_rmse_per_atom = torch.sqrt(torch.mean(mse_per_atom))

            return (
                mae_per_atom,
                mean_rmse_per_atom,
                ewt_prop,
                preds_unscaled,
                labels_unscaled,
            )

        else:

            r2_eval = MultioutputWrapper(
                torchmetrics.R2Score(), num_outputs=self.hparams.ntasks
            )
            mae_eval = MultioutputWrapper(
                torchmetrics.MeanAbsoluteError(), num_outputs=self.hparams.ntasks
            )
            mse_eval = MultioutputWrapper(
                torchmetrics.MeanSquaredError(squared=False),
                num_outputs=self.hparams.ntasks,
            )

            r2_eval.update(preds_unscaled, labels_unscaled)
            mae_eval.update(preds_unscaled, labels_unscaled)
            mse_eval.update(preds_unscaled, labels_unscaled)

            r2_val = r2_eval.compute()
            mae_val = mae_eval.compute()
            mse_val = mse_eval.compute()
            if isinstance(r2_val, list):
                r2_val = torch.stack(r2_val)
            if isinstance(mae_val, list):
                mae_val = torch.stack(mae_val)
            if isinstance(mse_val, list):
                mse_val = torch.stack(mse_val)
            return r2_val, mae_val, mse_val, preds_unscaled, labels_unscaled
