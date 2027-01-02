# baseline GNN model for graph-level classification
import logging
from copy import deepcopy
import numpy as np
import torch

logger = logging.getLogger(__name__)
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import lr_scheduler

import pytorch_lightning as pl
from torch_geometric.nn import HeteroConv, GATConv
from torch_geometric.data import HeteroData, Batch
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
    MultitaskLinearSoftmax,
    EDGE_TYPE_MAP,
)
from qtaim_embed.models.encoders import attach_encoder, check_encoder_hparams, encode_atom_inputs
from qtaim_embed.models.layers_dense import DenseHeteroBatch, DenseResidualBlock, to_dense_hetero
from qtaim_embed.models.metrics import EpochLoss
from qtaim_embed.models.optim import build_adam


class GCNGraphPredClassifier(pl.LightningModule):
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
        encoder_fn: str, optional 3D encoder ("none", "schnet", "dimenetpp",
            "equivariant"); requires atom.pos/atom.z on the graphs. Output is
            concatenated onto atom features ahead of UnifySize.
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
        atom_input_size=12,
        bond_input_size=8,
        global_input_size=3,
        n_conv_layers=3,
        target_dict={"atom": "E"},
        conv_fn="GraphConvDropoutBatch",
        global_pooling="WeightAndSumThenCat",
        resid_n_graph_convs=None,
        num_heads_gat=2,
        dropout_feat_gat=0.2,
        dropout_attn_gat=0.2,
        hidden_size=128,
        residual_gat=True,
        dropout=0.2,
        batch_norm=True,
        activation="ReLU",
        bias=True,
        norm="both",
        aggregate="sum",
        lr=1e-3,
        scheduler_name="reduce_on_plateau",
        weight_decay=0.0,
        lr_plateau_patience=5,
        lr_scale_factor=0.5,
        loss_fn="mse",
        embedding_size=128,
        fc_layer_size=[128, 64],
        fc_dropout=0.0,
        fc_batch_norm=True,
        lstm_iters=3,
        lstm_layers=1,
        output_dims=2,
        pooling_ntypes=["atom", "bond"],
        pooling_ntypes_direct=["global"],
        class_weights=None,
        encoder_fn="none",
        encoder_hidden=64,
        encoder_cutoff=5.0,
        encoder_n_interactions=3,
        encoder_num_gaussians=50,
        encoder_num_radial=6,
        encoder_lmax=1,
        encoder_max_neighbors=16,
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

        if conv_fn in ("ResidualBlock", "ResidualBlockDense"):
            assert resid_n_graph_convs is not None, (
                "resid_n_graph_convs must be specified for ResidualBlock"
                + f"but got {resid_n_graph_convs}"
            )

        check_encoder_hparams(encoder_fn)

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
            "resid_n_graph_convs": resid_n_graph_convs,
            "embedding_size": embedding_size,
            "fc_layer_size": fc_layer_size,
            "fc_dropout": fc_dropout,
            "fc_batch_norm": fc_batch_norm,
            "n_fc_layers": len(fc_layer_size),
            "global_pooling": global_pooling,
            "ntypes_pool": pooling_ntypes,
            "ntypes_pool_direct_cat": pooling_ntypes_direct,
            "output_dims": output_dims,
            "lstm_iters": lstm_iters,
            "lstm_layers": lstm_layers,
            "num_heads": num_heads_gat,
            "feat_drop": dropout_feat_gat,
            "attn_drop": dropout_attn_gat,
            "residual": residual_gat,
            "hidden_size": hidden_size,
            "ntasks": len(target_dict["global"]),
            "class_weights": class_weights,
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

        if self.hparams.conv_fn == "GraphConvDropoutBatch":
            for i in range(self.hparams.n_conv_layers):
                # embedding_in = False
                # if i == 0:
                embedding_in = True

                layer_args = get_layer_args(
                    self.hparams,
                    i,
                    activation=self.activation,
                    embedding_in=embedding_in,
                )
                # print("resid layer args", layer_args)

                self.conv_layers.append(
                    HeteroConv(
                        {
                            EDGE_TYPE_MAP[et]: GraphConvDropoutBatch(**layer_args[et])
                            for et in EDGE_TYPE_MAP
                        },
                        aggr=self.hparams.aggregate,
                    )
                )

        elif self.hparams.conv_fn in ("ResidualBlock", "ResidualBlockDense"):
            block_cls = (
                DenseResidualBlock
                if self.hparams.conv_fn == "ResidualBlockDense"
                else ResidualBlock
            )
            layer_tracker = 0
            embedding_in = True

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
                    activation=self.activation,
                    embedding_in=embedding_in,
                )
                # print("resid layer args", layer_args)
                # for k, v in layer_args.items():
                #    print(k, v["in_feats"], v["out_feats"])

                # embedding_in = False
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
                # embedding_in = False
                # if i == 0:
                embedding_in = True

                layer_args = get_layer_args(
                    self.hparams, i, activation=self.activation, embedding_in=True
                )
                # print("resid layer args", layer_args)

                self.conv_layers.append(
                    HeteroConv(
                        {
                            EDGE_TYPE_MAP[et]: GATConv(**layer_args[et])
                            for et in EDGE_TYPE_MAP
                        },
                        aggr=self.hparams.aggregate,
                    )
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

        # print("conv out raw", conv_out_size)
        self.conv_out_size = link_fmt_to_node_fmt(conv_out_size)
        # print("conv out size: ", self.conv_out_size)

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
            # print("using set2setthencat")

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

        # print("readout out size", self.readout_out_size)
        # self.readout_out_size = readout_out_size

        self.fc_layers = nn.ModuleList()

        input_size = self.readout_out_size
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
        logger.info("Number of tasks: %d", self.hparams.ntasks)
        # add softmax layer
        if self.hparams.ntasks > 1:
            # create a dict of softmax layers
            self.fc_layers.append(
                MultitaskLinearSoftmax(
                    in_feats=input_size,
                    out_feats=self.hparams.output_dims,
                    n_tasks=self.hparams.ntasks,
                )
            )

            self.train_auroc = torchmetrics.classification.MultilabelAUROC(
                num_labels=self.hparams.ntasks
            )
            self.train_acc = torchmetrics.classification.MultilabelAccuracy(
                num_labels=self.hparams.ntasks
            )
            self.train_f1 = torchmetrics.classification.MultilabelF1Score(
                num_labels=self.hparams.ntasks
            )
            self.val_auroc = torchmetrics.classification.MultilabelAUROC(
                num_labels=self.hparams.ntasks
            )
            self.val_acc = torchmetrics.classification.MultilabelAccuracy(
                num_labels=self.hparams.ntasks
            )
            self.val_f1 = torchmetrics.classification.MultilabelF1Score(
                num_labels=self.hparams.ntasks
            )
            self.test_auroc = torchmetrics.classification.MultilabelAUROC(
                num_labels=self.hparams.ntasks
            )
            self.test_acc = torchmetrics.classification.MultilabelAccuracy(
                num_labels=self.hparams.ntasks
            )
            self.test_f1 = torchmetrics.classification.MultilabelF1Score(
                num_labels=self.hparams.ntasks
            )

        else:
            self.fc_layers.append(nn.Linear(input_size, self.hparams.output_dims))
            self.fc_layers.append(nn.Softmax(dim=1))
            self.train_auroc = torchmetrics.classification.AUROC(
                num_labels=1, task="binary"
            )
            self.train_f1 = torchmetrics.F1Score(num_classes=2, task="binary")
            self.train_acc = torchmetrics.Accuracy(num_classes=2, task="binary")

            self.val_auroc = torchmetrics.classification.AUROC(
                num_labels=1, task="binary"
            )
            self.val_f1 = torchmetrics.F1Score(num_classes=2, task="binary")
            self.val_acc = torchmetrics.Accuracy(num_classes=2, task="binary")
            self.test_auroc = torchmetrics.classification.AUROC(
                num_labels=1, task="binary"
            )
            self.test_f1 = torchmetrics.F1Score(num_classes=2, task="binary")
            self.test_acc = torchmetrics.Accuracy(num_classes=2, task="binary")

        self.loss = self.loss_function()

        # Rank-synced epoch loss. The per-step {mode}_loss log stays rank-local
        # so the progress bar never sits on a collective (see shared_step), and
        # with on_step=True Lightning's bare `{mode}_loss` key is only the last
        # batch. This metric is all-reduced inside the epoch-end hook and
        # overrides that key, so the monitors see the whole validation set.
        self.loss_metrics = torch.nn.ModuleDict(
            {f"m_{m}": EpochLoss() for m in ("train", "val", "test")}
        )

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

    def forward(self, graph, inputs):
        """
        Forward pass
        """

        inputs = encode_atom_inputs(self.encoder, graph, inputs)
        feats = self.embedding(inputs)

        # Extract edge_index_dict from PyG HeteroData
        edge_index_dict = {
            key: graph[key].edge_index
            for key in graph.edge_types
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
                        reshaped_feats[k] = v.reshape(
                            -1, self.hparams.num_heads * self.hparams.hidden_size
                        )
                    else:
                        reshaped_feats[k] = v.reshape(
                            -1, self.conv_out_size[k]
                        )
                feats = reshaped_feats

        # Build batch_dict for pooling
        batch_dict = {
            key: graph[key].batch
            for key in graph.node_types
        }

        readout_feats = self.readout(feats, batch_dict)
        for ind, layer in enumerate(self.fc_layers):
            readout_feats = layer(readout_feats)

        return readout_feats

    def loss_function(self):
        """
        Initialize loss function
        """
        # Support class weights for imbalanced datasets
        weights = None
        if hasattr(self.hparams, "class_weights") and self.hparams.class_weights is not None:
            weights = torch.tensor(self.hparams.class_weights, dtype=torch.float32)

        if self.hparams.loss_fn == "cross_entropy":
            if self.hparams.ntasks > 1:
                loss_fn = nn.ModuleList()
                for i in range(self.hparams.ntasks):
                    loss_fn.append(nn.CrossEntropyLoss(weight=weights, reduction="mean"))
            else:
                loss_fn = nn.CrossEntropyLoss(weight=weights, reduction="mean")
        return loss_fn

    def compute_loss(self, target, pred):
        """
        Compute loss
        """
        if self.hparams.ntasks > 1:
            loss = 0
            for i in range(self.hparams.ntasks):
                loss += self.loss[i](target=target[:, i], input=pred[:, i])

            return loss / int(self.hparams.ntasks)
        return self.loss(target=target, input=pred)

    def feature_at_each_layer(self, graph, feats):
        """
        Get the features at each layer before the final fully-connected layer.

        This is used for feature visualization to see how the model learns.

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

        # Extract edge_index_dict from PyG HeteroData
        edge_index_dict = {
            key: graph[key].edge_index
            for key in graph.edge_types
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

    def shared_step(self, batch, mode):
        batch_graph, batch_label = batch
        labels = batch_label["global"]
        labels_one_hot = torch.argmax(labels, axis=2)
        # Extract node features from PyG HeteroData
        x_dict = {ntype: batch_graph[ntype].feat for ntype in batch_graph.node_types}
        logits = self.forward(batch_graph, x_dict)
        logits_one_hot = torch.argmax(logits, axis=-1)

        if self.hparams.ntasks < 2:
            labels_one_hot = labels_one_hot.reshape(-1)
            self.update_metrics(pred=logits_one_hot, target=labels_one_hot, mode=mode)
        else:
            self.update_metrics(pred=logits, target=labels, mode=mode)
        all_loss = self.compute_loss(pred=logits, target=labels_one_hot)

        # log loss
        self.log(
            f"{mode}_loss",
            all_loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=len(labels),
            # rank-local on purpose: with sync_dist=True the rank-0 progress bar
            # all-reduces this value before on_*_epoch_end while the other ranks
            # are already inside the torchmetrics all-gather, and DDP deadlocks
            # (2026-09-09 smoke). The synced metrics come from torchmetrics.
            sync_dist=False,
            logger=True,
        )
        self.loss_metrics[f"m_{mode}"].update(all_loss.detach(), weight=len(labels))

        return all_loss

    def training_step(self, batch, batch_idx):
        """
        Train step
        """
        # return self.shared_step(batch, mode="train")
        return {"loss": self.shared_step(batch, mode="train")}

    def validation_step(self, batch, batch_idx):
        """
        Val step
        """
        return {"val_loss": self.shared_step(batch, mode="val")}

    def test_step(self, batch, batch_idx):
        # Todo
        # return self.shared_step(batch, mode="test")
        return {"test_loss": self.shared_step(batch, mode="test")}

    def on_train_epoch_end(self):
        """
        Training epoch end
        """
        self._log_epoch_loss("train")
        f1, auroc = self.compute_metrics(mode="train")
        # TorchMetrics .compute() already syncs across ranks; sync_dist=False avoids double-sync
        self.log("train_f1", f1.mean(), prog_bar=False, sync_dist=False)
        self.log("train_auroc", auroc.mean(), prog_bar=False, sync_dist=False)

    def on_validation_epoch_end(self):
        """
        Validation epoch end
        """
        self._log_epoch_loss("val")
        f1, auroc = self.compute_metrics(mode="val")
        self.log("val_f1", f1.mean(), prog_bar=True, sync_dist=False)
        self.log("val_auroc", auroc.mean(), prog_bar=True, sync_dist=False)
        return {"val_f1": f1.mean(), "val_auroc": auroc.mean()}

    def on_test_epoch_end(self):
        """
        Test epoch end
        """
        self._log_epoch_loss("test")
        f1, auroc = self.compute_metrics(mode="test")
        self.log("test_f1", f1.mean(), prog_bar=False, sync_dist=False)
        self.log("test_auroc", auroc.mean(), prog_bar=False, sync_dist=False)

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

    def update_metrics(self, pred, target, mode):
        """
        Update metrics using torchmetrics interfaces
        """

        if mode == "train":
            self.train_auroc.update(pred, target)
            self.train_f1.update(pred, target)

        elif mode == "val":
            self.val_auroc.update(pred, target)
            self.val_f1.update(pred, target)

        elif mode == "test":
            self.test_auroc.update(pred, target)
            self.test_f1.update(pred, target)

    def compute_metrics(self, mode):
        """
        Compute metrics using torchmetrics interfaces
        """

        if mode == "train":
            f1 = self.train_f1.compute()
            auroc = self.train_auroc.compute()
            self.train_f1.reset()
            self.train_auroc.reset()

        elif mode == "val":
            f1 = self.val_f1.compute()
            auroc = self.val_auroc.compute()
            self.val_f1.reset()
            self.val_auroc.reset()

        elif mode == "test":
            f1 = self.test_f1.compute()
            auroc = self.test_auroc.compute()
            self.test_f1.reset()
            self.test_auroc.reset()

        return f1, auroc

    def configure_optimizers(self):
        params = filter(lambda p: p.requires_grad, self.parameters())
        optimizer = build_adam(
            self, params, lr=self.hparams.lr, weight_decay=self.hparams.weight_decay
        )

        scheduler = self._config_lr_scheduler(optimizer)

        lr_scheduler = {"scheduler": scheduler, "monitor": "val_loss"}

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
    def evaluate_manually(self, batch):
        """
        Evaluate a set of data manually
        Takes
            feats: dict, dictionary of batched features
            scaler_list: list, list of scalers
        """
        batch_graph, batch_label = batch

        labels = batch_label["global"]
        labels_one_hot = torch.argmax(labels, axis=2)
        # Extract node features from PyG HeteroData
        x_dict = {ntype: batch_graph[ntype].feat for ntype in batch_graph.node_types}
        logits = self.forward(batch_graph, x_dict)
        logits_one_hot = torch.argmax(logits, axis=-1)

        if self.hparams.ntasks > 1:
            # create a dict of softmax layers
            test_auroc = torchmetrics.classification.MultilabelAUROC(
                num_labels=self.hparams.ntasks
            )
            test_acc = torchmetrics.classification.MultilabelAccuracy(
                num_labels=self.hparams.ntasks
            )
            test_f1 = torchmetrics.classification.MultilabelF1Score(
                num_labels=self.hparams.ntasks
            )

            test_auroc.update(logits, labels)
            test_acc.update(logits, labels)
            test_f1.update(logits, labels)

        else:
            labels_one_hot = labels_one_hot.reshape(-1)

            test_auroc = torchmetrics.classification.AUROC(num_labels=1, task="binary")
            test_f1 = torchmetrics.F1Score(num_classes=2, task="binary")
            test_acc = torchmetrics.Accuracy(num_classes=2, task="binary")

        test_f1.update(logits_one_hot, labels_one_hot)
        f1 = test_f1.compute()
        test_auroc.update(logits_one_hot, labels_one_hot)
        auroc = test_auroc.compute()
        test_acc.update(logits_one_hot, labels_one_hot)
        acc = test_acc.compute()

        return acc, auroc, f1
