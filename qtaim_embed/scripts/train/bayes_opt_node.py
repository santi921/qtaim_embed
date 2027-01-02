#!/usr/bin/env python3

import logging
import wandb, argparse, torch, json
import numpy as np
from copy import deepcopy

from pytorch_lightning.loggers import WandbLogger

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(name)s - %(message)s")
logger = logging.getLogger(__name__)
from pytorch_lightning.callbacks import (
    LearningRateMonitor,
    EarlyStopping,
    ModelCheckpoint,
)
from qtaim_embed.utils.training import (
    SWEEP_MODEL_KEYS, SWEEP_NODE_MODEL_KEYS, best_ckpt_path, build_trainer,
    forward_sweep_dataset_options, forward_sweep_options,
)
from qtaim_embed.core.datamodule import QTAIMNodeTaskDataModule, LMDBDataModule
from qtaim_embed.models.encoders import ENCODER_DEFAULTS
from qtaim_embed.models.utils import load_node_level_model_from_config

# from qtaim_embed.utils.data import get_default_graph_level_config

torch.set_float32_matmul_precision("high")  # might have to disable on older GPUs
torch.multiprocessing.set_sharing_strategy("file_system")


class TrainingObject:
    def __init__(
        self,
        sweep_config,
        log_save_dir,
        project_name,
        dataset_loc,
        wandb_entity="santi",
        lmdbs=False,
    ):
        self.sweep_config = sweep_config
        self.log_save_dir = log_save_dir
        self.wandb_name = project_name
        self.wandb_entity = wandb_entity
        self.dataset_loc = dataset_loc
        self.lmdbs = lmdbs

        logger.info("debug value: %s", self.sweep_config["parameters"]["debug"]["values"])
        if self.lmdbs:
            logger.info("Using LMDBs")
            dm_config = {
                "dataset": {
                    "train_lmdb": self.sweep_config["parameters"]["train_lmdb"][
                        "values"
                    ][0],
                    "val_lmdb": self.sweep_config["parameters"]["val_lmdb"]["values"][
                        0
                    ],
                    "test_lmdb": self.sweep_config["parameters"]["test_lmdb"]["values"][
                        0
                    ],
                    "target_dict": self.sweep_config["parameters"]["target_dict"][
                        "values"
                    ][0],
                },
                "optim": {
                    "num_workers": self.sweep_config["parameters"]["num_workers"][
                        "values"
                    ][0],
                    "persistent_workers": self.sweep_config["parameters"][
                        "persistent_workers"
                    ]["values"][0],
                    "pin_memory": self.sweep_config["parameters"]["pin_memory"][
                        "values"
                    ][0],
                    "train_batch_size": self.sweep_config["parameters"][
                        "train_batch_size"
                    ]["values"][0],
                },
            }

            if "val_lmdb" in self.sweep_config["parameters"]:
                dm_config["dataset"]["val_lmdb"] = self.sweep_config["parameters"][
                    "val_lmdb"
                ]["values"][0]

            if "test_lmdb" in self.sweep_config["parameters"]:
                dm_config["dataset"]["test_lmdb"] = self.sweep_config["parameters"][
                    "test_lmdb"
                ]["values"][0]

            # A fixed data subsample for the search. Read from values[0] like
            # the rest of the data settings: the datamodule is built once per
            # agent, and every trial and every agent must see the same graphs
            # so that trials differ only by hyperparameters.
            for key in ("subset_frac", "subset_seed"):
                if key in self.sweep_config["parameters"]:
                    dm_config["dataset"][key] = self.sweep_config["parameters"][key][
                        "values"
                    ][0]

            forward_sweep_dataset_options(self.sweep_config["parameters"], dm_config["dataset"])
            self.dm = LMDBDataModule(config=dm_config)

        else:
            self.extra_keys = self.sweep_config["parameters"]["extra_keys"]["values"][0]

            dm_config = {
                "dataset": {
                    "verbose": self.sweep_config["parameters"]["verbose"]["values"][0],
                    "allowed_ring_size": self.sweep_config["parameters"][
                        "allowed_ring_size"
                    ]["values"][0],
                    "allowed_charges": self.sweep_config["parameters"][
                        "allowed_charges"
                    ]["values"][0],
                    "element_set": self.sweep_config["parameters"]["element_set"][
                        "values"
                    ][0],
                    "per_atom": self.sweep_config["parameters"]["per_atom"]["values"][
                        0
                    ],
                    "allowed_spins": self.sweep_config["parameters"]["allowed_spins"][
                        "values"
                    ][0],
                    "self_loop": self.sweep_config["parameters"]["self_loop"]["values"][
                        0
                    ],
                    "extra_keys": self.extra_keys,
                    "target_dict": self.sweep_config["parameters"]["target_dict"][
                        "values"
                    ][0],
                    "extra_dataset_info": self.sweep_config["parameters"][
                        "extra_dataset_info"
                    ]["values"][0],
                    "debug": self.sweep_config["parameters"]["debug"]["values"][0],
                    "log_scale_features": self.sweep_config["parameters"][
                        "log_scale_features"
                    ]["values"][0],
                    "log_scale_targets": self.sweep_config["parameters"][
                        "log_scale_targets"
                    ]["values"][0],
                    "standard_scale_features": self.sweep_config["parameters"][
                        "standard_scale_features"
                    ]["values"][0],
                    "standard_scale_targets": self.sweep_config["parameters"][
                        "standard_scale_targets"
                    ]["values"][0],
                    "val_prop": self.sweep_config["parameters"]["val_prop"]["values"][
                        0
                    ],
                    "test_prop": self.sweep_config["parameters"]["test_prop"]["values"][
                        0
                    ],
                    "seed": self.sweep_config["parameters"]["seed"]["values"][0],
                    "train_batch_size": self.sweep_config["parameters"][
                        "train_batch_size"
                    ]["values"][0],
                    "train_dataset_loc": self.dataset_loc,
                    "num_workers": self.sweep_config["parameters"]["num_workers"][
                        "values"
                    ][0],
                    "persistent_workers": self.sweep_config["parameters"][
                        "persistent_workers"
                    ]["values"][0],
                    "pin_memory": self.sweep_config["parameters"]["pin_memory"][
                        "values"
                    ][0],
                    "bond_key": self.sweep_config["parameters"]["bond_key"]["values"][
                        0
                    ],
                    "map_key": self.sweep_config["parameters"]["map_key"]["values"][0],
                },
            }
            logger.info("config settings:")
            for k, v in dm_config.items():
                logger.info("Level - %s", k)
                for kk, vv in v.items():
                    logger.info("%s\t\t%s", str(kk).ljust(20), str(vv).ljust(20))
            self.dm = QTAIMNodeTaskDataModule(config=dm_config)

        self.dm.setup(stage="fit")
        self.feature_names = self.dm.train_dataset.feature_names
        self.feature_size = self.dm.train_dataset.feature_size
        self.config = dm_config

    def make_model(self, config):
        # config["model"]["in_feats"] = self.in_feats
        config["model"]["atom_feature_size"] = self.feature_size["atom"]
        config["model"]["bond_feature_size"] = self.feature_size["bond"]
        config["model"]["global_feature_size"] = self.feature_size["global"]

        if "target_dict" not in config["model"]:
            config["model"]["target_dict"] = self.config["dataset"]["target_dict"]

        logger.info("config settings:")
        logger.info("atom_feature_size: %s", config["model"]["atom_feature_size"])
        logger.info("bond_feature_size: %s", config["model"]["bond_feature_size"])
        logger.info("global_feature_size: %s", config["model"]["global_feature_size"])
        logger.info("target_dict: %s", config["model"]["target_dict"])
        model = load_node_level_model_from_config(config["model"])
        return model

    def train(self):
        with wandb.init(project=self.wandb_name, entity=self.wandb_entity) as run:
            init_config = wandb.config
            config = {
                "model": {
                    "n_conv_layers": init_config["n_conv_layers"],
                    "resid_n_graph_convs": init_config["resid_n_graph_convs"],
                    # "target_dict": target_dict,  # check
                    "conv_fn": init_config["conv_fn"],
                    "dropout": init_config["dropout"],
                    "batch_norm": init_config["batch_norm"],
                    "activation": init_config["activation"],
                    "classifier": False,
                    "bias": init_config["bias"],
                    "norm": init_config["norm"],
                    "aggregate": init_config["aggregate"],
                    "lr": init_config["lr"],
                    "initializer": init_config["initializer"],
                    "scheduler_name": init_config["scheduler_name"],
                    "weight_decay": init_config["weight_decay"],
                    "lr_plateau_patience": init_config["lr_plateau_patience"],
                    "lr_scale_factor": init_config["lr_scale_factor"],
                    "loss_fn": init_config["loss_fn"],
                    "embedding_size": init_config["embedding_size"],
                    "lstm_iters": init_config.get("lstm_iters", 3),
                    "lstm_layers": init_config.get("lstm_layers", 1),
                    # "output_dims": init_config["output_dims"],  # check
                    "num_heads_gat": init_config["num_heads_gat"],
                    "dropout_feat_gat": init_config["dropout_feat_gat"],
                    "dropout_attn_gat": init_config["dropout_attn_gat"],
                    "hidden_size": init_config["hidden_size"],
                    "residual_gat": init_config["residual_gat"],
                    "restore": init_config["restore"],
                    "max_epochs": init_config["max_epochs"],
                    "compiled": init_config["compiled"],
                },
                "dataset": {},
                "optim": {
                    "num_workers": init_config["num_workers"],
                    "num_devices": init_config["num_devices"],
                    "num_nodes": init_config["num_nodes"],
                    "accumulate_grad_batches": init_config["accumulate_grad_batches"],
                    "gradient_clip_val": init_config["gradient_clip_val"],
                    "precision": init_config["precision"],
                    "strategy": init_config["strategy"],
                    "train_batch_size": init_config["train_batch_size"],
                    "num_sanity_val_steps": init_config.get(
                        "num_sanity_val_steps", 2
                    ),
                },
            }

            if self.lmdbs:
                config["dataset"]["train_lmdb"] = init_config["train_lmdb"]
                if "val_lmdb" in init_config:
                    config["dataset"]["val_lmdb"] = init_config["val_lmdb"]
                if "test_lmdb" in init_config:
                    config["dataset"]["test_lmdb"] = init_config["test_lmdb"]
                # config["model"]["target_dict"] = {"global": ["value"]}

            else:

                config["dataset"] = {
                    "element_set": init_config["element_set"],
                    "per_atom": init_config["per_atom"],
                    "allowed_spins": init_config["allowed_spins"],
                    "allowed_charges": init_config["allowed_charges"],
                    "allowed_ring_size": init_config["allowed_ring_size"],
                    "self_loop": init_config["self_loop"],
                    "extra_keys": init_config["extra_keys"],
                    "target_dict": init_config["target_dict"],
                    "extra_dataset_info": init_config["extra_dataset_info"],
                    "debug": init_config["debug"],
                    "log_scale_features": init_config["log_scale_features"],
                    "log_scale_targets": init_config["log_scale_targets"],
                    "standard_scale_features": init_config["standard_scale_features"],
                    "standard_scale_targets": init_config["standard_scale_targets"],
                    "val_prop": init_config["val_prop"],
                    "test_prop": init_config["test_prop"],
                    "seed": init_config["seed"],
                    "verbose": init_config["verbose"],
                    "train_batch_size": init_config["train_batch_size"],
                    "bond_key": init_config["bond_key"],
                    "map_key": init_config["map_key"],
                }
                config["model"]["target_dict"] = init_config["target_dict"]

            # make helper to convert from old config to new config

            # optional settings outside the required key lists above (see utils/training.py)
            forward_sweep_options(
                init_config, config,
                model_keys=(*ENCODER_DEFAULTS, *SWEEP_MODEL_KEYS, *SWEEP_NODE_MODEL_KEYS),
                data_config=self.dm.config if self.lmdbs else None,
            )
            model = self.make_model(config)
            # log dataset
            wandb.log({"dataset": self.dataset_loc})

            checkpoint_callback = ModelCheckpoint(
                dirpath=self.log_save_dir,
                filename="model_lightning_{epoch:03d}-{val_loss:.4f}",
                monitor="val_loss",
                mode="min",
                auto_insert_metric_name=True,
                save_last=True,
            )

            early_stopping_callback = EarlyStopping(
                monitor="val_loss",
                min_delta=0.00,
                patience=200,
                verbose=False,
                mode="min",
            )
            lr_monitor = LearningRateMonitor(logging_interval="step")
            logger_wb = WandbLogger(name="test_logs")

            self.dm.setup(stage="fit")
            train_dl = self.dm.train_dataloader()
            _, _ = next(iter(train_dl))

            trainer = build_trainer(
                config,
                loggers=[logger_wb],
                callbacks=[early_stopping_callback, lr_monitor, checkpoint_callback],
                accelerator="gpu",
                default_root_dir=self.log_save_dir,
            )

            trainer.fit(model, self.dm)
            if self.lmdbs:
                if "test_lmdb" in config["dataset"]:
                    trainer.test(model, self.dm, ckpt_path=best_ckpt_path(trainer), weights_only=False)
            else:
                if config["dataset"]["test_prop"] > 0.0:
                    trainer.test(model, self.dm, ckpt_path=best_ckpt_path(trainer), weights_only=False)

        run.finish()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("-method", type=str, default="bayes")
    parser.add_argument("--debug", default=False, action="store_true")
    parser.add_argument("--use_lmdb", default=False, action="store_true")
    parser.add_argument(
        "-dataset_loc", type=str, default="../../dataset/qm_9_merge_3_qtaim.json"
    )
    parser.add_argument("-log_save_dir", type=str, default="./logs_lightning/")
    parser.add_argument("-project_name", type=str, default="qtaim_embed_lightning")
    parser.add_argument("-sweep_config", type=str, default="./sweep_config.json")
    parser.add_argument(
        "-sweep_id",
        type=str,
        default=None,
        help="join this existing sweep instead of creating one. Every worker "
        "of a multi-task launch must pass the same id, otherwise each task "
        "registers its own sweep and the searches never share results.",
    )
    parser.add_argument(
        "--create_sweep_only",
        action="store_true",
        help="register the sweep, print its id, and exit without running an agent",
    )
    parser.add_argument("-wandb_entity", type=str, default="santi")
    parser.add_argument("-count", type=int, default=3000)

    args = parser.parse_args()
    method = str(args.method)
    debug = bool(args.debug)

    dataset_loc = args.dataset_loc
    log_save_dir = args.log_save_dir
    wandb_project_name = args.project_name
    sweep_config_loc = args.sweep_config
    use_lmdb = args.use_lmdb
    wandb_entity = args.wandb_entity
    count = args.count
    sweep_config = {}
    with open(sweep_config_loc, "r") as f:
        sweep_params = json.load(f)
    sweep_params["debug"] = {"values": [debug]}
    sweep_params["lmdb"] = {"values": [use_lmdb]}
    sweep_config["parameters"] = sweep_params
    # sweep_config["log_save_dir"] = log_save_dir
    if method == "bayes":
        sweep_config["method"] = method
        sweep_config["metric"] = {"name": "val_loss", "goal": "minimize"}

    # wandb loop
    if args.sweep_id is not None:
        sweep_id = args.sweep_id
        logger.info("joining existing sweep: %s", sweep_id)
    else:
        sweep_id = wandb.sweep(
            sweep_config, project=wandb_project_name, entity=wandb_entity
        )
        logger.info("created sweep: %s", sweep_id)
        if args.create_sweep_only:
            # stdout only; a returned value becomes the console script's exit status
            print(sweep_id)
            return None
    training_obj = TrainingObject(
        sweep_config,
        log_save_dir,
        dataset_loc=dataset_loc,
        project_name=wandb_project_name,
        wandb_entity=wandb_entity,
        lmdbs=use_lmdb,
    )

    logger.info("method: %s", method)
    # print("on_gpu: {}".format(on_gpu))
    logger.info("debug: %s", debug)
    logger.info("dataset_loc: %s", dataset_loc)
    logger.info("log_save_dir: %s", log_save_dir)
    logger.info("wandb_project_name: %s", wandb_project_name)
    logger.info("sweep_config_loc: %s", sweep_config_loc)
    logger.info("use_lmdb: %s", use_lmdb)
    # project= is required: a bare sweep id carries no project, and when the
    # agent joins a sweep created by another process (-sweep_id) there is no
    # wandb.sweep() call in this process to have set the default. Without it the
    # agent registers against a nonexistent project and 404s.
    wandb.agent(
        sweep_id,
        function=training_obj.train,
        count=count,
        entity=wandb_entity,
        project=wandb_project_name,
    )
