#!/usr/bin/env python3

import logging
import argparse, torch, json
import numpy as np
from copy import deepcopy
import pandas as pd


logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(name)s - %(message)s")
logger = logging.getLogger(__name__)
from pytorch_lightning import seed_everything
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger
from pytorch_lightning.callbacks import (
    LearningRateMonitor,
    EarlyStopping,
    ModelCheckpoint,
)
from qtaim_embed.utils.training import best_ckpt_path, build_trainer, sync_layer_order_with_checkpoint


from qtaim_embed.utils.data import get_default_node_level_config
from qtaim_embed.core.datamodule import QTAIMNodeTaskDataModule, LMDBDataModule
from qtaim_embed.models.utils import LogParameters, load_node_level_model_from_config

torch.set_float32_matmul_precision("high")  # might have to disable on older GPUs
torch.multiprocessing.set_sharing_strategy("file_system")


def main(argv=None):
    # print("here")
    parser = argparse.ArgumentParser()
    parser.add_argument("-config", type=str, default=None)

    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--use_lmdb", default=False, action="store_true")
    parser.add_argument("--log_save_dir", type=str, default="./test_logs/")
    parser.add_argument("--wandb_entity", type=str, default="santi")
    parser.add_argument("--project_name", type=str, default="qtaim_embed_test")
    parser.add_argument("--dataset_loc", type=str, default=None)
    parser.add_argument("--dataset_test_loc", type=str, default=None)
    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="DataLoader workers; overrides both dataset.num_workers and optim.num_workers when set",
    )

    parser.add_argument(
        "--num_devices",
        type=int,
        default=None,
        help="GPUs to use; overrides optim.num_devices. SLURM refuses a mismatch "
             "with --ntasks-per-node, so an interactive node with one task needs 1",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="random seed for weight init, dropout and shuffling; overrides "
             "optim.train_seed. Unset in both places leaves the run unseeded",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Lightning checkpoint (e.g. last.ckpt) to resume fit from, restoring "
             "optimizer, scheduler, epoch and callback (early stopping) state",
    )
    parser.add_argument(
        "--test_only",
        type=str,
        default=None,
        help="checkpoint to score on the test split; skips fit entirely",
    )

    args = parser.parse_args()

    debug = bool(args.debug)
    use_lmdb = bool(args.use_lmdb)
    project_name = args.project_name
    dataset_loc = args.dataset_loc
    dataset_test_loc = args.dataset_test_loc
    log_save_dir = args.log_save_dir
    wandb_entity = args.wandb_entity
    config = args.config

    # log options
    logger.info("debug: %s", debug)
    logger.info("use_lmdb: %s", use_lmdb)
    logger.info("project_name: %s", project_name)
    logger.info("dataset_loc: %s", dataset_loc)
    logger.info("dataset_test_loc: %s", dataset_test_loc)
    logger.info("log_save_dir: %s", log_save_dir)
    logger.info("wandb_entity: %s", wandb_entity)
    logger.info("config: %s", config)

    if config is None:
        logger.info("Using default config")
        config = get_default_node_level_config()
    else:
        with open(config, "r") as f:
            config = json.load(f)

    # set log save dir
    config["dataset"]["log_save_dir"] = log_save_dir
    # CLI overrides both worker settings (pickle datamodules read dataset.*, LMDB ones optim.*)
    if args.num_workers is not None:
        config["dataset"]["num_workers"] = args.num_workers
        config["optim"]["num_workers"] = args.num_workers

    if args.num_devices is not None:
        config["optim"]["num_devices"] = args.num_devices

    # Seed before the datamodule and model are built. Every DDP rank runs this
    # with the same value, and seed_everything exports PL_GLOBAL_SEED, which
    # Lightning's distributed sampler shuffles with. optim.train_seed is logged
    # to W&B with the other optim settings.
    if args.seed is not None:
        config["optim"]["train_seed"] = args.seed
    train_seed = config["optim"].get("train_seed")
    if train_seed is not None:
        seed_everything(int(train_seed), workers=True)
    logger.info("train_seed: %s", train_seed)

    logger.info("config_settings")

    # for k, v in config.items():
    #    print("{}\t\t\t{}".format(str(k).ljust(20), str(v).ljust(20)))
    if "target_dict" not in config["dataset"]:
        config["model"]["target_dict"] = config["dataset"]["target_dict"]
    if "target_dict" not in config["model"]:
        config["model"]["target_dict"] = config["dataset"]["target_dict"]

    if use_lmdb:
        logger.info("Using LMDBs")
        dm = LMDBDataModule(config=config)

    else:
        assert dataset_loc is not None, "dataset_loc must be provided if not using lmdb"
        # dataset
        config["dataset"]["train_dataset_loc"] = dataset_loc
        extra_keys = config["dataset"]["extra_keys"]

        if debug:
            config["dataset"]["debug"] = debug

        if config["optim"]["precision"] == "16":
            config["optim"]["precision"] = "16-mixed"
        elif config["optim"]["precision"] == "32":
            config["optim"]["precision"] = int(config["optim"]["precision"])

        dm = QTAIMNodeTaskDataModule(config=config)
        # config["model"]["target_dict"]["global"] = config["dataset"]["target_list"]

        if dataset_test_loc is not None:
            test_config = deepcopy(config)
            test_config["dataset"]["test_dataset_loc"] = dataset_test_loc
            dm_test = QTAIMNodeTaskDataModule(
                config=test_config,
            )
            dm_test.setup(stage="test")

    # setup() runs on all ranks (DDP-safe); prepare_data() is a no-op
    dm.setup(stage="fit")
    feature_names = dm.train_dataset.feature_names
    feature_size = dm.train_dataset.feature_size
    logger.debug("feature_names=%s, feature_size=%s", feature_names, feature_size)
    logger.debug("feature size dict: %s", feature_size)
    config["model"]["atom_feature_size"] = feature_size["atom"]
    config["model"]["bond_feature_size"] = feature_size["bond"]
    config["model"]["global_feature_size"] = feature_size["global"]

    logger.info("config_settings")
    for k, v in config.items():
        logger.info("%s\t\t\t%s", str(k).ljust(20), str(v).ljust(20))

    logger.info("config_settings")
    sync_layer_order_with_checkpoint(config["model"], args.test_only or args.resume)
    model = load_node_level_model_from_config(config["model"])
    logger.info("Model constructed")

    log_parameters = LogParameters()
    logger_tb = TensorBoardLogger(
        config["dataset"]["log_save_dir"], name="test_logs"
    )
    logger_wb = WandbLogger(
        project=project_name, name=None, entity=wandb_entity
    )
    lr_monitor = LearningRateMonitor(logging_interval="step")

    checkpoint_callback = ModelCheckpoint(
        dirpath=config["dataset"]["log_save_dir"],
        filename="model_lightning_{epoch:03d}-{val_loss:.4f}",
        # the model's monitor (also its LR scheduler's): val_mae, scalar heads
        # only, unless the model has vector targets or model.monitor says otherwise
        monitor=getattr(model.hparams, "monitor", None) or "val_mae",
        mode="min",
        auto_insert_metric_name=True,
    )
    # last.ckpt every epoch for --resume. save_last on the callback above only
    # copies its top-k saves, so last.ckpt would lag at the best epoch and a
    # resume would redo every epoch since. Listed after checkpoint_callback so
    # best_ckpt_path() still returns the best val_mae checkpoint.
    latest_callback = ModelCheckpoint(
        dirpath=config["dataset"]["log_save_dir"],
        filename="last",
        enable_version_counter=False,
    )

    early_stopping_callback = EarlyStopping(
        monitor="val_loss",
        min_delta=0.00,
        patience=config["model"]["extra_stop_patience"],
        verbose=False,
        mode="min",
    )

    dm.setup(stage="fit")
    val_dl = dm.train_dataloader()
    _, _ = next(iter(val_dl))

    # DDP Strategy Note:
    # This project requires strategy="ddp" (not "ddp_spawn") for multi-GPU
    # training. LMDB datasets use lazy per-worker env init that is compatible
    # with fork-based DDP but not spawn-based ddp_spawn (LMDB environments
    # are not picklable). For PCIe GPUs without NVLink (e.g. A5000), set
    # NCCL_P2P_DISABLE=1 before launching.
    trainer = build_trainer(
        config,
        loggers=[logger_tb, logger_wb],
        callbacks=[
            early_stopping_callback, lr_monitor, log_parameters,
            checkpoint_callback, latest_callback,
        ],
        accelerator="gpu",
        default_root_dir=config["dataset"]["log_save_dir"],
    )

    # log dataset and optim settings from config
    logger_wb.log_hyperparams({**config["dataset"], **config["optim"]})

    logger.info("Dataset and optim settings logged")
    logger.info("Fitting model")
    if args.test_only:
        logger.info("test_only: scoring %s, skipping fit", args.test_only)
        trainer.test(model, dm, ckpt_path=args.test_only, weights_only=False)
        logger_wb.experiment.finish()
        return None

    if args.resume:
        logger.info("resuming fit from %s", args.resume)
    trainer.fit(model, dm, ckpt_path=args.resume, weights_only=False)

    logger.info("Model fitted, testing")
    if use_lmdb:
        if "test_lmdb" in config["dataset"]:
            trainer.test(model, dm, ckpt_path=best_ckpt_path(trainer), weights_only=False)

    else:
        if config["dataset"]["test_prop"] > 0.0:
            trainer.test(model, dm, ckpt_path=best_ckpt_path(trainer), weights_only=False)

    logger_wb.experiment.finish()
