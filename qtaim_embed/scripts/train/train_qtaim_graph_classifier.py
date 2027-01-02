#!/usr/bin/env python3

import logging
import argparse, torch, json


logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(name)s - %(message)s")
logger = logging.getLogger(__name__)
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger
from pytorch_lightning.callbacks import (
    LearningRateMonitor,
    EarlyStopping,
    ModelCheckpoint,
)
from qtaim_embed.utils.training import best_ckpt_path, build_trainer, sync_layer_order_with_checkpoint
from qtaim_embed.core.datamodule import QTAIMGraphTaskClassifyDataModule, LMDBDataModule
from qtaim_embed.models.utils import LogParameters, load_graph_level_model_from_config
from qtaim_embed.utils.data import get_default_graph_level_config_classif


torch.set_float32_matmul_precision("high")  # might have to disable on older GPUs
torch.multiprocessing.set_sharing_strategy("file_system")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--on_gpu", default=False, action="store_true")
    parser.add_argument("--debug", default=False, action="store_true")
    parser.add_argument("-project_name", type=str, default="qtaim_embed_test")
    parser.add_argument("-dataset_loc", type=str, default=None)
    parser.add_argument("-log_save_dir", type=str, default="./test_logs/")
    parser.add_argument("-config", type=str, default=None)
    parser.add_argument("-wandb_entity", type=str, default="santi")
    parser.add_argument("--use_lmdb", default=False, action="store_true")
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
        "--test_only",
        type=str,
        default=None,
        help="checkpoint to score on the test split; skips fit entirely",
    )

    args = parser.parse_args()

    on_gpu = bool(args.on_gpu)
    debug = bool(args.debug)
    use_lmdb = bool(args.use_lmdb)
    project_name = args.project_name
    dataset_loc = args.dataset_loc
    log_save_dir = args.log_save_dir
    wandb_entity = args.wandb_entity
    config = args.config

    if config is None:
        config = get_default_graph_level_config_classif()
    else:
        with open(config, "r") as f:
            config = json.load(f)

    if config["optim"]["precision"] == "16":
        config["optim"]["precision"] = "16-mixed"
    elif config["optim"]["precision"] == "32":
        config["optim"]["precision"] = int(config["optim"]["precision"])

    # set log save dir
    config["dataset"]["log_save_dir"] = log_save_dir
    # CLI overrides both worker settings (pickle datamodules read dataset.*, LMDB ones optim.*)
    if args.num_workers is not None:
        config["dataset"]["num_workers"] = args.num_workers
        config["optim"]["num_workers"] = args.num_workers

    if use_lmdb:
        logger.info("Using LMDBs")
        dm = LMDBDataModule(config=config)
        config["model"]["target_dict"]["global"] = config["dataset"]["target_list"]
    else:
        # dataset
        if dataset_loc is not None:
            config["dataset"]["train_dataset_loc"] = dataset_loc

        if debug:
            config["dataset"]["debug"] = debug

        dm = QTAIMGraphTaskClassifyDataModule(config=config)
        config["model"]["target_dict"]["global"] = config["dataset"]["target_list"]

    if args.num_devices is not None:
        config["optim"]["num_devices"] = args.num_devices

    logger.info("config_settings")

    # setup() runs on all ranks (DDP-safe); prepare_data() is a no-op
    dm.setup(stage="fit")

    feature_size = dm.train_dataset.feature_size

    config["model"]["classifier"] = True
    config["model"]["atom_feature_size"] = feature_size["atom"]
    config["model"]["bond_feature_size"] = feature_size["bond"]
    config["model"]["global_feature_size"] = feature_size["global"]

    logger.info("config_settings")
    for k, v in config.items():
        logger.info("%s\t\t\t%s", str(k).ljust(20), str(v).ljust(20))

    sync_layer_order_with_checkpoint(config["model"], args.test_only)
    model = load_graph_level_model_from_config(config["model"])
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
        filename="model_lightning_{epoch:02d}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        auto_insert_metric_name=True,
        save_last=True,
    )

    early_stopping_callback = EarlyStopping(
        monitor="val_loss",
        min_delta=0.00,
        patience=config["model"].get("extra_stop_patience", 200),
        verbose=False,
        mode="min",
    )

    # DDP Strategy Note:
    # This project requires strategy="ddp" (not "ddp_spawn") for multi-GPU
    # training. LMDB datasets use lazy per-worker env init that is compatible
    # with fork-based DDP but not spawn-based ddp_spawn (LMDB environments
    # are not picklable). For PCIe GPUs without NVLink (e.g. A5000), set
    # NCCL_P2P_DISABLE=1 before launching.
    trainer = build_trainer(
        config,
        loggers=[logger_tb, logger_wb],
        callbacks=[early_stopping_callback, lr_monitor, log_parameters, checkpoint_callback],
        accelerator="gpu",
        default_root_dir=config["dataset"]["log_save_dir"],
    )

    logger_wb.log_hyperparams({**config["dataset"], **config["optim"]})

    if args.test_only:
        logger.info("test_only: scoring %s, skipping fit", args.test_only)
        trainer.test(model, dm, ckpt_path=args.test_only, weights_only=False)
        logger_wb.experiment.finish()
        return None

    trainer.fit(model, dm)

    if use_lmdb:
        if "test_lmdb" in config["dataset"]:
            trainer.test(model, dm, ckpt_path=best_ckpt_path(trainer), weights_only=False)
    else:
        if config["dataset"]["test_prop"] > 0.0:
            trainer.test(model, dm, ckpt_path=best_ckpt_path(trainer), weights_only=False)

    logger_wb.experiment.finish()


if __name__ == "__main__":
    main()
