"""Shared pl.Trainer construction for the training entry points.

Ten scripts build a Trainer by hand and drift (num_sanity_val_steps reached
three of them, LinearWarmup another three). New scripts call build_trainer;
existing ones migrate as they are touched (docs/todos/037).
"""

import logging
import os
from typing import List, Optional, Sequence

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import Callback, ModelCheckpoint
from pytorch_lightning.strategies import DDPStrategy

logger = logging.getLogger(__name__)


def sync_layer_order_with_checkpoint(model_config: dict, ckpt_path: Optional[str]) -> None:
    """Set model_config["bn_before_activation"] to the value `ckpt_path` was trained with.

    --test_only and --resume build the model from the config and then load only
    the checkpoint's state dict, so the layer order has to be the one the
    weights were trained with. The loaders default the key to True; a config
    written before the key existed would otherwise rebuild a False checkpoint
    with batch norm first and a linear final layer (silently when batch_norm is
    off, since the state-dict keys match). Checkpoints that predate the key
    were trained with False, the model constructors' default. No-op without a
    checkpoint path, and for anything that is not a local file: the Trainer
    resolves "last", "best", "hpc" and remote paths itself, after the model is
    built, so those keep the config value.
    """
    if not ckpt_path:
        return
    if not os.path.isfile(ckpt_path):
        logger.warning(
            "cannot read bn_before_activation from %r before the model is built, so the config value "
            "is used; pass the checkpoint file itself if the config predates that key", ckpt_path,
        )
        return
    hparams = torch.load(ckpt_path, map_location="cpu", weights_only=False).get("hyper_parameters", {})
    trained = bool(hparams.get("bn_before_activation", False))
    configured = model_config.get("bn_before_activation")
    if configured is not None and bool(configured) != trained:
        logger.warning(
            "model.bn_before_activation is %s in the config but %s was trained with %s; using %s",
            configured, ckpt_path, trained, trained,
        )
    model_config["bn_before_activation"] = trained


# Optional settings a W&B sweep may carry. The sweep scripts build each trial
# config from a fixed list of required keys, so anything outside that list has
# to be forwarded explicitly or the trial silently trains with the default
# while W&B records the swept value.
SWEEP_OPTIM_KEYS = ("warmup_epochs",)
SWEEP_DATASET_KEYS = ("bucketing", "bucket_grid", "bucketing_eval", "bucket_drop_last", "bucket_cache_dir")
SWEEP_MODEL_KEYS = ("bn_before_activation", "global_aggr", "dense_grid", "compile_mode")
SWEEP_NODE_MODEL_KEYS = (
    "vector_targets", "vector_scales", "vector_loss_weight", "vector_head_hidden", "vector_columns", "monitor",
)


def forward_sweep_options(
    trial, config: dict, model_keys: Sequence[str] = (), data_config: Optional[dict] = None
) -> None:
    """Copy the optional settings of a sweep trial into its trial config.

    `trial` is wandb.config (or a dict). optim.warmup_epochs is always
    forwarded since every sweep script builds its Trainer with build_trainer;
    `model_keys` are the optional keys the script's model understands. Absent
    keys are left out, so the loaders' defaults still apply. The bucketing
    settings come from `data_config`, the config the data module was built
    with, not from the trial: build_trainer has to agree with the loaders that
    already exist.
    """
    for section, keys in (("optim", SWEEP_OPTIM_KEYS), ("model", model_keys)):
        for key in keys:
            if key in trial:
                config[section][key] = trial[key]
    if data_config is not None:
        for key in SWEEP_DATASET_KEYS:
            if key in data_config["dataset"]:
                config["dataset"][key] = data_config["dataset"][key]


def _single_sweep_value(parameters: dict, key: str):
    spec = parameters[key]
    values = spec["values"] if "values" in spec else [spec["value"]]
    if len(values) != 1:
        raise ValueError(
            f"sweep parameter {key!r} lists {len(values)} values, but it configures the data module, "
            "which is built once per agent before any trial: give it a single value"
        )
    return values[0]


def forward_sweep_dataset_options(parameters: dict, dataset_config: dict) -> None:
    """Copy the bucketing settings of a sweep's parameter block into a data-module config.

    The data module is built once per agent, before any trial, so these cannot
    be swept: a parameter with several values raises instead of silently
    training every trial on the first. With bucketing on and no bucket_grid,
    the grid is the sweep's dense_grid: the sampler stamps its padded shape on
    each batch and the dense model pads to that, not to its own dense_grid.
    """
    for key in SWEEP_DATASET_KEYS:
        if key in parameters:
            dataset_config[key] = _single_sweep_value(parameters, key)
    if dataset_config.get("bucketing") and "bucket_grid" not in dataset_config and "dense_grid" in parameters:
        dataset_config["bucket_grid"] = _single_sweep_value(parameters, "dense_grid")


def build_trainer(
    config: dict,
    loggers: list,
    callbacks: List[Callback],
    accelerator: str = "auto",
    default_root_dir: Optional[str] = None,
) -> pl.Trainer:
    """Trainer from config["model"]["max_epochs"] and config["optim"].

    Honours optim.num_devices, num_nodes, gradient_clip_val,
    accumulate_grad_batches, strategy ("ddp" -> DDPStrategy with unused-parameter
    detection), precision, num_sanity_val_steps (default 2), warmup_epochs
    (adds LinearWarmup when > 0) and dataset.bucketing (disables Lightning's
    distributed sampler, BucketBatchSampler shards by rank itself).
    """
    optim = config["optim"]
    model_cfg = config.get("model", {})
    if (
        model_cfg.get("compiled")
        and model_cfg.get("conv_fn") == "ResidualBlockDense"
        and optim.get("accumulate_grad_batches", 1) > 1
        and model_cfg.get("compile_mode", "reduce-overhead") == "reduce-overhead"
    ):
        raise ValueError(
            "accumulate_grad_batches > 1 with compiled ResidualBlockDense needs "
            'model.compile_mode = "default": accumulated .grad tensors alias CUDA-graph '
            "outputs and are overwritten by the next replay (2026-09-09)."
        )
    callbacks = list(callbacks)
    if optim.get("warmup_epochs", 0) > 0:
        from qtaim_embed.models.utils import LinearWarmup

        callbacks.append(LinearWarmup(optim["warmup_epochs"]))
    return pl.Trainer(
        max_epochs=config["model"]["max_epochs"],
        accelerator=accelerator,
        devices=optim.get("num_devices", 1),
        num_nodes=optim.get("num_nodes", 1),
        gradient_clip_val=optim.get("gradient_clip_val", 0.0),
        accumulate_grad_batches=optim.get("accumulate_grad_batches", 1),
        enable_progress_bar=True,
        callbacks=callbacks,
        enable_checkpointing=True,
        strategy=(
            DDPStrategy(find_unused_parameters=True)
            if optim.get("strategy", "auto") == "ddp"
            else optim.get("strategy", "auto")
        ),
        default_root_dir=default_root_dir or config["dataset"].get("log_save_dir"),
        # BucketBatchSampler shards itself by rank; Lightning must not wrap it
        use_distributed_sampler=not config["dataset"].get("bucketing", False),
        logger=loggers,
        precision=optim.get("precision", 32),
        num_sanity_val_steps=optim.get("num_sanity_val_steps", 2),
    )


def best_ckpt_path(trainer: pl.Trainer) -> Optional[str]:
    """Path of the best checkpoint saved during this run, or None.

    `trainer.test(model, dm)` with no ckpt_path scores whatever weights the
    model currently holds, i.e. the last epoch, not the checkpoint that was
    selected on the monitored metric. Pass this as ckpt_path to score the
    selected checkpoint instead. None (nothing was saved) keeps the current
    weights, which is the only sensible fallback.
    """
    for cb in trainer.callbacks:
        if isinstance(cb, ModelCheckpoint) and cb.best_model_path:
            return cb.best_model_path
    return None
