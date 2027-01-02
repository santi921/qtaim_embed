"""The sweep scripts build each trial's config from a fixed key list; optional
sweep parameters (encoder_*, warmup, bucketing, layer order, vector head) must
reach the trial config instead of silently falling back to the defaults while
W&B records the swept value."""

import importlib
import json
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from qtaim_embed.models.encoders import ENCODER_DEFAULTS
from qtaim_embed.utils.training import forward_sweep_dataset_options, forward_sweep_options

# sweep files are gitignored (*json) and only exist where the sweeps are run;
# the file-based test below covers whichever are present
SWEEP_DIR = Path(__file__).resolve().parents[1] / "profiling" / "train_configs"
SWEEP_FILES = sorted(SWEEP_DIR.glob("sweep_*node*.json"))

ENCODER_TRIALS = {
    "schnet": {"encoder_fn": "schnet", "encoder_hidden": 32, "encoder_cutoff": 4.5, "encoder_num_gaussians": 25},
    "dimenetpp": {"encoder_fn": "dimenetpp", "encoder_cutoff": 4.0, "encoder_num_radial": 8, "encoder_max_neighbors": 12},
    "equivariant": {"encoder_fn": "equivariant", "encoder_lmax": 2, "encoder_tp": "channelwise"},
}


class _Stop(Exception):
    pass


class _Trial(dict):
    """A sweep trial: every required key resolves, only the given keys are `in` it."""

    def __missing__(self, key):
        return 0


def _trial_config(monkeypatch, script, trial, data_config=None):
    """The config TrainingObject.train() hands to make_model for `trial`.

    `data_config` stands for the "dataset" section the data module was built with.
    """
    module = importlib.import_module(f"qtaim_embed.scripts.train.{script}")

    class FakeWandb:
        config = trial

        @staticmethod
        @contextmanager
        def init(**kwargs):
            yield None

    monkeypatch.setattr(module, "wandb", FakeWandb)
    captured = {}

    def make_model(config):
        captured.update(deepcopy(config))
        raise _Stop

    obj = object.__new__(module.TrainingObject)
    obj.lmdbs = True
    obj.wandb_name, obj.wandb_entity = "p", "e"
    # read by the classifier and link scripts while they build the trial config
    obj.dataset_loc, obj.log_save_dir, obj.input_size, obj.impute = "unused.pkl", "unused", 8, False
    obj.make_model = make_model
    obj.dm = SimpleNamespace(config={"dataset": dict(data_config or {})})
    with pytest.raises(_Stop):
        obj.train()
    return captured


@pytest.mark.parametrize("script", ["bayes_opt_node", "bayes_opt_graph", "bayes_opt_graph_classifier"])
@pytest.mark.parametrize("name", sorted(ENCODER_TRIALS))
def test_encoder_keys_reach_trial_model(monkeypatch, script, name):
    trial = _Trial(ENCODER_TRIALS[name])
    model_cfg = _trial_config(monkeypatch, script, trial)["model"]
    assert model_cfg["encoder_fn"] == name
    assert {k: model_cfg[k] for k in trial} == dict(trial)


@pytest.mark.parametrize("script", ["bayes_opt_node", "bayes_opt_graph", "bayes_opt_graph_classifier", "bayes_opt_link"])
def test_sweep_without_optional_keys_adds_none(monkeypatch, script):
    config = _trial_config(monkeypatch, script, _Trial())
    assert not any(k in config["model"] for k in ENCODER_DEFAULTS)
    assert "bn_before_activation" not in config["model"]
    assert "warmup_epochs" not in config["optim"]
    assert "bucketing" not in config["dataset"]


@pytest.mark.parametrize("script", ["bayes_opt_node", "bayes_opt_graph", "bayes_opt_graph_classifier", "bayes_opt_link"])
def test_warmup_reaches_every_sweep(monkeypatch, script):
    config = _trial_config(monkeypatch, script, _Trial(warmup_epochs=2))
    assert config["optim"]["warmup_epochs"] == 2


@pytest.mark.parametrize("script", ["bayes_opt_node", "bayes_opt_graph", "bayes_opt_graph_classifier"])
def test_layer_order_and_dense_knobs_reach_the_model(monkeypatch, script):
    """A swept bn_before_activation=False used to train True (the loader default)."""
    trial = _Trial(bn_before_activation=False, global_aggr="mean", dense_grid=8, compile_mode="default")
    model_cfg = _trial_config(monkeypatch, script, trial)["model"]
    assert {k: model_cfg[k] for k in trial} == dict(trial)


@pytest.mark.parametrize("script", ["bayes_opt_node", "bayes_opt_graph"])
def test_bucketing_reaches_the_trainer_config(monkeypatch, script):
    """build_trainer reads dataset.bucketing to keep Lightning from wrapping the bucket sampler.

    The value is the one the data module was built with: the loaders already
    exist when a trial starts, so a trial cannot change it.
    """
    built_with = {"bucketing": True, "bucket_grid": 8, "train_lmdb": "unused"}
    config = _trial_config(monkeypatch, script, _Trial(bucketing=False), data_config=built_with)
    assert config["dataset"]["bucketing"] is True and config["dataset"]["bucket_grid"] == 8


def test_node_sweep_forwards_the_vector_head(monkeypatch):
    trial = _Trial(vector_targets=["dipole"], vector_scales=[0.5], vector_loss_weight=2.0, monitor="val_loss")
    model_cfg = _trial_config(monkeypatch, "bayes_opt_node", trial)["model"]
    assert {k: model_cfg[k] for k in trial} == dict(trial)


def test_forward_sweep_options_copies_only_present_keys():
    config = {"model": {}, "optim": {}, "dataset": {}}
    forward_sweep_options({"warmup_epochs": 1, "encoder_fn": "schnet", "other": 3}, config, model_keys=("encoder_fn", "dense_grid"))
    assert config == {"model": {"encoder_fn": "schnet"}, "optim": {"warmup_epochs": 1}, "dataset": {}}


def test_forward_sweep_dataset_options_takes_fixed_values_only():
    dataset = {}
    forward_sweep_dataset_options({"bucketing": {"values": [True]}, "bucket_drop_last": {"value": False},
                                   "lr": {"values": [1e-3, 1e-4]}}, dataset)
    assert dataset == {"bucketing": True, "bucket_drop_last": False}
    # the data module exists before any trial, so these cannot vary between trials
    with pytest.raises(ValueError, match="bucketing"):
        forward_sweep_dataset_options({"bucketing": {"values": [True, False]}}, {})
    with pytest.raises(ValueError, match="bucket_grid"):
        forward_sweep_dataset_options({"bucket_grid": {"values": [8, 16, 32]}}, {})


def test_bucketed_sweep_pads_to_the_models_dense_grid():
    """The sampler stamps its padded shape on each batch; the dense model pads to that."""
    dataset = {}
    forward_sweep_dataset_options({"bucketing": {"values": [True]}, "dense_grid": {"values": [8]}}, dataset)
    assert dataset == {"bucketing": True, "bucket_grid": 8}
    explicit = {}
    forward_sweep_dataset_options(
        {"bucketing": {"values": [True]}, "bucket_grid": {"values": [32]}, "dense_grid": {"values": [8]}}, explicit)
    assert explicit["bucket_grid"] == 32
    with pytest.raises(ValueError, match="dense_grid"):
        forward_sweep_dataset_options({"bucketing": {"values": [True]}, "dense_grid": {"values": [8, 16]}}, {})
    # without bucketing a swept dense_grid is a plain model knob
    unbucketed = {}
    forward_sweep_dataset_options({"dense_grid": {"values": [8, 16]}}, unbucketed)
    assert unbucketed == {}


@pytest.mark.parametrize("path", SWEEP_FILES, ids=[p.name for p in SWEEP_FILES])
def test_local_sweep_files_reach_the_trial_model(monkeypatch, path):
    """Every optional key of a sweep file on this machine reaches the trial model."""
    params = json.loads(path.read_text())
    trial = {k: (v["values"][0] if "values" in v else v["min"]) for k, v in params.items()}
    model_cfg = _trial_config(monkeypatch, "bayes_opt_node", trial)["model"]
    for k in ENCODER_DEFAULTS:
        if k in trial:
            assert model_cfg[k] == trial[k], k
