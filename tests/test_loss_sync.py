"""The epoch loss the monitors read, and the checkpoint the test stage scores.

`{mode}_loss` is logged twice: rank-local per step (so the progress bar never
sits on a collective) and again from the epoch-end hook, all-reduced, which
overrides it. These tests pin the override and the weighting, since a silent
regression there puts EarlyStopping and every sweep objective back on rank 0's
shard of the validation set.
"""

import argparse
import importlib
from copy import deepcopy

import pytest
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint

from qtaim_embed.core.datamodule import QTAIMNodeTaskDataModule
from qtaim_embed.models.metrics import EpochLoss
from qtaim_embed.models.utils import load_node_level_model_from_config
from qtaim_embed.utils.training import best_ckpt_path, sync_layer_order_with_checkpoint

MODES = ("m_train", "m_val", "m_test")


def _node_model_and_dm(batch_size=4):
    # imported here, not at module scope: a top-level import makes pytest
    # collect TestNodePred's own (slow) tests a second time
    from test_node_models import TestNodePred

    cfg = deepcopy(TestNodePred.config_base)
    cfg["dataset"]["num_workers"] = 0
    # small batches so the validation split spans several of them: with one
    # batch the epoch mean and the last batch are indistinguishable
    cfg["dataset"]["train_batch_size"] = batch_size
    dm = QTAIMNodeTaskDataModule(config=cfg)
    dm.setup(stage="fit")
    fs = dm.train_dataset.feature_size
    cfg["model"]["atom_feature_size"] = fs["atom"]
    cfg["model"]["bond_feature_size"] = fs["bond"]
    cfg["model"]["global_feature_size"] = fs["global"]
    pl.seed_everything(7, workers=True)
    return load_node_level_model_from_config(cfg["model"]), dm


class TestLossMetricWiring:
    def test_keys_are_prefixed(self):
        """nn.ModuleDict rejects the key "train": it shadows Module.train()."""
        model, _ = _node_model_and_dm()
        assert set(model.loss_metrics.keys()) == set(MODES)

    def test_metric_state_stays_out_of_state_dict(self):
        """Old checkpoints must still load: torchmetrics states are not persistent."""
        model, _ = _node_model_and_dm()
        assert not [k for k in model.state_dict() if "loss_metrics" in k]

    def test_epoch_loss_is_the_batch_weighted_mean(self):
        """The logged val_loss must be the whole-set mean, not the last batch."""
        model, dm = _node_model_and_dm()
        seen = []
        original = model.validation_step

        def spy(batch, batch_idx):
            out = original(batch, batch_idx)
            # shared_step pads every target type up to max_nodes before
            # concatenating, so the weight it logs is that padded row count
            n = max(
                batch[1][t].shape[0]
                for t, names in model.hparams.target_dict.items()
                if names != [None] and len(names) > 0
            )
            seen.append((float(out), n))
            return out

        model.validation_step = spy
        trainer = pl.Trainer(
            accelerator="cpu", logger=False, enable_checkpointing=False,
            enable_progress_bar=False, max_epochs=1,
        )
        trainer.validate(model, dm, verbose=False)
        logged = float(trainer.callback_metrics["val_loss"])

        assert len(seen) > 1, "need several batches for the mean to be meaningful"
        expected = sum(l * n for l, n in seen) / sum(n for _, n in seen)
        assert logged == pytest.approx(expected, rel=1e-4)
        # the bug this replaces: the bare key held only the final batch
        if len(set(l for l, _ in seen)) > 1:
            assert logged != pytest.approx(seen[-1][0], rel=1e-6)


    def test_a_nan_batch_reaches_the_epoch_loss(self):
        """One diverged batch must not be averaged away: monitors would see a finite val_loss."""
        model, dm = _node_model_and_dm()
        calls = []
        original = model.compute_loss

        def sometimes_nan(logits, labels):
            calls.append(1)
            out = original(logits, labels)
            return out * float("nan") if len(calls) == 2 else out

        model.compute_loss = sometimes_nan
        trainer = pl.Trainer(
            accelerator="cpu", logger=False, enable_checkpointing=False,
            enable_progress_bar=False, max_epochs=1,
        )
        trainer.validate(model, dm, verbose=False)
        assert len(calls) > 2, "need finite batches around the NaN one"
        assert torch.isnan(trainer.callback_metrics["val_loss"])


class TestEpochLoss:
    def test_weighted_mean(self):
        m = EpochLoss()
        m.update(torch.tensor(1.0), weight=3)
        m.update(torch.tensor(5.0), weight=1)
        mean, weight = m.compute()
        assert float(mean) == pytest.approx(2.0) and float(weight) == 4.0

    def test_nan_and_inf_propagate(self):
        for bad in (float("nan"), float("inf")):
            m = EpochLoss()
            m.update(torch.tensor(0.12), weight=64)
            m.update(torch.tensor(bad), weight=64)
            mean, weight = m.compute()
            assert not torch.isfinite(mean) and float(weight) == 128.0

    def test_empty_epoch_has_zero_weight(self):
        with pytest.warns(UserWarning):
            mean, weight = EpochLoss().compute()
        assert float(weight) == 0.0

    def test_unweighted_updates_and_reset(self):
        m = EpochLoss()
        m.update(torch.tensor(2.0))
        m.update(torch.tensor(4.0))
        assert float(m.compute()[0]) == pytest.approx(3.0)
        m.reset()
        m.update(torch.tensor(7.0))
        assert float(m.compute()[0]) == pytest.approx(7.0)


class TestLayerOrderFollowsCheckpoint:
    """--test_only / --resume load only the state dict onto a model built from the config."""

    @staticmethod
    def _ckpt(tmp_path, hparams):
        path = tmp_path / "m.ckpt"
        torch.save({"hyper_parameters": hparams, "state_dict": {}}, path)
        return str(path)

    def test_checkpoint_without_the_key_was_trained_activation_first(self, tmp_path):
        cfg = {}
        sync_layer_order_with_checkpoint(cfg, self._ckpt(tmp_path, {"conv_fn": "ResidualBlock"}))
        assert cfg["bn_before_activation"] is False

    def test_checkpoint_value_wins_over_the_config(self, tmp_path, caplog):
        cfg = {"bn_before_activation": True}
        with caplog.at_level("WARNING"):
            sync_layer_order_with_checkpoint(cfg, self._ckpt(tmp_path, {"bn_before_activation": False}))
        assert cfg["bn_before_activation"] is False
        assert "bn_before_activation" in caplog.text
        cfg = {}
        sync_layer_order_with_checkpoint(cfg, self._ckpt(tmp_path, {"bn_before_activation": True}))
        assert cfg["bn_before_activation"] is True

    def test_no_checkpoint_leaves_the_config_alone(self):
        cfg = {}
        sync_layer_order_with_checkpoint(cfg, None)
        assert cfg == {}

    @pytest.mark.parametrize("keyword", ["last", "best", "hpc"])
    def test_trainer_keywords_are_left_to_the_trainer(self, keyword, caplog):
        """--resume last is resolved by Lightning after the model is built; it must not crash here."""
        cfg = {"bn_before_activation": True}
        with caplog.at_level("WARNING"):
            sync_layer_order_with_checkpoint(cfg, keyword)
        assert cfg == {"bn_before_activation": True}
        assert keyword in caplog.text

    @pytest.mark.parametrize("script", ["train_qtaim_node", "train_qtaim_graph", "train_qtaim_graph_classifier"])
    def test_scripts_sync_before_building_the_model(self, script):
        src = importlib.import_module(f"qtaim_embed.scripts.train.{script}")
        text = open(src.__file__).read()
        sync = text.index('sync_layer_order_with_checkpoint(config["model"]')
        assert sync < text.index("_model_from_config(config")


def test_pickle_datamodule_defaults_num_workers():
    """Configs that relied on the old --num_workers CLI default carry no dataset.num_workers."""
    from test_node_models import TestNodePred

    cfg = deepcopy(TestNodePred.config_base)
    cfg["dataset"].pop("num_workers", None)
    dm = QTAIMNodeTaskDataModule(config=cfg)
    dm.setup(stage="fit")
    assert dm.train_dataloader().num_workers == 1
    assert dm.val_dataloader().num_workers == 1


class TestBestCkptPath:
    def test_returns_the_saved_path(self, tmp_path):
        cb = ModelCheckpoint(dirpath=str(tmp_path))
        cb.best_model_path = str(tmp_path / "best.ckpt")
        trainer = pl.Trainer(callbacks=[cb], logger=False)
        assert best_ckpt_path(trainer) == str(tmp_path / "best.ckpt")

    def test_none_when_nothing_saved(self, tmp_path):
        """Falls back to current weights rather than raising, unlike ckpt_path="best"."""
        cb = ModelCheckpoint(dirpath=str(tmp_path))
        cb.best_model_path = ""
        trainer = pl.Trainer(callbacks=[cb], logger=False)
        assert best_ckpt_path(trainer) is None

    def test_none_without_a_checkpoint_callback(self):
        trainer = pl.Trainer(logger=False, enable_checkpointing=False)
        assert best_ckpt_path(trainer) is None


@pytest.mark.parametrize(
    "module",
    [
        "qtaim_embed.scripts.train.train_qtaim_node",
        "qtaim_embed.scripts.train.train_qtaim_graph",
        "qtaim_embed.scripts.train.train_qtaim_graph_classifier",
        "qtaim_embed.scripts.train.train_qtaim_link",
    ],
)
def test_test_only_flag_and_best_ckpt_are_wired(module):
    """Every entry point takes --test_only and scores the selected checkpoint."""
    src = importlib.import_module(module)
    path = src.__file__
    text = open(path).read()
    assert '"--test_only"' in text
    assert "ckpt_path=args.test_only" in text
    assert "trainer.test(model, dm)" not in text  # must pass a ckpt_path
    assert "best_ckpt_path(trainer)" in text
    # torch >= 2.6 refuses these checkpoints under weights_only=True
    assert text.count("weights_only=False") >= 2
    # SLURM rejects devices=N against a mismatched --ntasks-per-node, so the
    # config value has to be overridable from the command line
    assert '"--num_devices"' in text
    assert 'config["optim"]["num_devices"] = args.num_devices' in text


def test_node_train_seed_is_wired():
    """--seed / optim.train_seed seeds the run before data and model are built."""
    src = importlib.import_module("qtaim_embed.scripts.train.train_qtaim_node")
    text = open(src.__file__).read()
    assert '"--seed"' in text
    assert 'config["optim"]["train_seed"] = args.seed' in text
    seeded = text.index("seed_everything(int(train_seed), workers=True)")
    assert seeded < text.index("LMDBDataModule(config=config)")
    assert seeded < text.index("load_node_level_model_from_config(config")
    # unset must stay unseeded: the call is guarded
    assert "if train_seed is not None:" in text


class TestCheckpointLoading:
    """torch >= 2.6 defaults torch.load to weights_only=True.

    Every checkpoint this repo writes holds an instantiated nn.ReLU in
    hyper_parameters["activation"], which that mode refuses, so each load site
    passes weights_only=False (these are checkpoints the pipeline itself
    wrote). Without it, passing any ckpt_path to trainer.test raises
    UnpicklingError, which broke --test_only and every post-fit test stage.
    """

    @staticmethod
    def _one_epoch_checkpoint(tmp_path):
        model, dm = _node_model_and_dm()
        cb = ModelCheckpoint(dirpath=str(tmp_path), save_last=True)
        trainer = pl.Trainer(
            max_epochs=1, accelerator="cpu", logger=False, callbacks=[cb],
            enable_progress_bar=False, limit_train_batches=2, limit_val_batches=2,
            num_sanity_val_steps=0,
        )
        trainer.fit(model, dm)
        path = cb.last_model_path or cb.best_model_path
        assert path, "no checkpoint written"
        return model, dm, path

    def test_hparams_hold_a_module_so_weights_only_true_fails(self, tmp_path):
        """If this ever passes, hparams became primitives and the kwargs can go."""
        _, _, path = self._one_epoch_checkpoint(tmp_path)
        with pytest.raises(Exception):
            torch.load(path, map_location="cpu", weights_only=True)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        assert isinstance(payload["hyper_parameters"]["activation"], torch.nn.Module)

    def test_test_stage_accepts_a_ckpt_path(self, tmp_path):
        """The regression: ckpt_path + the torch 2.6 default raised UnpicklingError."""
        model, dm, path = self._one_epoch_checkpoint(tmp_path)
        trainer = pl.Trainer(
            accelerator="cpu", logger=False, enable_checkpointing=False,
            enable_progress_bar=False, limit_test_batches=2,
        )
        trainer.test(model, dm, ckpt_path=path, weights_only=False, verbose=False)
        assert "test_loss" in trainer.callback_metrics
