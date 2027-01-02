"""GCNBondPred: metrics, forward per encoder, training against the distance rule."""

from functools import partial
from pathlib import Path

import pytest
import pytorch_lightning as pl
import torch
from torch_geometric.data import Batch

from qtaim_embed.core.datamodule import LMDBBondDataModule, LMDBLinkDataModule
from qtaim_embed.core.dataset import LMDBMoleculeDataset
from qtaim_embed.data.bonds import bond_pairs_from_heterograph, candidate_labels
from qtaim_embed.data.lmdb import TransformMol
from qtaim_embed.models.encoders import ENCODER_FNS
from qtaim_embed.models.encoders.neighbors import RCOV, candidate_pairs
from qtaim_embed.models.link_pred.baselines import binary_scores, fit_distance_rule
from qtaim_embed.models.link_pred.bond_model import BinnedBinaryStats, GCNBondPred
from qtaim_embed.models.utils import load_bond_model_from_config
from qtaim_embed.utils.data import get_default_bond_level_config

DATA_DIR = Path(__file__).parent / "data" / "lmdb_link"


def _dataset(split):
    return LMDBMoleculeDataset(
        {"src": str(DATA_DIR / split / "molecule.lmdb")},
        transform=partial(TransformMol, dtype="float32"),
    )


def _batch(split="train", n=6):
    ds = _dataset(split)
    return Batch.from_data_list([ds[i] for i in range(min(n, len(ds)))])


def _small_config(encoder_fn="none"):
    cfg = get_default_bond_level_config()
    cfg["dataset"]["train_lmdb"] = str(DATA_DIR / "train" / "molecule.lmdb")
    cfg["dataset"]["val_lmdb"] = str(DATA_DIR / "val" / "molecule.lmdb")
    cfg["dataset"]["test_lmdb"] = str(DATA_DIR / "test" / "molecule.lmdb")
    cfg["model"].update(
        encoder_fn=encoder_fn, encoder_hidden=16, encoder_n_interactions=1,
        encoder_num_gaussians=10, encoder_num_radial=4, embedding_size=16,
        pair_hidden=[32], pair_rbf_n=16, pair_dropout=0.0, lr=5e-3,
    )
    cfg["optim"].update(train_batch_size=16, num_workers=0, pin_memory=False, precision=32)
    return cfg


def test_binned_stats_matches_exact_counts_and_picks_best_threshold():
    torch.manual_seed(0)
    y = (torch.rand(500) > 0.5)
    probs = torch.where(y, torch.rand(500) * 0.5 + 0.5, torch.rand(500) * 0.5)
    probs[:50] = 1 - probs[:50]  # inject noise
    m = BinnedBinaryStats(n_bins=101)
    m.update(probs[:250], y[:250])
    m.update(probs[250:], y[250:])
    at = m.at(0.5)
    exact = binary_scores(probs >= 0.5, y)
    assert at["precision"] == pytest.approx(exact.precision, abs=1e-6)
    assert at["recall"] == pytest.approx(exact.recall, abs=1e-6)
    assert at["macro_f1"] == pytest.approx(exact.macro_f1, abs=1e-6)
    best = m.best_threshold()
    assert 0.0 <= best <= 1.0
    assert m.at(best)["macro_f1"] >= at["macro_f1"] - 1e-9


@pytest.mark.parametrize("encoder_fn", ENCODER_FNS)
def test_forward_and_step_each_encoder(encoder_fn):
    torch.manual_seed(0)
    model = GCNBondPred(
        encoder_fn=encoder_fn, encoder_hidden=16, encoder_n_interactions=1,
        encoder_num_gaussians=10, encoder_num_radial=4, embedding_size=16,
        pair_hidden=[32], pair_rbf_n=16,
    )
    batch = _batch("train", 4)
    logits, i, j, d, r_ref = model(batch)
    assert logits.shape == i.shape == j.shape == d.shape == r_ref.shape
    assert i.numel() > 0
    assert bool((i < j).all())
    loss = model.shared_step(batch, "train")
    assert torch.isfinite(loss)
    loss.backward()
    out = model.predict_bonds(batch)
    assert out["prob"].shape == i.shape and out["pred"].dtype == torch.bool
    assert 0.0 <= out["threshold"] <= 1.0


def test_default_rbf_cutoff_covers_heaviest_candidate():
    model = GCNBondPred(encoder_fn="none", embedding_size=8, pair_hidden=[8], pair_rbf_n=8, pool_multiplier=2.0)
    assert model.hparams.pair_rbf_cutoff == pytest.approx(float(2.0 * 2.0 * RCOV.max()))
    d_max = torch.tensor([float(2.0 * 2.0 * RCOV.max()) * 0.99])
    assert model.pair_head.expand_distance(d_max).abs().sum() > 0
    fixed = GCNBondPred(encoder_fn="none", embedding_size=8, pair_hidden=[8], pair_rbf_n=8, pair_rbf_cutoff=6.0)
    assert fixed.hparams.pair_rbf_cutoff == 6.0


def test_use_atom_feat_requires_size():
    with pytest.raises(AssertionError):
        GCNBondPred(encoder_fn="none", use_atom_feat=True, atom_input_size=0)
    batch = _batch("train", 2)
    model = GCNBondPred(encoder_fn="none", use_atom_feat=True, atom_input_size=int(batch["atom"].feat.shape[1]), embedding_size=8, pair_hidden=[8], pair_rbf_n=4)
    logits, i, *_ = model(batch)
    assert logits.shape == i.shape


def test_training_matches_or_beats_distance_rule_on_fixture(tmp_path):
    pl.seed_everything(0)
    cfg = _small_config("none")
    cfg["model"]["max_epochs"] = 40
    cfg["dataset"]["log_save_dir"] = str(tmp_path)
    dm = LMDBBondDataModule(cfg)
    dm.setup("fit")
    model = load_bond_model_from_config(cfg["model"])
    trainer = pl.Trainer(
        max_epochs=cfg["model"]["max_epochs"], accelerator="cpu", devices=1,
        logger=False, enable_checkpointing=False, enable_progress_bar=False,
        num_sanity_val_steps=0, default_root_dir=str(tmp_path),
    )
    trainer.fit(model, dm)
    val_f1 = float(trainer.callback_metrics["val_macro_f1"])
    assert 0.0 < float(model.threshold) < 1.0

    # distance rule fitted on the same validation pairs
    vb = Batch.from_data_list([g for g in dm.val_dataset])
    atom = vb["atom"]
    i, j, d = candidate_pairs(atom.pos, atom.z, atom.batch, RCOV, pool_multiplier=cfg["model"]["pool_multiplier"])
    y = candidate_labels(i, j, bond_pairs_from_heterograph(vb), int(atom.num_nodes))
    r_ref = RCOV[atom.z[i]] + RCOV[atom.z[j]]
    best_k, table = fit_distance_rule(d, r_ref, y)
    rule_f1 = table[best_k].macro_f1
    print(f"val macro-F1 model={val_f1:.4f} rule(k={best_k})={rule_f1:.4f}")
    assert val_f1 > 0.9
    assert val_f1 >= rule_f1 - 0.02

    # checkpoint round trip keeps the calibrated threshold and predictions
    ckpt = tmp_path / "bond.ckpt"
    trainer.save_checkpoint(str(ckpt))
    loaded = GCNBondPred.load_from_checkpoint(str(ckpt))
    assert float(loaded.threshold) == pytest.approx(float(model.threshold))
    a = model.predict_bonds(vb)
    b = loaded.predict_bonds(vb)
    assert torch.allclose(a["prob"], b["prob"], atol=1e-6)
    assert bool((a["pred"] == b["pred"]).all())


def test_datamodule_batches_and_eval_script(tmp_path):
    cfg = _small_config("none")
    dm = LMDBBondDataModule(cfg)
    dm.setup("fit")
    batch = next(iter(dm.train_dataloader()))
    # DataLoaderLMDB(with_labels=False): the batched HeteroData alone, direct collate
    assert not isinstance(batch, tuple)
    assert "pos" in batch["atom"] and "z" in batch["atom"]
    assert int(batch.num_graphs) == cfg["optim"]["train_batch_size"]
    assert batch["atom"].batch.max().item() == batch.num_graphs - 1
    from qtaim_embed.scripts.eval.eval_bond_baselines import main as eval_main

    eval_main(["--lmdb", str(DATA_DIR / "train"), "--out_dir", str(tmp_path / "bl"), "--pool_multipliers", "2.0", "3.0", "--k_step", "0.05"])
    assert (tmp_path / "bl" / "README.md").exists()
    assert (tmp_path / "bl" / "pool_summary.csv").exists()


def test_candidate_recall_counts_bond_paths_outside_every_pool():
    """Recall over the positives inside the largest pool is 1 by construction."""
    from qtaim_embed.scripts.eval.eval_bond_baselines import summarize

    # graph 0: 3 bond paths, 2 of them candidates; graph 1: 1 bond path, a candidate
    pool = {
        "d": torch.tensor([1.0, 1.1, 2.5, 1.0, 2.6]),
        "r_ref": torch.ones(5),
        "z_i": torch.full((5,), 6), "z_j": torch.full((5,), 1),
        "y": torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0]),
        "gid": torch.tensor([0, 0, 0, 1, 1]),
        "bonds_per_graph": torch.tensor([3, 1]),
        "n_bonds": 4, "n_atoms": 6, "n_graphs": 2, "names": ["a", "b"],
    }
    k_grid = torch.arange(0.8, 2.0, 0.1)
    rows, _ = summarize(pool, [2.0, 3.0], k_grid)
    assert [r["candidate_recall"] for r in rows] == pytest.approx([0.75, 0.75])
    only_first, _ = summarize(pool, [3.0], k_grid, torch.tensor([True, False]))
    assert only_first[0]["candidate_recall"] == pytest.approx(2 / 3)
    assert only_first[0]["candidates"] == 3


def test_binned_total_reads_the_all_reduced_counts():
    """The epoch-end early return must be the same on every rank, so it reads compute()."""
    m = BinnedBinaryStats(n_bins=11)
    m.update(torch.tensor([0.9, 0.2, 0.7]), torch.tensor([1.0, 0.0, 0.0]))
    calls = []
    original = m.compute
    m.compute = lambda: (calls.append(1), original())[1]
    assert m.total() == 3 and calls
    assert "n" not in m.at(0.5)


def test_edge_dropout_is_train_only_for_links_and_rejected_for_bonds():
    """Dropped bond nodes are the bond classifier's labels; val/test score the stored graphs."""
    cfg = _small_config()
    cfg["dataset"]["edge_dropout"] = 0.2
    with pytest.raises(ValueError, match="edge_dropout"):
        LMDBBondDataModule(cfg)
    link = LMDBLinkDataModule(cfg)
    link.setup("fit")
    assert link.train_dataloader().transforms is not None
    assert link.val_dataloader().transforms is None
    link.setup("test")
    assert link.test_dataloader().transforms is None


def test_train_script_leaves_the_wandb_run_to_the_logger():
    """A bare wandb.init in main() starts one run per DDP rank; WandbLogger is rank-0 only."""
    import qtaim_embed.scripts.train.train_qtaim_bond as script

    text = open(script.__file__).read()
    assert "wandb.init(" not in text
    assert "WandbLogger(" in text and "log_hyperparams(" in text


def test_pair_use_ratio_toggles_the_d_over_rcov_input():
    """T3-b ablation arm: the plan requires runs with and without d/rcov.

    The scalar the distance-rule baseline is built on; removing it isolates
    what the encoder contributes. It was hardcoded on until 2026-10-13.
    """
    cfg = get_default_bond_level_config()["model"]
    built = {}
    for flag in (True, False):
        c = dict(cfg)
        c["pair_use_ratio"] = flag
        model = load_bond_model_from_config(c)
        assert model.hparams.pair_use_ratio is flag
        assert model.pair_head.use_ratio is flag
        built[flag] = sum(p.numel() for p in model.parameters())
    # the ratio feeds one extra input column into the pair head
    assert built[True] > built[False]
