"""Per-atom vector head on GCNNodePred (atomic dipoles next to the charge heads)."""

import math

import pytest
import torch
import e3nn.o3 as o3
import pytorch_lightning as pl
from torch.utils.data import DataLoader

from qtaim_embed.data.dataloader import collate_hetero_direct
from qtaim_embed.data.grapher import build_hetero_graph_skeleton
from qtaim_embed.models.encoders.equivariant_encoder import EquivariantEncoder
from qtaim_embed.models.node_level.base_gcn import GCNNodePred
from qtaim_embed.models.node_level.vector_head import AtomVectorHead

VEC = ["atomic_dipole_hirshfeld", "atomic_dipole_becke"]
SCALES = [0.2, 0.5]


def _graph(n_atoms, seed, dtype=torch.float64):
    g_rng = torch.Generator().manual_seed(seed)
    edges = [(i, i + 1) for i in range(n_atoms - 1)]
    g = build_hetero_graph_skeleton(n_atoms, edges)
    g["atom"].feat = torch.randn(n_atoms, 5, generator=g_rng, dtype=dtype)
    g["bond"].feat = torch.randn(len(edges), 4, generator=g_rng, dtype=dtype)
    g["global"].feat = torch.randn(1, 3, generator=g_rng, dtype=dtype)
    g["atom"].labels = torch.randn(n_atoms, 2, generator=g_rng, dtype=dtype)
    g["atom"].pos = (torch.rand(n_atoms, 3, generator=g_rng, dtype=dtype) * 3.0).float()
    g["atom"].z = torch.randint(1, 20, (n_atoms,), generator=g_rng)
    g["atom"].vec_labels = torch.randn(n_atoms, 2, 3, generator=g_rng) * 0.3
    return g


def _model(vectors=True, seed=0, **kw):
    torch.manual_seed(seed)
    args = dict(
        atom_input_size=5, bond_input_size=4, global_input_size=3, n_conv_layers=3,
        target_dict={"atom": ["charge_a", "charge_b"]}, conv_fn="GraphConvDropoutBatch",
        dropout=0.0, batch_norm=False, activation="ReLU", embedding_size=8, hidden_size=16,
        encoder_fn="equivariant", encoder_hidden=8, encoder_n_interactions=2,
        encoder_num_radial=6, encoder_lmax=2, encoder_cutoff=4.0,
    )
    if vectors:
        args.update(vector_targets=list(VEC), vector_scales=list(SCALES))
    args.update(kw)
    return GCNNodePred(**args)


def _batch(sizes=(7, 5), seed=0):
    return collate_hetero_direct([_graph(n, seed + i) for i, n in enumerate(sizes)])


def _run(model, batch, pos=None):
    if pos is not None:
        batch = batch.clone()
        batch["atom"].pos = pos
    feats = {nt: batch[nt].feat for nt in batch.node_types}
    with torch.no_grad():
        out, vec = model.forward_with_vectors(batch, feats)
    return out["atom"], vec


def _scalar_loss(model, mode, loss, rows):
    """What shared_step records for one batch: its scalar loss and its label rows."""
    model.vec_metrics[f"charge_sum_{mode}"].update(torch.tensor(loss * rows))
    model.vec_metrics[f"charge_cnt_{mode}"].update(rows)


def test_encoder_scalars_and_vectors_are_the_feature_blocks():
    torch.manual_seed(0)
    enc = EquivariantEncoder(hidden_channels=8, num_interactions=2, lmax=2).eval()
    pos, z = torch.rand(9, 3) * 3.0, torch.randint(1, 20, (9,))
    with torch.no_grad():
        h = enc.forward_features(pos, z)
        s, v = enc.forward_scalars_vectors(pos, z)
    assert torch.equal(s, h[:, :8]) and torch.equal(s, enc(pos, z))
    assert v.shape == (9, 8, 3) and torch.equal(v.reshape(9, 24), h[:, 8:32])
    assert v.abs().max() > 1e-3
    with pytest.raises(ValueError):
        EquivariantEncoder(hidden_channels=8, lmax=0).forward_scalars_vectors(pos, z)


def test_vectors_rotate_and_flip_and_charges_do_not():
    model = _model().double().eval()
    batch = _batch()
    pos = batch["atom"].pos.double()
    q, vec = _run(model, batch, pos)
    assert vec.shape == (12, 2, 3) and vec.abs().max() > 1e-4

    R = o3.rand_matrix().double()
    q_rot, vec_rot = _run(model, batch, pos @ R.T)
    assert torch.allclose(q_rot, q, atol=1e-9)
    assert torch.allclose(vec_rot, vec @ R.T, atol=1e-9)
    # not vacuous: a rotated vector differs from the unrotated one
    assert not torch.allclose(vec_rot, vec, atol=1e-6)

    q_inv, vec_inv = _run(model, batch, -pos)
    assert torch.allclose(q_inv, q, atol=1e-9)
    assert torch.allclose(vec_inv, -vec, atol=1e-9)

    q_shift, vec_shift = _run(model, batch, pos + torch.tensor([3.0, -2.0, 5.0], dtype=torch.float64))
    assert torch.allclose(q_shift, q, atol=1e-9) and torch.allclose(vec_shift, vec, atol=1e-9)


def test_batched_equals_single_and_unscale():
    model = _model().double().eval()
    g_a, g_b = _graph(7, 0), _graph(5, 1)
    _, joint = _run(model, collate_hetero_direct([g_a, g_b]))
    _, solo_a = _run(model, collate_hetero_direct([g_a]))
    _, solo_b = _run(model, collate_hetero_direct([g_b]))
    assert torch.allclose(joint[:7], solo_a, atol=1e-9) and torch.allclose(joint[7:], solo_b, atol=1e-9)

    batch = collate_hetero_direct([g_a, g_b])
    feats = {nt: batch[nt].feat for nt in batch.node_types}
    with torch.no_grad():
        _, raw = model.forward_with_vectors(batch, feats, unscale=True)
    scale = torch.tensor(SCALES, dtype=torch.float64)[None, :, None]
    assert torch.allclose(raw, joint * scale, atol=1e-12)


def test_head_off_by_default_and_scalar_outputs_unchanged():
    plain = _model(vectors=False).double().eval()
    with_head = _model(vectors=True).double().eval()
    assert plain.vector_head is None
    assert not any("vector" in k or "vec_" in k for k in plain.state_dict())
    assert plain.hparams.vector_targets == [] and plain.hparams.vector_scales == []
    batch = _batch()
    feats = {nt: batch[nt].feat for nt in batch.node_types}
    with torch.no_grad():
        q_plain = plain(batch, feats)["atom"]
        q_head = with_head(batch, feats)["atom"]
        q_head_vec, _ = with_head.forward_with_vectors(batch, feats)
    # the head is built after the trunk, so the same seed gives the same trunk weights
    assert torch.equal(q_plain, q_head) and torch.equal(q_head, q_head_vec["atom"])
    assert set(with_head(batch, feats)) == {"atom"}
    with pytest.raises(AssertionError):
        plain.forward_with_vectors(batch, feats)


def test_constructor_guards():
    with pytest.raises(AssertionError, match="equivariant"):
        _model(encoder_fn="schnet")
    with pytest.raises(AssertionError, match="equivariant"):
        _model(encoder_lmax=0)
    with pytest.raises(AssertionError, match="GraphConvDropoutBatch"):
        _model(conv_fn="ResidualBlock", resid_n_graph_convs=1)
    with pytest.raises(AssertionError, match="vector_scales"):
        _model(vector_scales=[0.2])
    with pytest.raises(AssertionError, match="vector_scales"):
        _model(vector_scales=[0.2, 0.0])
    with pytest.raises(AssertionError, match="vector_columns"):
        _model(vector_columns=[0])


def test_vector_loss_masks_missing_labels():
    model = _model().double()
    pred = torch.randn(6, 2, 3, dtype=torch.float64)
    target = torch.randn(6, 2, 3, dtype=torch.float64)
    target[0, 0] = float("nan")
    target[3, 0, 1] = float("inf")
    target[:, 1] = float("nan")
    loss = model._vector_loss(pred, target, "train")
    keep = [1, 2, 4, 5]
    want = ((pred[keep, 0] - target[keep, 0] / SCALES[0]) ** 2).mean()
    assert torch.isfinite(loss) and torch.allclose(loss, want, atol=1e-12)
    # labelled-atom counts: 4 for the first target, none for the all-missing one
    assert float(model.vec_metrics["cnt0_train"].compute()) == 4.0
    assert float(model.vec_metrics["cnt1_train"].compute()) == 0.0
    _scalar_loss(model, "train", 0.7, 6)
    total = model._epoch_vector_loss("train")
    assert torch.allclose(total, 0.7 + want.float(), atol=1e-6)

    weighted = _model(vector_loss_weight=2.5).double()
    assert torch.allclose(weighted._vector_loss(pred, target, "val"), 2.5 * want, atol=1e-12)
    _scalar_loss(weighted, "val", 0.7, 6)
    assert torch.allclose(weighted._epoch_vector_loss("val"), 0.7 + 2.5 * want.float(), atol=1e-6)


def test_epoch_vector_loss_is_a_mean_over_labelled_atoms():
    model = _model(vector_targets=[VEC[0]], vector_scales=[1.0]).double()
    # batch A: 10 labelled atoms with error 1 per component; batch B: 1 labelled atom
    # (error 3 per component) among 10. Per-batch means would average 1 and 9.
    pred_a, tgt_a = torch.ones(10, 1, 3, dtype=torch.float64), torch.zeros(10, 1, 3, dtype=torch.float64)
    pred_b = torch.full((10, 1, 3), 3.0, dtype=torch.float64)
    tgt_b = torch.full((10, 1, 3), float("nan"), dtype=torch.float64)
    tgt_b[0] = 0.0
    model._vector_loss(pred_a, tgt_a, "val")
    model._vector_loss(pred_b, tgt_b, "val")
    _scalar_loss(model, "val", 0.0, 20)
    want = (10 * 3 * 1.0 + 1 * 3 * 9.0) / (3 * 11)
    assert torch.allclose(model._epoch_vector_loss("val"), torch.tensor(want), atol=1e-6)
    # reset by the epoch end: an epoch without any vector label reports the scalar loss alone
    _scalar_loss(model, "val", 0.4, 5)
    assert torch.allclose(model._epoch_vector_loss("val"), torch.tensor(0.4), atol=1e-6)


def test_epoch_scalar_loss_is_a_mean_over_label_rows():
    # two validation batches of 33 and 3 atoms: the epoch value weights each batch by its
    # label rows, as the loss of a model without a vector head does, not one vote per batch
    model = _model().eval()
    losses, rows = [], []
    for sizes, seed in (((12, 11, 10), 40), ((3,), 50)):
        graphs = [_graph(n, seed + i, dtype=torch.float32) for i, n in enumerate(sizes)]
        for g in graphs:
            del g["atom"].vec_labels  # no vector labels: the step loss is the scalar loss
        with torch.no_grad():
            losses.append(model.shared_step(_collate(graphs), "val"))
        rows.append(sum(sizes))
    want = (losses[0] * rows[0] + losses[1] * rows[1]) / sum(rows)
    assert not torch.isclose(want, (losses[0] + losses[1]) / 2, rtol=1e-2)
    assert torch.allclose(model._epoch_vector_loss("val"), want, rtol=1e-5)


def test_nan_vector_error_reaches_the_epoch_loss():
    model = _model(vector_targets=[VEC[0]], vector_scales=[1.0]).double()
    good, target = torch.ones(4, 1, 3, dtype=torch.float64), torch.zeros(4, 1, 3, dtype=torch.float64)
    bad = torch.full((4, 1, 3), float("nan"), dtype=torch.float64)
    model._vector_loss(good, target, "val")
    assert not torch.isfinite(model._vector_loss(bad, target, "val"))
    _scalar_loss(model, "val", 0.3, 8)
    # a diverged batch must not be averaged away as zero error over its atoms
    assert torch.isnan(model._epoch_vector_loss("val"))
    # the same for a NaN scalar loss
    model._vector_loss(good, target, "val")
    _scalar_loss(model, "val", float("nan"), 4)
    _scalar_loss(model, "val", 0.3, 4)
    assert torch.isnan(model._epoch_vector_loss("val"))


def test_monitor_defaults_and_override():
    assert _model().hparams.monitor == "val_loss"
    assert _model(vectors=False).hparams.monitor == "val_mae"
    assert _model(vectors=False, monitor="val_loss").hparams.monitor == "val_loss"
    assert _model(monitor="val_mae").hparams.monitor == "val_mae"
    for model, want in ((_model(), "val_loss"), (_model(vectors=False), "val_mae")):
        _, schedulers = model.configure_optimizers()
        assert schedulers[0]["monitor"] == want


def test_subset_of_stored_targets_needs_and_uses_vector_columns():
    pred = torch.randn(6, 1, 3, dtype=torch.float64)
    target = torch.randn(6, 2, 3, dtype=torch.float64)
    # one target against two stored columns must not broadcast silently
    one = _model(vector_targets=[VEC[1]], vector_scales=[SCALES[1]]).double()
    with pytest.raises(ValueError, match="vector_columns"):
        one._vector_loss(pred, target, "train")
    picked = _model(vector_targets=[VEC[1]], vector_scales=[SCALES[1]], vector_columns=[1]).double()
    loss = picked._vector_loss(pred, target, "train")
    want = ((pred[:, 0] - target[:, 1] / SCALES[1]) ** 2).mean()
    assert torch.allclose(loss, want, atol=1e-12)
    assert picked.hparams.vector_columns == [1]


def test_gradients_reach_head_and_encoder_vector_channels():
    model = _model().double().train()
    batch = _batch()
    feats = {nt: batch[nt].feat for nt in batch.node_types}
    _, vec = model.forward_with_vectors(batch, feats)
    vec.pow(2).sum().backward()
    assert model.vector_head.gate[0].weight.grad.abs().sum() > 0
    assert model.encoder.linears[-1].weight.grad.abs().sum() > 0
    # the gate reads the conv-stack atom state, so the trunk trains through the vectors too
    assert model.embedding.linears[0].weight.grad.abs().sum() > 0


def test_head_runs_in_full_precision_under_autocast():
    head = AtomVectorHead(state_size=6, n_channels=4, n_targets=2, hidden=8)
    state, vectors = torch.randn(5, 6), torch.randn(5, 4, 3)
    ref = head(state, vectors)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = head(state.to(torch.bfloat16), vectors)
    assert out.dtype == torch.float32 and out.shape == (5, 2, 3)
    assert torch.allclose(out, ref, atol=5e-2)
    g = head.gate(state).view(5, 2, 4)
    assert torch.allclose(ref, torch.einsum("ntc,ncx->ntx", g, vectors) / math.sqrt(4), atol=1e-6)


def _collate(samples):
    batch = collate_hetero_direct(samples)
    return batch, {"atom": batch["atom"].labels}


def _loader(n_graphs=8, missing=False):
    graphs = [_graph(5 + i % 3, i, dtype=torch.float32) for i in range(n_graphs)]
    if missing:
        graphs[0]["atom"].vec_labels[:, 1] = float("nan")
        graphs[1]["atom"].labels[:, 1] = float("nan")
    return DataLoader(graphs, batch_size=4, collate_fn=_collate)


def test_fit_logs_split_losses_and_checkpoint_round_trips(tmp_path):
    model = _model()
    trainer = pl.Trainer(
        max_epochs=2, accelerator="cpu", devices=1, logger=False,
        enable_checkpointing=False, enable_progress_bar=False, num_sanity_val_steps=0,
    )
    before = model.vector_head.gate[2].weight.detach().clone()
    trainer.fit(model, _loader(missing=True), _loader())
    m = trainer.callback_metrics
    for mode in ("train", "val"):
        for key in (f"{mode}_loss", f"{mode}_loss_charge", f"{mode}_loss_vec",
                    f"{mode}_vec_mae_{VEC[0]}", f"{mode}_vec_mae_{VEC[1]}"):
            assert key in m and torch.isfinite(m[key]), key
        assert torch.allclose(m[f"{mode}_loss"], m[f"{mode}_loss_charge"] + m[f"{mode}_loss_vec"], rtol=1e-4)
    assert not torch.equal(before, model.vector_head.gate[2].weight)

    path = str(tmp_path / "m.ckpt")
    trainer.save_checkpoint(path)
    loaded = GCNNodePred.load_from_checkpoint(path, weights_only=False).eval()
    assert loaded.hparams.vector_targets == VEC and loaded.hparams.vector_scales == SCALES
    batch = _batch()
    batch["atom"].feat, batch["bond"].feat, batch["global"].feat = (
        batch["atom"].feat.float(), batch["bond"].feat.float(), batch["global"].feat.float())
    q0, v0 = _run(model.eval(), batch)
    q1, v1 = _run(loaded, batch)
    assert torch.equal(q0, q1) and torch.equal(v0, v1)


_FIT = dict(accelerator="cpu", devices=1, logger=False, enable_checkpointing=False,
            enable_progress_bar=False, num_sanity_val_steps=0)


def _strip(loader, which=None):
    graphs = list(loader.dataset)
    for i, g in enumerate(graphs):
        if which is None or i in which:
            del g["atom"].vec_labels
    return DataLoader(graphs, batch_size=4, collate_fn=_collate)


def test_sets_without_vector_labels_are_scored_on_the_scalar_heads():
    trainer = pl.Trainer(max_epochs=1, **_FIT)
    trainer.fit(_model(), _loader(), _strip(_loader()))
    m = trainer.callback_metrics
    assert torch.isfinite(m["val_loss"]) and torch.allclose(m["val_loss"], m["val_loss_charge"], rtol=1e-5)
    assert "val_loss_vec" not in m and "train_loss_vec" in m
    # a train set with no vector label at all is an error, reported at the end of the epoch
    with pytest.raises(ValueError, match="vec_labels"):
        pl.Trainer(max_epochs=1, **_FIT).fit(_model(), _strip(_loader()), _loader())


def test_partly_labelled_train_set_with_an_unlabelled_batch_trains():
    # the first batch (graphs 0-3) has no vector labels at all, the second has them
    trainer = pl.Trainer(max_epochs=1, **_FIT)
    trainer.fit(_model(), _strip(_loader(), which={0, 1, 2, 3}), _loader())
    m = trainer.callback_metrics
    assert torch.isfinite(m["train_loss"]) and torch.isfinite(m["train_loss_vec"])
    assert torch.allclose(m["train_loss"], m["train_loss_charge"] + m["train_loss_vec"], rtol=1e-4)


def test_monitor_is_seeded_when_validation_skips_the_first_epoch():
    # no validation in epoch 0: the plateau scheduler still finds val_loss at its first step
    trainer = pl.Trainer(max_epochs=2, check_val_every_n_epoch=2, **_FIT)
    trainer.fit(_model(), _loader(), _loader())
    assert trainer.callback_metrics["val_loss"] < 1e6
    # with validation every epoch the placeholder never replaces the real value
    trainer = pl.Trainer(max_epochs=1, **_FIT)
    trainer.fit(_model(), _loader(), _loader())
    assert trainer.callback_metrics["val_loss"] < 1e6


def test_checkpoint_without_vector_hparams_still_loads(tmp_path):
    model = _model(vectors=False)
    trainer = pl.Trainer(max_epochs=1, accelerator="cpu", devices=1, logger=False,
                         enable_checkpointing=False, enable_progress_bar=False, num_sanity_val_steps=0)
    trainer.fit(model, _loader(), _loader())
    assert "train_loss_vec" not in trainer.callback_metrics
    path = str(tmp_path / "old.ckpt")
    trainer.save_checkpoint(path)
    ckpt = torch.load(path, weights_only=False)
    for key in ("vector_targets", "vector_scales", "vector_loss_weight", "vector_head_hidden", "vector_columns", "monitor"):
        ckpt["hyper_parameters"].pop(key)
    torch.save(ckpt, path)
    loaded = GCNNodePred.load_from_checkpoint(path, weights_only=False)
    assert loaded.vector_head is None and loaded.hparams.monitor == "val_mae"


def test_collate_carries_vec_labels_and_fills_missing_ones_with_nan():
    batch = collate_hetero_direct([_graph(4, 0), _graph(6, 1)])
    assert batch["atom"].vec_labels.shape == (10, 2, 3)
    plain = [_graph(4, 0), _graph(6, 1)]
    for g in plain:
        del g["atom"].vec_labels
    assert "vec_labels" not in collate_hetero_direct(plain)["atom"]

    # a graph without vector labels shares a batch with one that has them
    a, b, c = _graph(4, 0), _graph(6, 1), _graph(3, 2)
    del a["atom"].vec_labels, c["atom"].vec_labels
    mixed = collate_hetero_direct([a, b, c])
    assert not hasattr(mixed, "to_data_list") and mixed["atom"].vec_labels.shape == (13, 2, 3)
    assert torch.isnan(mixed["atom"].vec_labels[:4]).all() and torch.isnan(mixed["atom"].vec_labels[10:]).all()
    assert torch.equal(mixed["atom"].vec_labels[4:10], b["atom"].vec_labels)
    assert mixed["atom"].vec_labels.dtype == b["atom"].vec_labels.dtype
