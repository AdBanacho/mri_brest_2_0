"""Multi-task networks, losses, samplers, frozen-feature models and weight loading (task P5). CPU, random weights."""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from mribreast import cli
from mribreast.contracts import AUX_ONLY, COLLECTION, LABEL, PATIENT_ID, STUDY_ID, FoldData, target_column
from mribreast.models.multitask import (MISSING, FeatureScaler, MultiTaskImageBranch, masked_head_losses, soft_dice_loss,
                                        training_rows)
from mribreast.models.multitask_networks import Backbone, MultiTaskCNN, MultiTaskMLP, load_medicalnet
from mribreast.models.samplers import BalancedGroupBatchSampler, EpochBatchSampler
from mribreast.protocol import splits
from mribreast.tabular.models import GroupedCVLogisticRegression
from tests.pooled_world import feature_overrides, world_cfg, write_world

REPO = Path(os.environ.get("MRI_FOUNDATION_REPO", r"C:\code\mri_foundation"))


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return write_world(tmp_path_factory.mktemp("pooled_models"))


# ------------------------------------------------------------------------------------------------- label masking
def test_head_loss_is_the_mean_over_its_labelled_rows():
    logits = {"a": torch.randn(5, 2, requires_grad=True), "b": torch.randn(5, 3, requires_grad=True)}
    labels = torch.tensor([[0, 2], [1, MISSING], [1, MISSING], [MISSING, 0], [0, MISSING]])
    weights = {"a": torch.tensor([0.5, 1.5]), "b": torch.tensor([1.0, 2.0, 3.0])}
    out = masked_head_losses(logits, labels, ["a", "b"], weights)
    log_b = torch.log_softmax(logits["b"], dim=1)
    assert out["b"].item() == pytest.approx((-(3 * log_b[0, 2] + log_b[3, 0]) / 2).item(), rel=1e-5)
    (out["a"] + out["b"]).backward()
    assert (logits["a"].grad[3] == 0).all(), "a row without the label gives no gradient to that head"
    assert (logits["b"].grad[[1, 2, 4]] == 0).all() and (logits["b"].grad[[0, 3]] != 0).any()
    assert set(masked_head_losses(logits, torch.full((5, 2), MISSING), ["a", "b"], weights)) == set()


def _fold(n_fit=6, **aux_changes):
    fit = pd.DataFrame({PATIENT_ID: [f"p{i}" for i in range(n_fit)], STUDY_ID: [f"s{i}" for i in range(n_fit)],
                        LABEL: [i % 2 for i in range(n_fit)], COLLECTION: "ISPY1"})
    selection = pd.DataFrame({PATIENT_ID: ["v0", "v1"], STUDY_ID: ["sv0", "sv1"], LABEL: [0, 1], COLLECTION: "ISPY1"})
    aux = pd.DataFrame({PATIENT_ID: ["p0", "p3", "x"], STUDY_ID: ["s0", "s3", "sx"], COLLECTION: "ISPY1",
                        target_column("t"): [1.0, np.nan, 0.0], AUX_ONLY: [False, False, True]})
    for key, value in aux_changes.items():
        aux.loc[2, {"patient": PATIENT_ID, "study": STUDY_ID, "only": AUX_ONLY}[key]] = value
    return FoldData(1, fit, selection, 0, Path("."), auxiliary=aux)


def test_training_rows_merge_and_reject_foreign_labels():
    rows, labels = training_rows(_fold(), ["main", "t"])
    assert rows[STUDY_ID].tolist() == [f"s{i}" for i in range(6)] + ["sx"]
    assert labels[:, 0].tolist() == [0, 1, 0, 1, 0, 1, MISSING]
    assert labels[:, 1].tolist() == [1, MISSING, MISSING, MISSING, MISSING, MISSING, 0]
    for changes in ({"patient": "v0"}, {"patient": "p1"}, {"only": False}, {"study": "sv0", "patient": "v0", "only": False}):
        with pytest.raises(ValueError, match="non-fit patients"):
            training_rows(_fold(**changes), ["main", "t"])
    data = _fold()
    data.auxiliary = None
    with pytest.raises(ValueError, match="auxiliary"):
        training_rows(data, ["main", "t"])


# ------------------------------------------------------------------------------------------------- samplers
def test_balanced_sampler_equal_draws_and_reproducible():
    groups = ["DUKE"] * 60 + ["ISPY2"] * 25 + ["NACT"] * 5
    sampler = BalancedGroupBatchSampler(groups, batch_size=8, seed=3)
    batches = [b for _ in range(3) for b in sampler]
    assert len(batches) == 3 * len(sampler) == 3 * 12
    for batch in batches:
        counts = Counter(groups[i] for i, *_ in batch)
        assert len(batch) == 8 and all(2 <= counts[g] <= 3 for g in ("DUKE", "ISPY2", "NACT"))
    epoch = [i for b in batches[:12] for i, *_ in b]
    totals = Counter(groups[i] for i in epoch)
    assert max(totals.values()) - min(totals.values()) <= 1
    duke = [i for i in epoch if groups[i] == "DUKE"]
    assert len(set(duke)) == len(duke), "a large group is not repeated within an epoch"
    assert {e for b in batches[12:24] for _, e, _ in b} == {1}
    again = BalancedGroupBatchSampler(groups, batch_size=8, seed=3)
    assert [b for _ in range(3) for b in again] == batches
    info = sampler.describe()["groups"]
    assert info["NACT"]["sampling_weight"] == pytest.approx(90 / (3 * 5))
    assert sum(v["share_of_draws"] for v in info.values()) == pytest.approx(1, abs=1e-5)


def test_shuffle_sampler_covers_items_and_drops_singletons():
    sampler = EpochBatchSampler(9, 4, seed=0)
    first, second = list(sampler), list(sampler)
    assert [len(b) for b in first] == [4, 4] and first != second
    assert sorted(i for b in EpochBatchSampler(8, 4, 0) for i, *_ in b) == list(range(8))


# ------------------------------------------------------------------------------------------------- networks
@pytest.mark.parametrize("name, dims", [("fcn", 3), ("resnet10", 3), ("resnet18", 3), ("resnet18", 2),
                                        ("densenet121", 2), ("densenet121", 3)])
def test_backbones_heads_and_decoder(name, dims):
    net = MultiTaskCNN(name, spatial_dims=dims, in_channels=4, heads={"a": 2, "b": 4}, segmentation=True)
    x = torch.randn((2, 4) + (32,) * dims)
    out = net(x)
    assert out["logits"]["a"].shape == (2, 2) and out["logits"]["b"].shape == (2, 4)
    assert out["segmentation"].shape == (2, 1) + (32,) * dims
    (out["logits"]["b"].sum() + out["segmentation"].sum()).backward()
    assert net.heads.layers["a"].weight.grad is None and net.decoder.out.weight.grad is not None
    assert net(x, segment=False)["segmentation"] is None


def test_densenet_features_equal_the_existing_network():
    from mribreast.models.networks import make_network

    torch.manual_seed(0)
    reference = make_network("densenet121", spatial_dims=2, in_channels=4, num_classes=2).eval()
    net = MultiTaskCNN("densenet121", spatial_dims=2, in_channels=4, heads={"a": 2}).eval()
    net.backbone.features.load_state_dict(reference.features.state_dict())
    net.heads.layers["a"].load_state_dict(reference.class_layers.out.state_dict())
    x = torch.randn(2, 4, 48, 48)
    torch.testing.assert_close(net(x)["logits"]["a"], reference(x))


def test_dice_uses_expert_masks_only():
    logits, mask = torch.full((2, 1, 4, 4), 10.0), torch.ones(2, 1, 4, 4)
    mask[1] = 0
    assert soft_dice_loss(logits, mask, torch.tensor([True, False])).item() == pytest.approx(0, abs=1e-3)
    assert soft_dice_loss(logits, mask, torch.tensor([False, False])) is None


def test_medicalnet_weights_from_a_local_file(tmp_path):
    source = Backbone("resnet18", spatial_dims=3, in_channels=1)
    state = {f"module.{k}": v for k, v in source.net.state_dict().items() if not k.endswith("num_batches_tracked")}
    torch.save({"state_dict": {**state, "module.conv_seg.0.weight": torch.zeros(1)}}, tmp_path / "medicalnet.pth")
    target = Backbone("resnet18", spatial_dims=3, in_channels=4)
    info = load_medicalnet(target, str(tmp_path / "medicalnet.pth"))
    assert info["unused_tensors"] == ["conv_seg.0.weight"]
    x = torch.randn(1, 1, 24, 24, 24)
    source.eval(), target.eval()
    torch.testing.assert_close(target(x.repeat(1, 4, 1, 1, 1))[-1], source(x)[-1], atol=1e-5, rtol=1e-4)
    with pytest.raises(ValueError, match="does not hold MedicalNet weights"):
        load_medicalnet(Backbone("resnet10", spatial_dims=3, in_channels=4), str(tmp_path / "medicalnet.pth"))


# ------------------------------------------------------------------------------------------------- frozen features
def test_scaler_is_fitted_on_fit_rows_and_round_trips(tmp_path):
    frame = pd.DataFrame({"a": [1.0, 3.0, np.nan], "b": [np.nan] * 3, "c": [2.0] * 3})
    scaler = FeatureScaler.fit(frame, ["a", "b", "c"])
    assert scaler.table["feature"].tolist() == ["a"]
    scaler.save(tmp_path / "s.csv")
    x = pd.DataFrame({"a": [np.nan, 5.0]})
    np.testing.assert_array_equal(FeatureScaler.load(tmp_path / "s.csv").transform(x), scaler.transform(x))
    assert scaler.transform(x)[0, 0] == 0


def test_grouped_logistic_regression_shrinks_noise_and_needs_groups():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(80, 20)), np.tile([0, 1], 40)
    groups = np.repeat(np.arange(40), 2)
    y = groups % 2
    noise = GroupedCVLogisticRegression(random_state=1).fit(x, y, groups=groups)
    x[:, 0] += 3 * y
    signal = GroupedCVLogisticRegression(random_state=1).fit(x, y, groups=groups)
    assert noise.best_c_ < signal.best_c_ and signal.predict_proba(x).shape == (80, 2)
    assert signal.effective_cv_folds_ == 5
    with pytest.raises(ValueError, match="groups"):
        GroupedCVLogisticRegression().fit(x, y)


@pytest.mark.parametrize("arch", ["feature_mlp", "feature_lr"])
def test_frozen_feature_branches(world, tmp_path, arch):
    extra = {"multitask_targets": "her2_pos", "mlp_hidden_layers": "8", "epoch": "5"} if arch == "feature_mlp" else {}
    cfg = world_cfg(world, **{**feature_overrides(world, arch), **extra})
    cohort = cli.build_cohort(cfg)
    plan = splits.make_split_plan(cohort.frame, cfg)
    aux = cli.build_auxiliary(cfg)
    from mribreast.protocol.auxiliary import auxiliary_fit_rows
    data = FoldData(1, splits.role_frame(plan, cohort.frame, 1, ("fit",)),
                    splits.role_frame(plan, cohort.frame, 1, ("calibration",)), 0, tmp_path / "out",
                    auxiliary=auxiliary_fit_rows(aux, plan, cohort.frame, 1) if aux else None)
    trainer = cli.build_trainers(cfg, cohort)["image"]
    predictor = trainer.fit(data)
    predictor.save(tmp_path / "out")
    held = splits.role_frame(plan, cohort.frame, 1, ("outer_eval",))
    p = predictor.predict_proba(held)
    missing = held["mricore_early_000"].isna().to_numpy()
    assert missing.sum() == 1 and np.isnan(p[missing]).all() and np.isfinite(p[~missing]).all()
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(held.loc[~missing, LABEL], p[~missing, 1]) > 0.7
    np.testing.assert_array_equal(trainer.load(tmp_path / "out", 1).predict_proba(held), p)


# ------------------------------------------------------------------------------------------------- image networks
@pytest.mark.parametrize("overrides", [
    {"seg_loss_weight": "0.5", "augmentation": "light", "multitask_targets": "pcr_pooled"},
    {"image_dim": "2d", "target_size": None, "target_size_2d": "16 16", "slice_selection": "mask_max_area",
     "slices_per_study": "3", "batch_sampling": "shuffle"},
], ids=["r2-seg", "r2-2d"])
def test_image_variants_fit_save_load(world, tmp_path, overrides):
    cfg = world_cfg(world, **{"epoch": "1", **overrides})
    _fit_and_reload(cfg, tmp_path)


def test_the_trainer_starts_from_the_medicalnet_file(world, tmp_path):
    """The whole training path, not only the loader: with a tiny learning rate the saved network still is the file."""
    import json

    torch.manual_seed(11)
    source = Backbone("resnet18", spatial_dims=3, in_channels=1).net.state_dict()
    torch.save({"state_dict": {f"module.{k}": v for k, v in source.items()}}, tmp_path / "medicalnet.pth")
    cfg = world_cfg(world, epoch="1", mri_model="resnet18", lr="1e-12", weight_decay="0", optimizer="adam",
                    pretrained_weights_file=str(tmp_path / "medicalnet.pth"))
    _, predictor = _fit_and_reload(cfg, tmp_path)
    network = predictor.network.backbone.net.state_dict()
    for key in ("layer1.0.conv1.weight", "layer4.1.conv2.weight"):
        torch.testing.assert_close(network[key].cpu(), source[key], atol=1e-6, rtol=1e-5)
    record = json.loads((tmp_path / "out" / "image_branch.json").read_text(encoding="utf-8"))["network"]["initial_weights"]
    assert record["file"] == str(tmp_path / "medicalnet.pth") and record["tensors_loaded"] == len(source)


def test_a_fit_without_the_requested_weights_stops(world, tmp_path, monkeypatch):
    cfg = world_cfg(world, epoch="1", mri_model="resnet18", pretrained_weights_file=str(tmp_path / "medicalnet.pth"))
    (tmp_path / "medicalnet.pth").write_bytes(b"x")
    monkeypatch.setattr("mribreast.models.multitask.load_medicalnet", lambda *a: {})
    with pytest.raises(RuntimeError, match="no pretrained tensor was loaded"):
        _fit_and_reload(cfg, tmp_path)


def _fit_and_reload(cfg, tmp_path, trainer=None):
    from mribreast.protocol.auxiliary import auxiliary_fit_rows

    cohort = cli.build_cohort(cfg)
    plan = splits.make_split_plan(cohort.frame, cfg)
    aux = cli.build_auxiliary(cfg)
    trainer = trainer or cli.build_trainers(cfg, cohort)["image"]
    data = FoldData(2, splits.role_frame(plan, cohort.frame, 2, ("fit",)),
                    splits.role_frame(plan, cohort.frame, 2, ("calibration",)), 1, tmp_path / "out",
                    auxiliary=auxiliary_fit_rows(aux, plan, cohort.frame, 2) if aux else None)
    predictor = trainer.fit(data)
    held = splits.role_frame(plan, cohort.frame, 2, ("outer_eval",))
    p = predictor.predict_proba(held)
    assert p.shape == (len(held), 2) and np.allclose(p.sum(axis=1), 1)
    np.testing.assert_array_equal(trainer.load(tmp_path / "out", 2).predict_proba(held), p)
    with pytest.raises(ValueError, match="differs from the configuration"):
        trainer.load(tmp_path / "out", 3)
    return trainer, predictor


def tiny_adapter(world, tmp_path):
    """``(configuration overrides, trainer factory)`` of R3 with a tiny encoder of the repository's class and random
    "checkpoints" in the two published key layouts (``sam.pth``, ``core.pth``)."""
    pytest.importorskip("einops")
    from mribreast.models.mricore_encoder import MriCoreEncoder

    arch = {"embed_dim": 32, "depth": 2, "num_heads": 2, "global_attn_indexes": [1], "window_size": 2}
    torch.manual_seed(5)
    template = MriCoreEncoder(REPO, in_channels=4, image_size=64, architecture=arch).encoder.state_dict()
    base = {k: torch.randn_like(v) * 0.02 for k, v in template.items() if "Adapter" not in k}
    torch.save({f"image_encoder.{k}": v for k, v in base.items()}, tmp_path / "sam.pth")
    core = {}
    for k, v in base.items():
        if k.startswith("blocks."):
            _, n, rest = k.split(".", 2)
            core[f"backbone.blocks.0.{n}.{rest.replace('lin', 'fc')}"] = v + 1e-3
        elif k.startswith("patch_embed."):
            core[f"backbone.{k}"] = v + 1e-3
    torch.save({"teacher": core}, tmp_path / "core.pth")
    overrides = dict(image_arch="mricore_adapter", image_dim="2d", target_size=None, target_size_2d="32 32",
                     slice_selection="mask_all", slices_per_study="3", epoch="1", multitask_targets="her2_pos",
                     sam_checkpoint_file=str(tmp_path / "sam.pth"), mricore_checkpoint_file=str(tmp_path / "core.pth"),
                     mri_foundation_repo=str(REPO))
    cfg = world_cfg(world, **overrides)
    return overrides, lambda: MultiTaskImageBranch(cfg, num_classes=2, mask_provider=cli.build_mask_provider(cfg),
                                                   encoder_architecture=arch)


@pytest.mark.skipif(not (REPO / "models" / "sam" / "__init__.py").is_file(), reason="no mri_foundation checkout")
def test_mricore_adapter_small_random_encoder(world, tmp_path):
    overrides, build = tiny_adapter(world, tmp_path)
    cfg, trainer = world_cfg(world, **overrides), build()
    base = {k.removeprefix("image_encoder."): v for k, v in torch.load(tmp_path / "sam.pth", weights_only=True).items()}
    core = torch.load(tmp_path / "core.pth", weights_only=True)["teacher"]
    before = {p: p.stat().st_mtime_ns for p in (REPO / "models" / "sam").rglob("*")}
    trainer, predictor = _fit_and_reload(cfg, tmp_path, trainer)
    assert {p: p.stat().st_mtime_ns for p in (REPO / "models" / "sam").rglob("*")} == before
    encoder = predictor.network.encoder.encoder
    torch.testing.assert_close(encoder.blocks[0].attn.qkv.weight, core["backbone.blocks.0.0.attn.qkv.weight"])
    torch.testing.assert_close(encoder.neck[0].weight, base["neck.0.weight"])
    saved = torch.load(tmp_path / "out" / "best.ckpt", weights_only=True)["state_dict"]
    assert any("Adapter" in k for k in saved) and not any("qkv" in k for k in saved)
    torch.save({f"image_encoder.{k}": v + 1 for k, v in base.items()}, tmp_path / "sam.pth")
    trainer._weight_files = None
    with pytest.raises(ValueError, match="another sam_checkpoint"):
        trainer.load(tmp_path / "out", 2)


def test_mlp_heads():
    out = MultiTaskMLP(7, {"a": 2, "b": 3}, (5,))(torch.randn(4, 7))
    assert out["logits"]["b"].shape == (4, 3)


# ------------------------------------------------------------------------------------------------- checkpoint ties
def _select(checkpoint, epochs, monkeypatch, tmp_path):
    """Feed ``(auc, loss)`` per epoch to a ModelCheckpoint; the epoch whose weights are on disk at the end."""
    from types import SimpleNamespace

    saved = []
    trainer = SimpleNamespace(strategy=SimpleNamespace(reduce_boolean_decision=lambda v: v))
    monkeypatch.setattr(checkpoint, "_save_checkpoint", lambda t, path: saved.append(epoch))
    monkeypatch.setattr(checkpoint, "_get_metric_interpolated_filepath_name", lambda *a: str(tmp_path / "best.ckpt"))
    monkeypatch.setattr(checkpoint, "_should_remove_checkpoint", lambda *a: False)
    for epoch, (auc, loss) in enumerate(epochs):
        checkpoint._save_monitor_checkpoint(trainer, {"val_auc_roc": torch.tensor(auc), "val_loss": torch.tensor(loss),
                                                      "epoch": torch.tensor(epoch), "step": torch.tensor(epoch)})
    return saved[-1]


@pytest.mark.parametrize("epochs, earliest, by_loss", [
    ([(0.7, 0.9), (0.7, 0.6), (0.7, 0.8)], 0, 1),                 # tie: lower loss, not the untrained first epoch
    ([(0.7, 0.9), (0.8, 2.0), (0.7, 0.1)], 1, 1),                 # a higher AUC always wins, whatever the loss
    ([(0.7, 0.5), (0.7, 0.5)], 0, 0),                             # equal in both: earliest
    ([(float("nan"), 0.1), (0.6, 0.9), (0.6, 0.8)], 1, 2),
    ([(0.7, float("nan")), (0.7, 3.0)], 0, 1),
])
def test_checkpoint_tie_rule(epochs, earliest, by_loss, monkeypatch, tmp_path):
    from pytorch_lightning.callbacks import ModelCheckpoint

    from mribreast.models.multitask import TieBreakCheckpoint
    kw = dict(monitor="val_auc_roc", mode="max", save_top_k=1)
    assert _select(ModelCheckpoint(**kw), epochs, monkeypatch, tmp_path) == earliest
    tied = TieBreakCheckpoint(**kw)
    assert _select(tied, epochs, monkeypatch, tmp_path) == by_loss == tied.best_epoch


def test_tie_rule_in_a_real_fit(world, tmp_path):
    """The recorded epoch is the lowest loss among the epochs with the best AUC, and the saved weights are its."""
    def fit(**kw):
        cfg = world_cfg(world, **{**feature_overrides(world, "feature_mlp"), "epoch": "6", "lr": "0.05",
                                  "mlp_hidden_layers": "4", **kw})
        frame = cli.build_cohort(cfg).frame
        plan = splits.make_split_plan(frame, cfg)
        out = tmp_path / kw.get("checkpoint_tie_break", "default")
        data = FoldData(1, splits.role_frame(plan, frame, 1, ("fit",)), splits.role_frame(plan, frame, 1, ("calibration",)),
                        3, out)
        return cli.build_trainers(cfg, cli.build_cohort(cfg))["image"].fit(data), data, out

    import json
    predictor, data, out = fit(checkpoint_tie_break="val_loss")
    history = pd.read_csv(out / "history.csv")
    top = history[history["val_auc_roc"] == history["val_auc_roc"].max()]
    chosen = json.loads((out / "image_branch.json").read_text())["selection"]
    assert chosen["best_epoch"] == top.loc[top["val_loss"].idxmin(), "epoch"] and "val_loss" in chosen["tie_break"]
    p = predictor.predict_proba(data.selection)
    from sklearn.metrics import roc_auc_score
    usable = ~np.isnan(p).any(axis=1)
    assert roc_auc_score(data.selection[LABEL][usable], p[usable, 1]) == pytest.approx(top["val_auc_roc"].iloc[0], abs=1e-6)
    _, _, plain = fit()
    assert "val_loss" not in pd.read_csv(plain / "history.csv")
    assert "tie_break" not in json.loads((plain / "image_branch.json").read_text())["selection"]
