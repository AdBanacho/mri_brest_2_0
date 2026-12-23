"""S1 fine-tuning mechanics on CPU with a tiny random-weight model built from the mri_foundation classes.

Needs torch + the ``.[segment]`` extras (einops, torchvision) and the read-only mri_foundation checkout
(``$MRI_FOUNDATION_REPO``, else ``C:\\code\\mri_foundation``) for the model classes only; no weights. Skipped
otherwise. The checkout must stay unchanged (no bytecode written into it).
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(os.environ.get("MRI_FOUNDATION_REPO", r"C:\code\mri_foundation"))
pytestmark = [
    pytest.mark.skipif(not (REPO / "models" / "sam" / "__init__.py").is_file(),
                       reason=f"mri_foundation checkout not found under {REPO}"),
    pytest.mark.skipif(any(importlib.util.find_spec(m) is None for m in ("torch", "einops", "torchvision")),
                       reason="needs torch and the .[segment] extras (einops, torchvision)"),
]
TINY = dict(encoder_embed_dim=32, encoder_depth=12, encoder_num_heads=2, encoder_global_attn_indexes=[2, 5, 8, 11],
            image_size=64)


def _repo_state():
    status = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=all"],
                            capture_output=True, text=True).stdout
    return status, sorted(str(p) for p in REPO.rglob("__pycache__"))


@pytest.fixture(scope="module", autouse=True)
def repo_untouched():
    before = _repo_state()
    yield
    assert _repo_state() == before, "the mri_foundation checkout was modified"


def tiny_model(seed: int = 0, adapters=(0, 1, 10, 11)):
    import torch

    from mribreast.prepare.segmentation.mri_core import build_architecture

    torch.manual_seed(seed)
    return build_architecture(REPO, TINY, encoder_adapter_depths=adapters)


@pytest.fixture(scope="module")
def items_dir(tmp_path_factory):
    from mribreast.prepare.cli import main
    from tests.unit.test_segmentation_pooled import build_dataset

    root = tmp_path_factory.mktemp("seg_train")
    paths = build_dataset(root)
    out = root / "items"
    assert main(["pooled-seg-items", "--phase_records", str(paths["records"]), "--mama_mask_manifest",
                 str(paths["mama_manifest"]), "--duke_masks_root", str(paths["duke_masks"]),
                 "--annotation_boxes_file", str(paths["boxes"]), "--out_dir", str(out)]) == 0
    return out


SETTINGS = dict(steps=3, batch_size=2, warmup_steps=1, checkpoint_every=2, lr=1e-3, amp=False)


def test_only_adapters_of_blocks_0_1_10_11_prompt_encoder_and_decoder_train():
    from mribreast.prepare.segmentation import train

    model = tiny_model()
    names = set(train.configure_trainable(model))
    params = dict(model.named_parameters())
    assert {n for n in params if n.startswith(("prompt_encoder.", "mask_decoder."))} <= names
    encoder = {n for n in names if n.startswith("image_encoder.")}
    assert encoder and all("Adapter" in n for n in encoder)
    assert {int(n.split(".")[2]) for n in encoder} == {0, 1, 10, 11}
    frozen = set(params) - names
    assert any(n.startswith("image_encoder.neck.") for n in frozen)
    assert all(not params[n].requires_grad for n in frozen)
    assert "image_encoder.patch_embed.proj.weight" in frozen and "image_encoder.blocks.0.attn.qkv.weight" in frozen
    with pytest.raises(ValueError, match="adapters"):
        train.configure_trainable(tiny_model(adapters=(0, 1)))


def test_sampler_prompts_are_jittered_boxes_inside_windows_and_deterministic(items_dir):
    from mribreast.prepare.segmentation import pooled, train

    items = pooled.read_items(items_dir)
    settings = train.TrainSettings(**SETTINGS)
    a = train.SliceSampler(items, items_dir / "cache", settings, seed=3).sample(16)
    b = train.SliceSampler(items, items_dir / "cache", settings, seed=3).sample(16)
    assert all(np.array_equal(x, y) for x, y in zip(a.windows, b.windows)) and a.boxes == b.boxes
    for window, box, target in zip(a.windows, a.boxes, a.targets):
        side = window.shape[0]
        assert window.shape == (side, side) == target.shape and side >= settings.min_window
        assert window.dtype == np.float32 and 0.0 <= window.min() and window.max() <= 1.0
        x0, y0, x1, y1 = box
        assert 0 <= x0 < x1 <= side and 0 <= y0 < y1 <= side
        assert target.any()                                       # a slice through the lesion
        inside = np.zeros_like(target)
        inside[int(y0):int(np.ceil(y1)), int(x0):int(np.ceil(x1))] = True
        assert target[inside].sum() >= 0.5 * target.sum()         # the prompt covers the lesion (jitter <= 10 %)


def test_loss_prefers_the_matching_output():
    import torch

    from mribreast.prepare.segmentation import train

    target = torch.zeros(1, 8, 8)
    target[0, 2:6, 2:6] = 1
    good = torch.where(target.bool(), 10.0, -10.0)
    logits = torch.stack([-good, good, -good], dim=1)             # output 1 is right
    loss, parts = train.segmentation_loss(logits, torch.tensor([[0.0, 1.0, 0.0]]), target)
    assert parts["seg"] < 0.01 and parts["iou"] < 1e-6
    wrong, _ = train.segmentation_loss(-logits, torch.tensor([[0.0, 1.0, 0.0]]), target)
    assert wrong > loss


def test_fold_training_is_deterministic_resumable_and_round_trips_through_weights_state_dict(items_dir, tmp_path,
                                                                                             monkeypatch):
    import torch

    from mribreast.prepare.segmentation import pooled, train
    from mribreast.prepare.segmentation.mri_core import MriCoreSegmenter, build_model

    items = pooled.read_items(items_dir)
    fold = pooled.loco_folds()["loco-DUKE"]
    train_items, _ = pooled.split_items(items, fold)
    settings = train.TrainSettings(**SETTINGS)
    run = lambda out, model: train.train_fold(train_items, items_dir / "cache", out, model, {"weights": "tiny"},  # noqa: E731
                                              settings, fold="loco-DUKE", test_collections=["DUKE"], log=lambda m: None)
    manifest = run(tmp_path / "a", tiny_model(seed=5))
    run(tmp_path / "b", tiny_model(seed=5))
    a = torch.load(tmp_path / "a" / train.CHECKPOINT_NAME, weights_only=True)
    b = torch.load(tmp_path / "b" / train.CHECKPOINT_NAME, weights_only=True)
    assert all(torch.equal(a["state_dict"][k], b["state_dict"][k]) for k in a["state_dict"])
    assert manifest["train_collections"] == ["ISPY1", "ISPY2", "NACT"] and manifest["test_collections"] == ["DUKE"]
    assert "DUKE" not in manifest["known_overlap"].split("masks of ")[1].split(" (")[0]
    patients = pd.read_csv(tmp_path / "a" / "train_patients.csv")
    assert "DUKE" not in set(patients["collection"]) and len(patients) == len(train_items)
    assert not (tmp_path / "a" / train.RESUME_NAME).exists() and (tmp_path / "a" / "COMPLETE").is_file()
    assert len(pd.read_csv(tmp_path / "a" / "loss.csv")) == settings.steps

    # killed after the step-2 checkpoint: the rerun resumes there and ends with the same weights
    original, calls = train.SliceSampler.sample, {"n": 0}

    def dying(self, n):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return original(self, n)

    monkeypatch.setattr(train.SliceSampler, "sample", dying)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path / "c", tiny_model(seed=5))
    assert (tmp_path / "c" / train.RESUME_NAME).is_file() and not (tmp_path / "c" / "COMPLETE").exists()
    monkeypatch.setattr(train.SliceSampler, "sample", original)
    run(tmp_path / "c", tiny_model(seed=99))                     # different init: overwritten by the resume state
    c = torch.load(tmp_path / "c" / train.CHECKPOINT_NAME, weights_only=True)
    assert all(torch.equal(a["state_dict"][k], c["state_dict"][k]) for k in a["state_dict"])
    assert run(tmp_path / "c", tiny_model())["settings_fingerprint"] == manifest["settings_fingerprint"]   # reused

    # --weights state_dict: our loader rebuilds the architecture and adapters from the checkpoint
    model, info = build_model(REPO, "state_dict", checkpoint=tmp_path / "a" / train.CHECKPOINT_NAME)
    assert info["encoder_adapter_depths"] == [0, 1, 10, 11] and info["frame"] == 64 and info["num_mask_outputs"] == 3
    loaded = model.state_dict()
    assert all(torch.equal(loaded[k], a["state_dict"][k]) for k in a["state_dict"])
    segmenter = MriCoreSegmenter(REPO, "state_dict", checkpoint=tmp_path / "a" / train.CHECKPOINT_NAME)
    assert segmenter.model_id.startswith("state_dict:") and segmenter.describe()["frame"] == 64
    assert segmenter.describe()["training"]["fold"] == "loco-DUKE"
    (result,) = segmenter.segment([np.random.default_rng(0).random((40, 40)).astype(np.float32)], [(10, 10, 30, 30)])
    assert result.logits.shape == (40, 40) and np.isfinite(result.logits).all()


def test_train_command_runs_one_array_index(items_dir, tmp_path, monkeypatch):
    from mribreast.prepare.cli import main
    from mribreast.prepare.segmentation import train

    monkeypatch.setattr(train, "build_base_model", lambda args, settings: (tiny_model(settings.seed), {"weights": "tiny"}))
    out = tmp_path / "train"
    assert main(["pooled-seg-train", "--items_dir", str(items_dir), "--out_dir", str(out), "--fold", "4",
                 "--mri_foundation_repo", str(REPO), "--steps", "1", "--batch_size", "1", "--device", "cpu"]) == 0
    assert (out / "final" / "COMPLETE").is_file() and not (out / "loco-DUKE").exists()
    manifest = __import__("json").loads((out / "final" / "train_manifest.json").read_text())
    assert manifest["train_collections"] == ["DUKE", "ISPY1", "ISPY2", "NACT"] and manifest["test_collections"] == []
    with pytest.raises(ValueError):
        train.resolve_folds("7", __import__("mribreast.prepare.segmentation.pooled", fromlist=["x"]).loco_folds())


SAM = REPO / "pretrained_weights" / "sam_vit_b_01ec64.pth"
CORE = REPO / "pretrained_weights" / "mri_foundation.pth"


@pytest.mark.slow
@pytest.mark.skipif(not (SAM.is_file() and CORE.is_file()), reason="MRI-CORE/SAM weights not found")
def test_adapters_leave_every_published_tensor_loaded():
    """Real weights: with adapters only the new Adapter tensors are not from SAM/MRI-CORE."""
    import torch

    from mribreast.prepare.segmentation.mri_core import build_model

    torch.manual_seed(0)
    plain, _ = build_model(REPO, "mri_core", sam_checkpoint=SAM, mri_core_checkpoint=CORE)
    plain_state = {k: v.clone() for k, v in plain.state_dict().items()}
    del plain
    adapted, info = build_model(REPO, "mri_core", sam_checkpoint=SAM, mri_core_checkpoint=CORE,
                                encoder_adapter_depths=(0, 1, 10, 11))
    state = adapted.state_dict()
    new = set(state) - set(plain_state)
    assert new and all("Adapter" in k for k in new) and info["encoder_adapter_depths"] == [0, 1, 10, 11]
    assert all(torch.equal(state[k], plain_state[k]) for k in plain_state)
