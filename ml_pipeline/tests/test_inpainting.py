from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ml_pipeline.inpainting.dataset import InpaintingDataset, is_validation
from ml_pipeline.inpainting.inference import load_model, restore_page
from ml_pipeline.inpainting.losses import InpaintingLoss, gram_matrix
from ml_pipeline.inpainting.metrics import hole_ink_f1, psnr, ssim
from ml_pipeline.inpainting.pconv_unet import PartialConv2d, PConvConfig, PConvUNet
from ml_pipeline.inpainting.train import BEST_NAME, LAST_NAME, parse_args, train

SMALL = PConvConfig(base_channels=8, levels=6, max_channels=32)


def test_partial_conv_equals_plain_conv_when_nothing_is_masked() -> None:
    torch.manual_seed(0)
    layer = PartialConv2d(3, 4, 3)
    x = torch.randn(2, 3, 16, 16)
    out, new_mask = layer(x, torch.ones(2, 1, 16, 16))
    # Zero padding makes border windows "partially valid", so compare the interior only.
    expected = F.conv2d(x, layer.conv.weight, layer.bias, padding=1)
    torch.testing.assert_close(out[..., 1:-1, 1:-1], expected[..., 1:-1, 1:-1], rtol=1e-4, atol=1e-5)
    assert new_mask.all()


def test_partial_conv_zeroes_fully_masked_windows_and_shrinks_hole() -> None:
    layer = PartialConv2d(1, 2, 3)
    mask = torch.ones(1, 1, 12, 12)
    mask[..., 3:9, 3:9] = 0
    out, new_mask = layer(torch.randn(1, 1, 12, 12), mask)
    assert (out[..., 5:7, 5:7] == 0).all()  # windows entirely inside the hole
    assert new_mask[..., 4:8, 4:8].sum() < new_mask[..., 3:9, 3:9].sum()
    assert new_mask[..., 3, 3] == 1  # hole border now has valid neighbours


def test_unet_output_shape_and_independence_from_hole_pixels() -> None:
    torch.manual_seed(0)
    model = PConvUNet(SMALL).eval()
    x = torch.rand(2, 2, 256, 256)
    hole = torch.zeros(2, 1, 256, 256)
    hole[..., 60:140, 80:200] = 1
    tampered = x.clone()
    tampered[..., 60:140, 80:200] = torch.rand(2, 2, 80, 120)  # change only what lies under the hole
    with torch.no_grad():
        a, b = model(x, hole), model(tampered, hole)
    assert a.shape == (2, 1, 256, 256)
    assert 0 <= a.min() and a.max() <= 1
    torch.testing.assert_close(a, b)  # model cannot see destroyed pixels


def test_unet_rejects_bad_size() -> None:
    with pytest.raises(ValueError):
        PConvUNet(SMALL)(torch.rand(1, 2, 100, 100), torch.zeros(1, 1, 100, 100))


def test_loss_terms_finite_and_backpropagate() -> None:
    torch.manual_seed(0)
    model = PConvUNet(SMALL)
    x, target = torch.rand(2, 2, 256, 256), (torch.rand(2, 1, 256, 256) > 0.2).float()
    hole = torch.zeros(2, 1, 256, 256)
    hole[..., 100:150, 100:150] = 1
    criterion = InpaintingLoss(use_vgg=True, pretrained_vgg=False)
    terms = criterion(model(x, hole), target, hole)
    assert set(terms) >= {"valid", "hole", "perceptual", "style", "tv", "total"}
    assert all(torch.isfinite(v) for v in terms.values())
    terms["total"].backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
    assert all(p.grad is None for p in criterion.vgg.parameters())  # VGG stays frozen


def test_perfect_prediction_scores() -> None:
    target = (torch.rand(1, 1, 64, 64) > 0.3).float()
    hole = torch.zeros_like(target)
    hole[..., 10:30, 10:30] = 1
    assert psnr(target, target) > 90
    assert ssim(target, target) == pytest.approx(1.0, abs=1e-4)
    assert hole_ink_f1(target, target, hole) == pytest.approx(1.0)
    assert gram_matrix(torch.ones(1, 2, 4, 4)).shape == (1, 2, 2)


def _write_triplets(root: Path, count: int) -> None:
    rng = np.random.default_rng(0)
    for sub in ("degraded", "mask", "clean"):
        (root / sub).mkdir(parents=True)
    for i in range(count):
        clean = np.full((256, 256), 255, np.uint8)
        for _ in range(6):
            y, x = rng.integers(20, 236, 2)
            cv2.line(clean, (int(x) - 15, int(y)), (int(x) + 15, int(y) + 5), 0, 3)
        mask = np.zeros_like(clean)
        y, x = rng.integers(30, 200, 2)
        mask[y : y + 30, x : x + 30] = 255
        degraded = cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR)
        degraded[mask > 0] = 40
        name = f"{i:06d}.png"
        cv2.imwrite(str(root / "degraded" / name), degraded)
        cv2.imwrite(str(root / "mask" / name), mask)
        cv2.imwrite(str(root / "clean" / name), clean)


def test_dataset_contract_and_split(tmp_path: Path) -> None:
    _write_triplets(tmp_path, 6)
    sample = InpaintingDataset(tmp_path, "all")[0]
    assert sample["input"].shape == (2, 256, 256) and sample["input"].dtype == torch.float32
    assert set(sample["hole"].unique().tolist()) <= {0.0, 1.0}
    assert set(sample["target"].unique().tolist()) <= {0.0, 1.0}
    train_names = set(InpaintingDataset(tmp_path, "train", 0.5).names)
    val_names = set(InpaintingDataset(tmp_path, "val", 0.5).names)
    assert not train_names & val_names and len(train_names | val_names) == 6
    assert is_validation("000001.png", 0.5) == is_validation("000001.png", 0.5)


def test_train_smoke_resume_and_inference(tmp_path: Path) -> None:
    data, out = tmp_path / "data", tmp_path / "ckpt"
    _write_triplets(data, 8)
    common = [
        "--data-dir",
        str(data),
        "--out-dir",
        str(out),
        "--batch-size",
        "2",
        "--workers",
        "0",
        "--no-vgg",
        "--base-channels",
        "8",
        "--val-fraction",
        "0.25",
        "--device",
        "cpu",
    ]
    first = train(parse_args([*common, "--epochs", "1"]))
    assert (out / LAST_NAME).is_file() and (out / BEST_NAME).is_file() and (out / "history.csv").is_file()
    assert len(first["history"]) == 1 and list((out / "previews").glob("*.png"))

    second = train(parse_args([*common, "--epochs", "2", "--resume", "auto"]))
    assert [row["epoch"] for row in second["history"]] == [0, 1]

    model = load_model(out / BEST_NAME)
    page = cv2.imread(str(data / "degraded" / "000000.png"))
    page = cv2.resize(page, (500, 380))
    mask = np.zeros(page.shape[:2], np.uint8)
    mask[100:140, 200:260] = 1
    result = restore_page(model, page, mask)
    from ml_pipeline.inpainting.dataset import build_model_input

    original_binary, _ = build_model_input(page)
    assert result.restored.shape == mask.shape and set(np.unique(result.restored)) <= {0, 255}
    np.testing.assert_array_equal(result.restored[mask == 0], original_binary[mask == 0])  # pixel lock
    assert result.reconstructed.sum() == mask.sum() and not result.locked_tiles


def test_large_tear_tile_is_locked_not_guessed() -> None:
    model = PConvUNet(SMALL).eval()
    page = np.full((256, 256, 3), 220, np.uint8)
    cv2.putText(page, "khasra", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (20, 20, 20), 3)
    mask = np.zeros((256, 256), np.uint8)
    mask[20:236, 20:236] = 1  # ~71% contiguous damage > 35% lockout
    result = restore_page(model, page, mask)
    from ml_pipeline.inpainting.dataset import build_model_input

    original_binary, _ = build_model_input(page)
    assert result.locked_tiles == [(0, 0)]
    assert result.reconstructed.sum() == 0
    np.testing.assert_array_equal(result.restored, original_binary)  # nothing invented


def test_gram_matrix_stays_finite_under_fp16_autocast():
    from ml_pipeline.inpainting.losses import gram_matrix

    feats = torch.full((1, 4, 128, 128), 10.0)  # raw sum 1.6M per entry: inf in fp16
    try:
        with torch.autocast(device_type="cpu", dtype=torch.float16):
            g = gram_matrix(feats)
    except RuntimeError:
        pytest.skip("CPU fp16 autocast unsupported in this torch build")
    assert g.dtype == torch.float32 and torch.isfinite(g).all()
    assert torch.allclose(g, torch.full_like(g, 25.0))  # 10*10*16384 / (4*16384)
