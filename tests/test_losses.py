import pytest
import torch

from src.models.attn_dist_unet import ModelOutput
from src.utils.losses import AttnDistComboLoss, DiceLoss, ForegroundDistanceLoss, HoVerLoss


def test_sigmoid_distance_activation_is_bounded() -> None:
    criterion = ForegroundDistanceLoss(activation="sigmoid")
    activated = criterion.activate(torch.tensor([-100.0, 0.0, 100.0]))

    assert torch.all((activated >= 0.0) & (activated <= 1.0))
    assert activated[1].item() == pytest.approx(0.5)


def test_background_area_does_not_dominate_distance_loss() -> None:
    criterion = ForegroundDistanceLoss(activation="identity", background_weight=0.25)
    small_prediction = torch.tensor([[[[0.5, 0.25]]]])
    small_target = torch.tensor([[[[1.0, 0.0]]]])
    small_mask = torch.tensor([[[[1.0, 0.0]]]])
    large_prediction = torch.cat(
        (small_prediction[..., :1], small_prediction[..., 1:].expand(1, 1, 1, 63)), dim=-1
    )
    large_target = torch.cat(
        (small_target[..., :1], small_target[..., 1:].expand(1, 1, 1, 63)), dim=-1
    )
    large_mask = torch.cat(
        (small_mask[..., :1], small_mask[..., 1:].expand(1, 1, 1, 63)), dim=-1
    )

    small = criterion(small_prediction, small_target, small_mask)
    large = criterion(large_prediction, large_target, large_mask)

    for small_component, large_component in zip(small, large, strict=True):
        assert small_component.item() == pytest.approx(large_component.item())


def test_foreground_distance_loss_has_finite_gradients_for_empty_regions() -> None:
    criterion = ForegroundDistanceLoss(activation="sigmoid")
    for mask_value in (0.0, 1.0):
        prediction = torch.zeros((1, 1, 4, 4), requires_grad=True)
        target = torch.full_like(prediction, mask_value)
        mask = torch.full_like(prediction, mask_value)

        total, foreground, background = criterion(prediction, target, mask)
        total.backward()

        assert all(torch.isfinite(value) for value in (total, foreground, background))
        assert prediction.grad is not None
        assert torch.isfinite(prediction.grad).all()


def test_combo_loss_reports_every_component() -> None:
    logits = torch.zeros((1, 1, 4, 4), requires_grad=True)
    output = ModelOutput(mask_logits=logits, distance=logits)
    target = torch.zeros_like(logits)

    losses = AttnDistComboLoss()(output, target, target)
    losses.total.backward()

    assert losses.total.item() > 0
    assert losses.distance.item() == pytest.approx(
        losses.distance_foreground.item() + 0.1 * losses.distance_background.item()
    )
    assert torch.isfinite(logits.grad).all()


def test_hover_loss_computes_finite_gradients_with_msge_and_types() -> None:
    mask_logits = torch.zeros((2, 1, 16, 16), requires_grad=True)
    hv_map = torch.zeros((2, 2, 16, 16), requires_grad=True)
    type_logits = torch.zeros((2, 6, 16, 16), requires_grad=True)
    output = ModelOutput(
        mask_logits=mask_logits,
        distance=mask_logits,
        hv_map=hv_map,
        type_logits=type_logits,
    )
    mask_target = torch.zeros((2, 1, 16, 16))
    mask_target[:, :, 4:12, 4:12] = 1.0
    hv_target = torch.zeros((2, 2, 16, 16))
    hv_target[:, 0, 4:12, 4:8] = -0.5
    hv_target[:, 0, 4:12, 8:12] = 0.5
    type_target = torch.zeros((2, 16, 16), dtype=torch.long)
    type_target[:, 4:12, 4:12] = 2

    loss = HoVerLoss()(output, mask_target, hv_target, type_target)
    loss.total.backward()

    assert torch.isfinite(loss.total)
    assert loss.total.item() > 0
    assert mask_logits.grad is not None and torch.isfinite(mask_logits.grad).all()
    assert hv_map.grad is not None and torch.isfinite(hv_map.grad).all()
    assert type_logits.grad is not None and torch.isfinite(type_logits.grad).all()


def test_dice_loss_casts_bfloat16_inputs_to_float32() -> None:
    criterion = DiceLoss()
    logits_f32 = torch.randn(2, 1, 16, 16)
    target_f32 = (torch.rand(2, 1, 16, 16) > 0.5).float()
    loss_f32 = criterion(logits_f32, target_f32)
    loss_bf16 = criterion(logits_f32.bfloat16(), target_f32.bfloat16())
    assert loss_bf16.dtype == torch.float32
    assert torch.isfinite(loss_bf16)
    assert loss_bf16.item() == pytest.approx(loss_f32.item(), abs=1e-2)
