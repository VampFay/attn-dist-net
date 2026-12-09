import torch

from src.models.attn_dist_unet import AttnDistUNet, SOTAAttnHoVerUNet
from src.models.factory import build_model


def test_model_output_contract_without_network() -> None:
    model = AttnDistUNet(encoder_name="resnet18", encoder_weights=None)
    image = torch.randn(1, 3, 64, 64)
    model.train()
    output = model(image)
    assert output.mask_logits.shape == (1, 1, 64, 64)
    assert output.distance.shape == (1, 1, 64, 64)
    assert len(output.deep_supervision) == 3
    model.eval()
    with torch.inference_mode():
        assert model(image).deep_supervision == ()


def test_sota_hover_unet_supports_resnet_and_convnext_skips() -> None:
    image = torch.randn(1, 3, 64, 64)
    for encoder in ("resnet18", "tu-convnext_tiny"):
        model = build_model("hover-attn-dist", encoder, encoder_weights=None, num_classes=5)
        assert isinstance(model, SOTAAttnHoVerUNet)
        model.train()
        out = model(image)
        assert out.mask_logits.shape == (1, 1, 64, 64)
        assert out.distance.shape == (1, 1, 64, 64)
        assert out.hv_map is not None and out.hv_map.shape == (1, 2, 64, 64)
        assert float(out.hv_map.detach().min()) >= -1.0
        assert float(out.hv_map.detach().max()) <= 1.0
        assert out.type_logits is not None and out.type_logits.shape == (1, 6, 64, 64)
        assert len(out.deep_supervision) == 3
        model.eval()
        with torch.inference_mode():
            assert model(image).deep_supervision == ()
