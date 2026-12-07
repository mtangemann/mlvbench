"""Tests for timm models.

The shared adapter contract is covered in `test_all.py`. This module adds specific tests
for models from the timm library.
"""

import pytest
import torch

from mlvbench.models import build_model

# We test a range of models covering different parameter counts, patch sizes and
# resolutions. Moreover, we include at least one checkpoint from each timm submodule.
# fmt: off
MODELS = [
    "timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k",  # vision_transformer.py
    "timm/vit_base_patch32_224.orig_in21k",            # vision_transformer.py
    "timm/beit_base_patch16_224.in22k_ft_in22k",       # beit.py (no dynamic_img_size)
    "timm/deit_tiny_patch16_224.fb_in1k",              # deit.py
    "timm/vit_pe_core_tiny_patch16_384.fb",            # eva.py
]

# Models whose architecture supports `dynamic_img_size=True`.
DYNAMIC_IMG_SIZE_MODELS = [
    "timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k",  # vision_transformer.py
    "timm/vit_base_patch32_224.orig_in21k",            # vision_transformer.py
    "timm/deit_tiny_patch16_224.fb_in1k",              # deit.py
    "timm/vit_pe_core_tiny_patch16_384.fb",            # eva.py
]

# Models that only normalize after pooling (fc_norm) or not at all.
MODELS_WITHOUT_FINAL_NORM = [
    "timm/beit_base_patch16_224.in22k_ft_in22k",       # beit.py, fc_norm only
    "timm/vit_pe_spatial_tiny_patch16_512.fb",         # eva.py, no final norm
]
# fmt: on


@pytest.mark.parametrize("model_name", MODELS)
def test_forward_features_returns_features_with_correct_shape(model_name: str, device):
    """Test that each timm submodule builds and returns correctly shaped features."""
    model = build_model(model_name, device=device)

    with torch.no_grad():
        image = torch.randn(1, 3, model.input_size, model.input_size, device=device)
        features = model.forward_features(image)

    # All features should have shape (B, N, C) where N is the number of patch tokens,
    # and live on the requested device.
    assert set(features.layers) == set(model.layer_names)
    num_tokens = (model.input_size // model.patch_size) ** 2
    for layer in model.layer_names:
        feature = features.patch(layer)
        assert feature.shape == (1, num_tokens, model.embed_dim)
        assert feature.device.type == device.type


@pytest.mark.parametrize("model_name", DYNAMIC_IMG_SIZE_MODELS)
def test_forward_features_supports_non_native_resolution(model_name: str, device):
    """Test that models supporting dynamic image sizes accept non-native inputs."""
    model = build_model(model_name, device=device)

    height = model.input_size + 2 * model.patch_size
    width = model.input_size - model.patch_size
    grid_size = (height // model.patch_size, width // model.patch_size)

    with torch.no_grad():
        image = torch.randn(1, 3, height, width, device=device)
        features = model.forward_features(image)

    assert features.layout.grid_size == grid_size
    num_tokens = grid_size[0] * grid_size[1]
    for layer in model.layer_names:
        assert features.patch(layer).shape == (1, num_tokens, model.embed_dim)


@pytest.mark.parametrize("model_name", MODELS + MODELS_WITHOUT_FINAL_NORM)
def test_norm_applies_final_norm_layer(model_name: str, device):
    """`norm=True` applies the final norm, and is a no-op for models without one."""
    model = build_model(model_name, pretrained=False, device=device)
    normed = build_model(model_name, pretrained=False, device=device, norm=True)
    assert model.has_final_norm == (model_name not in MODELS_WITHOUT_FINAL_NORM)

    layer = model.layer_names[0]
    with torch.no_grad():
        image = torch.randn(1, 3, model.input_size, model.input_size, device=device)
        raw = model.forward_features(image, layers=[layer])._tokens[layer]
        normed_tokens = normed.forward_features(image, layers=[layer])._tokens[layer]
        expected = model._model.norm(raw.to(model.dtype)).to(torch.float32)

    torch.testing.assert_close(normed_tokens, expected)
    if not model.has_final_norm:
        torch.testing.assert_close(normed_tokens, raw)
