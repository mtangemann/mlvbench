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
