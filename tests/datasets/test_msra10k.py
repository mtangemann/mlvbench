"""Tests for the MSRA-10K dataset."""

import pytest
import torch

from mlvbench.datasets.msra10k import _MSRA10K_URL, MSRA10KDataset
from mlvbench.download import DOWNLOADS_PATH, _get_cache_key


@pytest.fixture(scope="module")
def datasets() -> list[MSRA10KDataset]:
    if not (DOWNLOADS_PATH / _get_cache_key(_MSRA10K_URL)).exists():
        pytest.skip("MSRA-10K has not been downloaded.")
    return [
        MSRA10KDataset(subset, image_size=224) for subset in MSRA10KDataset.subsets()
    ]


def test_segmentation_masks_are_binary(datasets):
    """All segmentation masks contain only the values 0 and 1."""
    non_binary = []
    num_samples = 0
    for dataset in datasets:
        for sample in dataset:
            num_samples += 1
            values = torch.unique(sample["segmentation"]).tolist()
            if not set(values).issubset({0, 1}):
                non_binary.append(sample["__key__"])

    assert not non_binary, (
        f"{len(non_binary)} of {num_samples} masks are non-binary, "
        f"e.g. {non_binary[:10]}"
    )
