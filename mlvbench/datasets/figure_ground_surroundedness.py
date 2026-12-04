"""Figure-Ground Surroundedness Dataset."""

from pathlib import Path
from typing import Any

import numpy as np

from mlvbench.datasets._base import ProceduralDataset
from mlvbench.stimuli.colors import colorize
from mlvbench.stimuli.shapes import random_idsprite, split_figure
from mlvbench.stimuli.textures import load_textures, texturize


class FigureGroundSurroundednessDataset(ProceduralDataset):
    """Dataset for testing surroundedness as a figure-ground cue.

    Each image contains a random foreground shape from the idsprites dataset. The
    foreground and background regions are filled with different textures from the DTD
    dataset.
    """

    name = "figure_ground_surroundedness"
    version = "2.0.0"

    # All test subsets are views onto the same generated test split and differ only in
    # the image variant they read. `texture_segmentation` is the region map that was
    # used for texturizing the image.
    _TEST_FEATURES = {
        "test": {"image": "image", "segmentation": "segmentation"},
        "test_reversed": {"image": "image_reversed", "segmentation": "segmentation"},
        "test_split": {
            "image": "image_split",
            "segmentation": "segmentation",
            "texture_segmentation": "segmentation_split",
        },
        "test_color": {"image": "image_color", "segmentation": "segmentation"},
        "test_color_reversed": {
            "image": "image_color_reversed",
            "segmentation": "segmentation",
        },
        "test_color_split": {
            "image": "image_color_split",
            "segmentation": "segmentation",
            "texture_segmentation": "segmentation_split",
        },
    }

    def __init__(
        self, subset: str, image_size: int, seed: int = 0, margin: float = 0.01
    ):
        """Initialize the dataset.

        Generates and caches all subsets of the dataset if not done already.

        Args:
            subset: The name of the subset to load, as returned by `subsets()`.
            image_size: The side length of the square images.
            seed: Random seed for generating the stimuli.
            margin: Minimum distance between the figure and the image border, as a
                fraction of the image size. Guarantees that the figure is surrounded.
        """
        super().__init__(subset, image_size=image_size, seed=seed, margin=margin)

    @classmethod
    def prepare_data(cls, image_size: int, seed: int = 0, margin: float = 0.01) -> Path:
        """Generate and cache all subsets of the dataset, if not done already.

        Args:
            image_size: The side length of the square images.
            seed: Random seed for generating the stimuli.
            margin: Minimum distance between the figure and the image border, as a
                fraction of the image size. Guarantees that the figure is surrounded.

        Returns:
            The path of the cached dataset.
        """
        return cls._prepare({
            "name": cls.name,
            "version": cls.version,
            "seed": seed,
            "num_samples": cls.num_samples,
            "image_size": image_size,
            "margin": margin,
        })

    @classmethod
    def _before_generate(cls, parameters: dict[str, Any], seed: int) -> dict[str, Any]:
        """Load the DTD textures."""
        return {"textures": load_textures("dtd", seed)}

    @classmethod
    def _generate_sample(
        cls,
        subset: str,
        seed: int,
        parameters: dict[str, Any],
        resources: dict[str, Any],
    ) -> dict[str, np.ndarray]:
        """Generate a single figure-ground surroundedness sample."""
        rng = np.random.default_rng(seed=seed)
        shape_seed, texture_seed = rng.integers(0, 2**32, size=2)
        shape_rng = np.random.default_rng(seed=shape_seed)
        texture_rng = np.random.default_rng(seed=texture_seed)
        split_seed = rng.integers(0, 2**32, size=1)
        split_rng = np.random.default_rng(seed=split_seed)

        # Sample shape area and center coverage such that both are uninformative about
        # which region is foreground: There's a 50% chance of covering the center. If
        # the center is covered, the shape is larger than the background are and vice
        # versa.
        covers_center = bool(shape_rng.random() < 0.5)
        low, high = (
            (0.50, 0.60) if covers_center else (0.08, 0.25)
        )
        area = shape_rng.uniform(low, high)

        segmentation = random_idsprite(
            parameters["image_size"],
            rng=shape_rng,
            area=area,
            covers_center=covers_center,
            center_radius=0.02,
            margin=parameters["margin"],
        )
        segmentation = (segmentation > 0).astype(np.uint8)
        textures = resources["textures"][subset]

        if subset == "test":
            # For the test set, we consider all colorization and texturization variants
            # for each example.
            image = texturize(segmentation, textures, rng=texture_rng)
            sample = {"image": image, "segmentation": segmentation}

            # Reinitialize the texture RNG, so that we sample the same textures for the
            # reversed image.
            texture_rng = np.random.default_rng(seed=texture_seed)
            image_reversed = texturize(1 - segmentation, textures, rng=texture_rng)
            sample["image_reversed"] = image_reversed

            # Split the foreground into two sub-regions, each with a different texture,
            # while keeping the segmentation label unchanged (single foreground region).
            texture_rng = np.random.default_rng(seed=texture_seed)
            split_region_map = split_figure(
                segmentation, split_rng, min_region_size=0.25
            )
            image_split = texturize(split_region_map, textures, rng=texture_rng)
            sample["image_split"] = image_split
            sample["segmentation_split"] = split_region_map

            # The color variants reuse the texture seed, so a region keeps its
            # color across the variants just like it keeps its texture.
            color_rng = np.random.default_rng(seed=texture_seed)
            sample["image_color"] = colorize(segmentation, rng=color_rng)

            color_rng = np.random.default_rng(seed=texture_seed)
            sample["image_color_reversed"] = colorize(1 - segmentation, rng=color_rng)

            color_rng = np.random.default_rng(seed=texture_seed)
            sample["image_color_split"] = colorize(split_region_map, rng=color_rng)

        else:
            # For the training and validation set, we randomly select a colorization or
            # texturization variant.
            texture_segmentation = segmentation
            if rng.random() < 1/3:
                texture_segmentation = split_figure(
                    segmentation, split_rng, min_region_size=0.25
                )
            if rng.random() < 0.5:
                image = texturize(texture_segmentation, textures, rng=texture_rng)
            else:
                image = colorize(texture_segmentation, rng=texture_rng)

            sample = {"image": image, "segmentation": segmentation}

        return sample
