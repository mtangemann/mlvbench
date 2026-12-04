"""Dataset base classes."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from torch.utils.data import Dataset

from mlvbench.cache import (
    PrecomputedDataset,
    create_cached_resource,
    finalize_cached_resource,
    get_cached_resource,
    precompute_dataset,
)


class ProceduralDataset(PrecomputedDataset, ABC):
    """Base class for datasets that generate stimuli procedurally.

    The stimuli for all subsets are generated once by [`prepare_data`][] and cached.
    Constructing a dataset prepares the data if necessary and loads the requested
    subset into memory.
    """

    name: ClassVar[str]
    version: ClassVar[str]

    num_samples: ClassVar[dict[str, int]] = {
        "train": 10000,
        "val": 1000,
        "test": 1000,
    }

    # All test subsets are views onto the same generated test split and differ only in
    # the image variant they read. Maps the subset name to the features to load.
    _TEST_FEATURES: ClassVar[dict[str, dict[str, str]]] = {
        "test": {"image": "image", "segmentation": "segmentation"},
    }

    def __init__(self, subset: str, **kwargs: Any):
        """Prepare the data if necessary and load the requested subset.

        Args:
            subset: The name of the subset to load, as returned by [`subsets`][].
            **kwargs: Arguments passed to `prepare_data`.
        """
        if subset not in self.subsets():
            raise ValueError(f"Unknown subset: {subset}")

        self.subset = subset
        path = type(self).prepare_data(**kwargs)

        if subset in ("train", "val"):
            super().__init__(path / subset, mmap=False)
        else:
            super().__init__(
                path / "test", features=self._TEST_FEATURES[subset], mmap=False
            )

    @classmethod
    def subsets(cls) -> list[str]:
        """Return the names of all available subsets."""
        return ["train", "val", *cls._TEST_FEATURES]

    @classmethod
    @abstractmethod
    def prepare_data(cls, *args: Any, **kwargs: Any) -> Path:
        """Generate and cache all subsets of the dataset, if not done already.

        Returns:
            The path of the cached dataset.
        """

    @classmethod
    def _prepare(
        cls,
        parameters: dict[str, Any],
        resources: dict[str, Any] | None = None,
    ) -> Path:
        """Generate and cache the dataset subsets.

        Args:
            parameters: The configuration parameters used for caching the dataset.
                Previously generated data will be reused if the same parameters are
                used. The following keys are required:

                - "name": The name of the dataset.
                - "version": The version of the dataset.
                - "seed": The seed used to generate the dataset.
                - "num_samples": A dictionary of the number of samples to generate for
                    each subset. The keys must be "train", "val", and "test".

                All parameters are passed to the generation hooks.
            resources: Optional resources passed to the generation hooks, in addition
                to those returned by [`_before_generate`][].

        Returns:
            The path of the cached dataset.
        """
        parameters = dict(parameters)
        name = parameters.pop("name")
        version = parameters.pop("version")
        seed = parameters["seed"]
        num_samples = parameters["num_samples"]

        if set(num_samples.keys()) != {"train", "val", "test"}:
            raise ValueError(
                "num_samples must contain the keys 'train', 'val', and 'test'."
            )

        path = get_cached_resource(name, version, parameters)

        if path is not None:
            return path

        path = create_cached_resource(name, version, parameters)

        # We generate the preparation seed before generating the samples, such that the
        # preperation seed doesn't change when the number of samples change.
        rng = np.random.default_rng(seed=seed)
        before_generate_seed = rng.integers(0, 2**32).item()
        sample_seeds = cls._generate_sample_seeds(num_samples, rng)

        resources = {
            **(resources or {}),
            **cls._before_generate(parameters, before_generate_seed),
        }

        for subset, subset_sample_seeds in sample_seeds.items():
            cls._generate_subset(
                subset, subset_sample_seeds, path, parameters, resources
            )

        return finalize_cached_resource(path)

    @staticmethod
    def _generate_sample_seeds(
        num_samples: dict[str, int],
        rng: np.random.Generator,
    ) -> dict[str, list[int]]:
        """Generate the sample seeds."""
        subsets = num_samples.keys()
        subset_rngs = rng.spawn(len(subsets))
        return {
            subset: subset_rng.integers(0, 2**32, size=num_samples[subset])
            for subset, subset_rng in zip(subsets, subset_rngs, strict=True)
        }

    @classmethod
    def _before_generate(cls, parameters: dict[str, Any], seed: int) -> dict[str, Any]:
        """Set up resources before generating the samples.

        Args:
            parameters: The dataset parameters (without name and version).
            seed: The seed for setting up the resources.

        Returns:
            Resources passed to [`_generate_subset`][] and [`_generate_sample`][].
        """
        return {}

    @classmethod
    def _generate_subset(
        cls,
        subset: str,
        sample_seeds: list[int],
        path: Path,
        parameters: dict[str, Any],
        resources: dict[str, Any],
    ) -> None:
        """Generate the samples for the given subset."""
        generate_sample = cls._generate_sample

        class _Subset(Dataset):
            def __init__(self, sample_seeds: list[int]):
                self.sample_seeds = sample_seeds

            def __len__(self):
                return len(self.sample_seeds)

            def __getitem__(self, index: int) -> dict[str, np.ndarray]:
                seed = self.sample_seeds[index]
                sample = generate_sample(subset, seed, parameters, resources)
                sample["__key__"] = str(index)
                return sample

        dataset = _Subset(sample_seeds)
        precompute_dataset(dataset, path / subset)

    @classmethod
    @abstractmethod
    def _generate_sample(
        cls,
        subset: str,
        seed: int,
        parameters: dict[str, Any],
        resources: dict[str, Any],
    ) -> dict[str, np.ndarray]:
        """Generate a sample for the given subset."""
