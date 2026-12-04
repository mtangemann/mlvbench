"""MSRA-10K dataset."""

import logging
import zipfile
from pathlib import Path

import PIL.Image
import torch
from torch.utils.data import Dataset, Subset, random_split
from torchvision.transforms import Compose

from mlvbench.cache import (
    PrecomputedDataset,
    create_cached_resource,
    finalize_cached_resource,
    get_cached_resource,
    precompute_dataset,
)
from mlvbench.download import download
from mlvbench.stimuli.transforms import (
    BinarizeSegmentation,
    CenterCrop,
    Resize,
    ToNumpy,
    ToTensor,
)

LOGGER = logging.getLogger(__name__)


_MSRA10K_URL = "http://mftp.mmcheng.net/Data/MSRA10K_Imgs_GT.zip"


class MSRA10KDataset(Subset):
    """The MSRA-10K dataset, loaded on the fly from the downloaded archive.

    The images are split randomly into train (80%), val (10%) and test (10%) subsets.
    """

    def __init__(
        self,
        subset: str,
        image_size: int,
        seed: int = 0,
        to_numpy: bool = False,
    ) -> None:
        """Initialize the dataset.

        Downloads the dataset if not done already.

        Args:
            subset: The name of the subset to load, as returned by `subsets()`.
            image_size: The side length of the square images.
            seed: Seed used for splitting the dataset into train, val, and test subsets.
            to_numpy: Whether to convert the tensors to numpy arrays.
        """
        if subset not in self.subsets():
            raise ValueError(f"Unknown subset: {subset}")

        self.subset = subset
        path = self.prepare_data()

        transforms = [
            ToTensor(),
            BinarizeSegmentation(),
            CenterCrop(),
            Resize(image_size),
        ]
        if to_numpy:
            transforms.append(ToNumpy())
        dataset = _MSRA10KArchive(path, transform=Compose(transforms))
        generator = torch.Generator().manual_seed(seed)
        splits = random_split(dataset, [0.8, 0.1, 0.1], generator=generator)
        split = dict(zip(self.subsets(), splits, strict=True))[subset]

        super().__init__(dataset, split.indices)

    @classmethod
    def subsets(cls) -> list[str]:
        """Return the names of all available subsets."""
        return ["train", "val", "test"]

    @classmethod
    def prepare_data(cls) -> Path:
        """Download the dataset, if not done already.

        Returns:
            The path of the downloaded archive.
        """
        return download(_MSRA10K_URL)


class PrecomputedMSRA10KDataset(PrecomputedDataset):
    """The MSRA-10K dataset, precomputed for a given image size.

    The subsets are identical to those of [`MSRA10KDataset`][].
    """

    name = "msra10k"
    version = "2.0.1"

    def __init__(self, subset: str, image_size: int, seed: int = 0) -> None:
        """Initialize the dataset.

        Precomputes and caches all subsets of the dataset if not done already.

        Args:
            subset: The name of the subset to load, as returned by `subsets()`.
            image_size: The side length of the square images.
            seed: Seed used for splitting the dataset into train, val, and test subsets.
        """
        if subset not in self.subsets():
            raise ValueError(f"Unknown subset: {subset}")

        self.subset = subset
        path = self.prepare_data(image_size=image_size, seed=seed)
        super().__init__(path / subset, mmap=False)

    @classmethod
    def subsets(cls) -> list[str]:
        """Return the names of all available subsets."""
        return ["train", "val", "test"]

    @classmethod
    def prepare_data(cls, image_size: int, seed: int = 0) -> Path:
        """Precompute and cache all subsets of the dataset, if not done already.

        Args:
            image_size: The side length of the square images.
            seed: Seed used for splitting the dataset into train, val, and test subsets.

        Returns:
            The path of the cached dataset.
        """
        parameters = {
            "seed": seed,
            "image_size": image_size,
        }

        path = get_cached_resource(cls.name, cls.version, parameters)
        if path is not None:
            return path

        path = create_cached_resource(cls.name, cls.version, parameters)

        for subset in MSRA10KDataset.subsets():
            dataset = MSRA10KDataset(subset, image_size, seed, to_numpy=True)
            precompute_dataset(dataset, path / subset)

        return finalize_cached_resource(path)


class _MSRA10KArchive(Dataset):
    """Reads the images and masks from the MSRA-10K archive."""

    def __init__(self, path: Path, transform: callable = None):
        """Initialize the dataset.

        Args:
            path: Path to the dataset zip archive.
            transform: Optional transform applied to each sample dict.
        """
        self.path = path
        self.transform = transform
        self.archive = zipfile.ZipFile(path)
        self.image_paths = sorted(
            entry for entry in self.archive.namelist() if entry.endswith(".jpg")
        )

    def __del__(self) -> None:
        """Close the archive."""
        self.archive.close()

    def __len__(self) -> int:
        """Return the number of images in the dataset."""
        return len(self.image_paths)

    def __getitem__(self, index: int) -> dict:
        """Return the image and mask at the given index.

        Returns:
            A dictionary with keys "__key__" (image file stem), "image" (RGB PIL Image)
                and "segmentation" (PIL Image). If a transform is set, it is applied to
                the sample.
        """
        image_path = self.image_paths[index]
        mask_path = image_path[:-4] + ".png"

        with self.archive.open(image_path) as f:
            image = PIL.Image.open(f).convert("RGB")
            image.load()
        with self.archive.open(mask_path) as f:
            segmentation = PIL.Image.open(f).convert("L")
            segmentation.load()

        sample = {
            "__key__": Path(image_path).stem,
            "image": image,
            "segmentation": segmentation,
        }

        if self.transform is not None:
            sample = self.transform(sample)

        return sample
