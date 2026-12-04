"""Datasets."""

from .figure_ground_convexity import FigureGroundConvexityDataset
from .figure_ground_parallelism import FigureGroundParallelismDataset
from .figure_ground_surroundedness import FigureGroundSurroundednessDataset
from .figure_ground_symmetry import FigureGroundSymmetryDataset
from .msra10k import MSRA10KDataset, PrecomputedMSRA10KDataset
from .msra10k_texturized import TexturizedMSRA10KDataset

__all__ = [
    "FigureGroundConvexityDataset",
    "FigureGroundParallelismDataset",
    "FigureGroundSurroundednessDataset",
    "FigureGroundSymmetryDataset",
    "MSRA10KDataset",
    "PrecomputedMSRA10KDataset",
    "TexturizedMSRA10KDataset",
]
