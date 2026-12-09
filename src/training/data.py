from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.config import Config
from src.preprocessing.dataset import PanNukeDataset
from src.preprocessing.transforms import pathology_training_transforms, training_transforms


@dataclass(frozen=True)
class DataLoaders:
    train: DataLoader
    validation: DataLoader
    test: DataLoader
    generator: torch.Generator | None = None


def official_fold_split(
    folds: np.ndarray, train_fold: int, validation_fold: int, test_fold: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected = (train_fold, validation_fold, test_fold)
    if sorted(selected) != [1, 2, 3]:
        raise ValueError("Train, validation, and test folds must be a permutation of 1, 2, 3")
    if folds.ndim != 1 or not np.all(np.isin(folds, [1, 2, 3])):
        raise ValueError("Fold labels must be a one-dimensional array containing only 1, 2, and 3")
    split = tuple(np.asarray(np.flatnonzero(folds == fold), dtype=np.int64) for fold in selected)
    if any(len(indices) == 0 for indices in split):
        raise ValueError("Every configured PanNuke fold must contain at least one sample")
    return split[0], split[1], split[2]


def _tissue_sample_weights(tissues: np.ndarray, train_ids: np.ndarray) -> list[float]:
    train_tissues = tissues[train_ids].astype(np.int64)
    counts = np.bincount(train_tissues)
    inv_sqrt = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1)), 0.0)
    raw_weights = inv_sqrt[train_tissues]
    median = float(np.median(raw_weights)) if raw_weights.size else 1.0
    if median > 0:
        raw_weights = np.minimum(raw_weights, 5.0 * median)
    return [float(value) for value in raw_weights]


def build_dataloaders(config: Config) -> DataLoaders:
    image_path = config.data_dir / "images.npy"
    instance_path = config.data_dir / "instances.npy"
    distance_path = config.data_dir / "distances.npy"
    type_path = config.data_dir / "instance_types.npy"
    tissues_path = config.data_dir / "tissues.npy"
    folds = np.load(config.data_dir / "folds.npy", mmap_mode="r")
    probe = PanNukeDataset(image_path, instance_path, distance_path)
    if len(folds) != len(probe):
        raise ValueError("Fold labels must contain one value per sample")
    train_ids, val_ids, test_ids = official_fold_split(
        folds, config.train_fold, config.validation_fold, config.test_fold
    )
    include_hv = config.model_name == "hover-attn-dist"

    def dataset(indices: np.ndarray, training: bool) -> PanNukeDataset:
        train_transform = (
            pathology_training_transforms() if config.pathology_aug else training_transforms()
        )
        return PanNukeDataset(
            image_path,
            instance_path,
            distance_path,
            transforms=train_transform if training else None,
            stain_aug=training,
            indices=indices.tolist(),
            type_path=type_path if type_path.is_file() else None,
            include_hv=include_hv,
            pathology_aug=config.pathology_aug,
        )

    generator = torch.Generator().manual_seed(config.seed)
    sampler: WeightedRandomSampler | None = None
    if config.weighted_sampling and tissues_path.is_file():
        tissues = np.load(tissues_path, mmap_mode="r")
        weights = _tissue_sample_weights(tissues, train_ids)
        sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=len(train_ids),
            replacement=True,
            generator=generator,
        )
    persistent = config.num_workers > 0
    return DataLoaders(
        train=DataLoader(
            dataset(train_ids, True),
            batch_size=config.batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            generator=generator if sampler is None else None,
            num_workers=config.num_workers,
            pin_memory=config.device.type == "cuda",
            persistent_workers=persistent,
        ),
        validation=DataLoader(
            dataset(val_ids, False),
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=config.device.type == "cuda",
            persistent_workers=persistent,
        ),
        test=DataLoader(
            dataset(test_ids, False),
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=config.device.type == "cuda",
            persistent_workers=persistent,
        ),
        generator=generator,
    )
