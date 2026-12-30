from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.config import Config
from src.models.factory import is_hover_model_name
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


def _tissue_sample_weights(
    tissues: np.ndarray,
    train_ids: np.ndarray,
    type_maps: np.ndarray | None = None,
    num_classes: int = 5,
) -> list[float]:
    train_tissues = tissues[train_ids].astype(np.int64)
    counts = np.bincount(train_tissues)
    inv_sqrt = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1)), 0.0)
    raw_weights = inv_sqrt[train_tissues]
    if type_maps is not None and num_classes >= 2:
        # Boost patches containing rare foreground nuclei classes (e.g., Dead=4, Epithelial=5)
        patch_presence = np.zeros((len(train_ids), num_classes), dtype=bool)
        for pos, sample_idx in enumerate(train_ids):
            present_ids = np.unique(type_maps[int(sample_idx)])
            for cid in present_ids:
                if 1 <= int(cid) <= num_classes:
                    patch_presence[pos, int(cid) - 1] = True
        class_patch_counts = patch_presence.sum(axis=0)
        class_inv = np.where(
            class_patch_counts > 0,
            1.0 / np.sqrt(np.maximum(class_patch_counts, 1)),
            0.0,
        )
        max_class_weight = np.where(
            patch_presence.any(axis=1),
            (patch_presence * class_inv[None, :]).max(axis=1),
            float(np.median(class_inv[class_inv > 0])) if np.any(class_inv > 0) else 1.0,
        )
        raw_weights = raw_weights * np.maximum(max_class_weight, 1e-6)
    median = float(np.median(raw_weights)) if raw_weights.size else 1.0
    if median > 0:
        raw_weights = np.minimum(raw_weights, 5.0 * median)
    return [float(value) for value in raw_weights]


def compute_type_class_weights(
    type_path: Path | str, train_ids: np.ndarray, num_classes: int = 6
) -> tuple[float, ...]:
    instance_types = np.load(type_path, mmap_mode="r")
    counts = np.zeros(num_classes, dtype=np.float64)
    for idx in train_ids:
        vals, cnts = np.unique(instance_types[int(idx)], return_counts=True)
        for v, c in zip(vals, cnts, strict=True):
            v_int = int(v)
            if 0 <= v_int < num_classes:
                counts[v_int] += float(c)
    fg_counts = np.maximum(counts[1:], 1.0)
    inv_sqrt = 1.0 / np.sqrt(fg_counts)
    med = float(np.median(inv_sqrt)) if inv_sqrt.size else 1.0
    fg_weights = np.clip(inv_sqrt / max(med, 1e-8), 0.75, 6.0)
    return tuple([0.5] + [round(float(w), 4) for w in fg_weights])


def build_dataloaders(config: Config) -> DataLoaders:
    image_path = config.data_dir / "images.npy"
    instance_path = config.data_dir / "instances.npy"
    distance_path = config.data_dir / "distances.npy"
    type_path = config.data_dir / "instance_types.npy"
    tissues_path = config.data_dir / "tissues.npy"
    hv_path = config.data_dir / "hv_maps.npy"
    folds = np.load(config.data_dir / "folds.npy", mmap_mode="r")
    probe = PanNukeDataset(image_path, instance_path, distance_path)
    if len(folds) != len(probe):
        raise ValueError("Fold labels must contain one value per sample")
    train_ids, val_ids, test_ids = official_fold_split(
        folds, config.train_fold, config.validation_fold, config.test_fold
    )
    include_hv = is_hover_model_name(config.model_name)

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
            tissues_path=tissues_path if tissues_path.is_file() else None,
            hv_path=hv_path if (not training and hv_path.is_file()) else None,
            include_hv=include_hv,
            pathology_aug=config.pathology_aug,
        )

    generator = torch.Generator().manual_seed(config.seed)
    sampler: WeightedRandomSampler | None = None
    if config.weighted_sampling and tissues_path.is_file():
        tissues = np.load(tissues_path, mmap_mode="r")
        type_maps = np.load(type_path, mmap_mode="r") if type_path.is_file() else None
        weights = _tissue_sample_weights(
            tissues, train_ids, type_maps=type_maps, num_classes=config.num_classes
        )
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
