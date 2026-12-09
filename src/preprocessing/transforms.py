import albumentations as A
import numpy as np

# Ruifrok-Johnston H&E+DAB optical density stain matrix (rows: H, E, DAB).
_RGB_TO_HED = np.linalg.inv(
    np.array(
        [
            [0.650, 0.704, 0.286],
            [0.072, 0.990, 0.105],
            [0.268, 0.570, 0.776],
        ],
        dtype=np.float32,
    )
)
_HED_TO_RGB = np.array(
    [
        [0.650, 0.704, 0.286],
        [0.072, 0.990, 0.105],
        [0.268, 0.570, 0.776],
    ],
    dtype=np.float32,
)


def hed_stain_jitter(
    image: np.ndarray,
    rng: np.random.Generator | None = None,
    alpha_range: float = 0.08,
    beta_range: float = 0.04,
) -> np.ndarray:
    """Perturb Hematoxylin and Eosin stain concentrations in optical-density space."""
    generator = rng or np.random.default_rng()
    rgb = np.clip(image.astype(np.float32) / 255.0, 1.0 / 255.0, 1.0)
    od = -np.log(rgb)
    hed = od @ _RGB_TO_HED
    alphas = generator.uniform(1.0 - alpha_range, 1.0 + alpha_range, size=(1, 1, 3)).astype(
        np.float32
    )
    betas = generator.uniform(-beta_range, beta_range, size=(1, 1, 3)).astype(np.float32)
    hed = hed * alphas + betas
    perturbed_od = np.maximum(hed @ _HED_TO_RGB, 0.0)
    restored = np.exp(-perturbed_od) * 255.0
    return np.asarray(np.clip(restored, 0.0, 255.0), dtype=np.uint8)


def training_transforms() -> A.Compose:
    return A.Compose(
        [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5)],
        additional_targets={"distance": "mask", "instances": "mask", "type_map": "mask"},
    )


def pathology_training_transforms() -> A.Compose:
    """Pathology-safe geometric + scanner augmentations preserving instance boundaries."""
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(
                scale=(0.85, 1.15),
                rotate=(-15, 15),
                translate_percent=(-0.05, 0.05),
                p=0.5,
            ),
            A.ElasticTransform(alpha=25.0, sigma=6.0, p=0.25),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            A.GaussNoise(std_range=(0.01, 0.04), p=0.2),
        ],
        additional_targets={"distance": "mask", "instances": "mask", "type_map": "mask"},
    )
