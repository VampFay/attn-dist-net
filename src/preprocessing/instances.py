from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects


def merge_instance_channels(mask: np.ndarray) -> np.ndarray:
    """Convert PanNuke's five class-specific ID channels to one global instance map."""
    if mask.ndim != 3 or mask.shape[-1] < 5:
        raise ValueError("PanNuke masks must have shape [H, W, >=5]")
    output = np.zeros(mask.shape[:2], dtype=np.uint16)
    next_id = 1
    for channel_index in range(5):
        channel = mask[..., channel_index]
        occupied = channel > 0
        if np.any(occupied & (output > 0)):
            raise ValueError("PanNuke class channels overlap within a patch")
        for source_id in np.unique(channel[occupied]):
            if next_id > np.iinfo(np.uint16).max:
                raise OverflowError("Patch contains too many nuclei for uint16 instance IDs")
            output[channel == source_id] = next_id
            next_id += 1
    return output


def instance_distance_map(instance_mask: np.ndarray) -> np.ndarray:
    if instance_mask.ndim != 2:
        raise ValueError("Instance masks must have shape [H, W]")
    output = np.zeros(instance_mask.shape, dtype=np.float32)
    slices = find_objects(instance_mask)
    for instance_id, bbox in enumerate(slices, start=1):
        if bbox is None:
            continue
        y_slice, x_slice = bbox
        submask = instance_mask[y_slice, x_slice] == instance_id
        padded = np.pad(submask, pad_width=1, mode="constant", constant_values=False)
        distance = distance_transform_edt(padded)[1:-1, 1:-1]
        maximum = float(distance.max())
        if maximum > 0:
            region = output[y_slice, x_slice]
            output[y_slice, x_slice] = np.maximum(region, (distance / maximum).astype(np.float32))
    return output


def instance_hv_map(instance_mask: np.ndarray) -> np.ndarray:
    """Compute HoVer-Net normalized [-1, 1] horizontal and vertical maps ([2, H, W])."""
    if instance_mask.ndim != 2:
        raise ValueError("Instance masks must have shape [H, W]")
    height, width = instance_mask.shape
    hv = np.zeros((2, height, width), dtype=np.float32)
    slices = find_objects(instance_mask)
    for instance_id, bbox in enumerate(slices, start=1):
        if bbox is None:
            continue
        y_slice, x_slice = bbox
        submask = instance_mask[y_slice, x_slice] == instance_id
        ys, xs = np.nonzero(submask)
        if not ys.size:
            continue
        y_center = float(ys.mean())
        x_center = float(xs.mean())
        dx = xs.astype(np.float32) - x_center
        dy = ys.astype(np.float32) - y_center
        dx_max = float(np.max(np.abs(dx)))
        dy_max = float(np.max(np.abs(dy)))
        if dx_max > 0:
            dx = dx / dx_max
        if dy_max > 0:
            dy = dy / dy_max
        hv[0, y_slice, x_slice][submask] = dx
        hv[1, y_slice, x_slice][submask] = dy
    return hv
