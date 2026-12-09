from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class BinaryMetrics:
    dice: float
    iou: float
    precision: float
    recall: float


@dataclass(frozen=True)
class InstanceMetrics:
    aji: float
    aji_plus: float
    pq: float
    detection_f1: float
    segmentation_quality: float
    recognition_quality: float


@dataclass(frozen=True)
class ClinicalInstanceMetrics:
    aji: float
    aji_plus: float
    pq: float
    segmentation_quality: float
    recognition_quality: float
    true_positive: int
    false_positive: int
    false_negative: int
    detection_precision: float
    detection_recall: float
    detection_f1: float
    reference_count: int
    predicted_count: int
    signed_count_error: int
    absolute_count_error: int
    relative_count_error: float | None
    object_false_positive_rate: float
    object_false_negative_rate: float


@dataclass(frozen=True)
class ObjectMatch:
    truth_id: int | None
    prediction_id: int | None
    intersection: int
    union: int
    iou: float
    status: str


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    true = np.asarray(y_true, dtype=bool)
    pred = np.asarray(y_pred, dtype=bool)
    intersection = np.logical_and(true, pred).sum()
    true_count, pred_count = true.sum(), pred.sum()
    union = np.logical_or(true, pred).sum()
    both_empty = true_count == 0 and pred_count == 0
    metrics = BinaryMetrics(
        dice=1.0 if both_empty else float(2 * intersection / max(true_count + pred_count, 1)),
        iou=1.0 if both_empty else float(intersection / max(union, 1)),
        precision=1.0
        if pred_count == 0 and true_count == 0
        else float(intersection / max(pred_count, 1)),
        recall=1.0
        if true_count == 0 and pred_count == 0
        else float(intersection / max(true_count, 1)),
    )
    return {
        "Dice": metrics.dice,
        "IoU": metrics.iou,
        "Precision": metrics.precision,
        "Recall": metrics.recall,
    }


def _foreground_ids_and_areas(array: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = array.ravel()
    if not flat.size:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    maximum = int(flat.max())
    if maximum == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    if maximum <= 1_000_000:
        counts = np.bincount(flat)
        ids = np.flatnonzero(counts[1:]) + 1
        return ids.astype(np.int64), counts[ids].astype(np.float64)
    unique_ids, counts = np.unique(flat, return_counts=True)
    foreground = unique_ids > 0
    return unique_ids[foreground].astype(np.int64), counts[foreground].astype(np.float64)


def _overlap_table_with_ids(
    gt_instances: np.ndarray, pred_instances: np.ndarray
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int], list[int]
]:
    truth = np.asarray(gt_instances)
    prediction = np.asarray(pred_instances)
    if truth.ndim != 2 or prediction.ndim != 2 or truth.shape != prediction.shape:
        raise ValueError("Instance maps must be two-dimensional arrays with identical shapes")
    if np.any(truth < 0) or np.any(prediction < 0):
        raise ValueError("Instance labels must be non-negative")

    true_ids, foreground_true_areas = _foreground_ids_and_areas(truth)
    pred_ids, foreground_pred_areas = _foreground_ids_and_areas(prediction)
    num_true = len(true_ids)
    num_pred = len(pred_ids)
    if num_true == 0 or num_pred == 0:
        empty_matrix = np.zeros((num_true, num_pred), dtype=np.float64)
        unions = np.zeros((num_true, num_pred), dtype=np.float64)
        return (
            empty_matrix,
            unions,
            foreground_true_areas,
            foreground_pred_areas,
            empty_matrix.copy(),
            [int(value) for value in true_ids],
            [int(value) for value in pred_ids],
        )

    truth_flat = truth.ravel()
    pred_flat = prediction.ravel()
    fg_mask = (truth_flat > 0) & (pred_flat > 0)
    if not np.any(fg_mask):
        foreground_intersections = np.zeros((num_true, num_pred), dtype=np.float64)
    else:
        gt_indices = np.searchsorted(true_ids, truth_flat[fg_mask])
        pred_indices = np.searchsorted(pred_ids, pred_flat[fg_mask])
        pair_indices = gt_indices * num_pred + pred_indices
        foreground_intersections = (
            np.bincount(pair_indices, minlength=num_true * num_pred)
            .reshape(num_true, num_pred)
            .astype(np.float64)
        )

    unions = (
        foreground_true_areas[:, None]
        + foreground_pred_areas[None, :]
        - foreground_intersections
    )
    iou = np.divide(
        foreground_intersections,
        unions,
        out=np.zeros_like(foreground_intersections),
        where=unions > 0,
    )
    return (
        foreground_intersections,
        unions,
        foreground_true_areas,
        foreground_pred_areas,
        iou,
        [int(value) for value in true_ids],
        [int(value) for value in pred_ids],
    )


def _overlap_table(
    gt_instances: np.ndarray, pred_instances: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    overlaps = _overlap_table_with_ids(gt_instances, pred_instances)
    return overlaps[:5]


def _aji_from_overlaps(
    intersections: np.ndarray,
    unions: np.ndarray,
    true_areas: np.ndarray,
    pred_areas: np.ndarray,
    iou: np.ndarray,
) -> float:
    if not len(true_areas) and not len(pred_areas):
        return 1.0
    if not len(true_areas) or not len(pred_areas):
        return 0.0

    intersection_sum = 0.0
    union_sum = 0.0
    matched_columns: set[int] = set()
    for row in range(len(true_areas)):
        column = int(np.argmax(iou[row]))
        if intersections[row, column] == 0:
            union_sum += true_areas[row]
            continue
        intersection_sum += intersections[row, column]
        union_sum += unions[row, column]
        matched_columns.add(column)
    union_sum += sum(area for index, area in enumerate(pred_areas) if index not in matched_columns)
    return float(intersection_sum / union_sum) if union_sum else 1.0


def _aji_plus_from_overlaps(
    intersections: np.ndarray,
    unions: np.ndarray,
    true_areas: np.ndarray,
    pred_areas: np.ndarray,
    iou: np.ndarray,
) -> float:
    if not len(true_areas) and not len(pred_areas):
        return 1.0
    if not len(true_areas) or not len(pred_areas):
        return 0.0
    rows, columns = linear_sum_assignment(-iou)
    matched = [
        (row, column) for row, column in zip(rows, columns, strict=True) if iou[row, column]
    ]
    matched_rows = {row for row, _ in matched}
    matched_columns = {column for _, column in matched}
    intersection_sum = sum(intersections[row, column] for row, column in matched)
    union_sum = sum(unions[row, column] for row, column in matched)
    union_sum += sum(area for index, area in enumerate(true_areas) if index not in matched_rows)
    union_sum += sum(area for index, area in enumerate(pred_areas) if index not in matched_columns)
    return float(intersection_sum / union_sum) if union_sum else 1.0


def calculate_aji(gt_instances: np.ndarray, pred_instances: np.ndarray) -> float:
    overlaps = _overlap_table(gt_instances, pred_instances)
    return _aji_from_overlaps(*overlaps)


def calculate_aji_plus(gt_instances: np.ndarray, pred_instances: np.ndarray) -> float:
    overlaps = _overlap_table(gt_instances, pred_instances)
    return _aji_plus_from_overlaps(*overlaps)


def _match_instances(iou: np.ndarray, match_iou: float) -> list[tuple[int, int]]:
    """Return optimal one-to-one matches strictly exceeding ``match_iou``."""
    if not iou.size:
        return []
    eligible = iou > match_iou
    if not np.any(eligible):
        return []
    if (
        match_iou >= 0.5
        and bool(np.all(eligible.sum(axis=1) <= 1))
        and bool(np.all(eligible.sum(axis=0) <= 1))
    ):
        return [(int(row), int(column)) for row, column in np.argwhere(eligible)]
    eligible_iou = np.where(eligible, iou, 0.0)
    rows, columns = linear_sum_assignment(-eligible_iou)
    return [
        (int(row), int(column))
        for row, column in zip(rows, columns, strict=True)
        if iou[row, column] > match_iou
    ]


def calculate_instance_metrics(
    gt_instances: np.ndarray, pred_instances: np.ndarray, match_iou: float = 0.5
) -> InstanceMetrics:
    if not 0 < match_iou <= 1:
        raise ValueError("match_iou must be in the interval (0, 1]")
    intersections, unions, true_areas, pred_areas, iou = _overlap_table(
        gt_instances, pred_instances
    )
    if not len(true_areas) and not len(pred_areas):
        return InstanceMetrics(1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    accepted = _match_instances(iou, match_iou)
    matched_ious = [float(iou[row, column]) for row, column in accepted]
    true_positive = len(matched_ious)
    false_positive = len(pred_areas) - true_positive
    false_negative = len(true_areas) - true_positive
    denominator = true_positive + 0.5 * false_positive + 0.5 * false_negative
    recognition_quality = true_positive / denominator if denominator else 1.0
    segmentation_quality = float(np.mean(matched_ious)) if matched_ious else 0.0
    detection_denominator = 2 * true_positive + false_positive + false_negative
    detection_f1 = 2 * true_positive / detection_denominator if detection_denominator else 1.0
    return InstanceMetrics(
        aji=_aji_from_overlaps(intersections, unions, true_areas, pred_areas, iou),
        aji_plus=_aji_plus_from_overlaps(intersections, unions, true_areas, pred_areas, iou),
        pq=segmentation_quality * recognition_quality,
        detection_f1=detection_f1,
        segmentation_quality=segmentation_quality,
        recognition_quality=recognition_quality,
    )


def calculate_clinical_instance_metrics(
    gt_instances: np.ndarray,
    pred_instances: np.ndarray,
    match_iou: float = 0.5,
) -> tuple[ClinicalInstanceMetrics, list[ObjectMatch]]:
    """Return auditable object-level metrics and one row for every TP, FP, and FN.

    Matching follows the controlled strict ``IoU > match_iou`` rule. Assignments that do not
    exceed the threshold produce one false-negative and one false-positive rather than a match.
    """
    if not 0 < match_iou <= 1:
        raise ValueError("match_iou must be in the interval (0, 1]")
    truth = np.asarray(gt_instances)
    prediction = np.asarray(pred_instances)
    intersections, unions, true_areas, pred_areas, iou, true_ids, pred_ids = (
        _overlap_table_with_ids(truth, prediction)
    )
    accepted = _match_instances(iou, match_iou)
    accepted_rows = {row for row, _ in accepted}
    accepted_columns = {column for _, column in accepted}
    matches = [
        ObjectMatch(
            truth_id=true_ids[row],
            prediction_id=pred_ids[column],
            intersection=int(intersections[row, column]),
            union=int(unions[row, column]),
            iou=float(iou[row, column]),
            status="true_positive",
        )
        for row, column in accepted
    ]
    matches.extend(
        ObjectMatch(
            truth_id=true_ids[row],
            prediction_id=None,
            intersection=0,
            union=int(true_areas[row]),
            iou=0.0,
            status="false_negative",
        )
        for row in range(len(true_ids))
        if row not in accepted_rows
    )
    matches.extend(
        ObjectMatch(
            truth_id=None,
            prediction_id=pred_ids[column],
            intersection=0,
            union=int(pred_areas[column]),
            iou=0.0,
            status="false_positive",
        )
        for column in range(len(pred_ids))
        if column not in accepted_columns
    )

    true_positive = len(accepted)
    false_positive = len(pred_ids) - true_positive
    false_negative = len(true_ids) - true_positive
    both_empty = not true_ids and not pred_ids
    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    f1_denominator = 2 * true_positive + false_positive + false_negative
    recognition_denominator = true_positive + 0.5 * (false_positive + false_negative)
    matched_ious = [float(iou[row, column]) for row, column in accepted]
    segmentation_quality = (
        1.0 if both_empty else float(np.mean(matched_ious)) if matched_ious else 0.0
    )
    recognition_quality = (
        1.0 if both_empty else true_positive / recognition_denominator
        if recognition_denominator
        else 0.0
    )
    reference_count = len(true_ids)
    predicted_count = len(pred_ids)
    signed_count_error = predicted_count - reference_count
    metrics = ClinicalInstanceMetrics(
        aji=_aji_from_overlaps(intersections, unions, true_areas, pred_areas, iou),
        aji_plus=_aji_plus_from_overlaps(intersections, unions, true_areas, pred_areas, iou),
        pq=segmentation_quality * recognition_quality,
        segmentation_quality=segmentation_quality,
        recognition_quality=recognition_quality,
        true_positive=true_positive,
        false_positive=false_positive,
        false_negative=false_negative,
        detection_precision=(
            1.0 if both_empty else true_positive / precision_denominator
            if precision_denominator
            else 0.0
        ),
        detection_recall=(
            1.0 if not true_ids else true_positive / recall_denominator
        ),
        detection_f1=1.0 if both_empty else 2 * true_positive / f1_denominator
        if f1_denominator
        else 0.0,
        reference_count=reference_count,
        predicted_count=predicted_count,
        signed_count_error=signed_count_error,
        absolute_count_error=abs(signed_count_error),
        relative_count_error=(
            signed_count_error / reference_count if reference_count else None
        ),
        object_false_positive_rate=(
            false_positive / precision_denominator if precision_denominator else 0.0
        ),
        object_false_negative_rate=(
            false_negative / recall_denominator if recall_denominator else 0.0
        ),
    )
    return metrics, matches


def _pq_from_counts(tp: int, fp: int, fn: int, iou_sum: float) -> tuple[float, float, float]:
    if tp == 0 and fp == 0 and fn == 0:
        return 0.0, 0.0, 0.0
    sq = iou_sum / tp if tp else 0.0
    denom = tp + 0.5 * fp + 0.5 * fn
    rq = tp / denom if denom else 0.0
    return sq * rq, sq, rq


def pooled_tissue_pq(
    gt_maps: Sequence[np.ndarray],
    pred_maps: Sequence[np.ndarray],
    tissue_labels: Sequence[str | int],
    match_iou: float = 0.5,
) -> dict[str, object]:
    """Compute tissue-averaged pooled binary Panoptic Quality (PanNuke bPQ protocol)."""
    if not (len(gt_maps) == len(pred_maps) == len(tissue_labels)):
        raise ValueError("gt_maps, pred_maps, and tissue_labels must have equal length")
    if not 0 < match_iou <= 1:
        raise ValueError("match_iou must be in the interval (0, 1]")
    buckets: dict[str, list[float]] = {}
    for gt, pred, tissue in zip(gt_maps, pred_maps, tissue_labels, strict=True):
        key = str(tissue)
        if key not in buckets:
            buckets[key] = [0.0, 0.0, 0.0, 0.0]
        _, _, true_areas, pred_areas, iou = _overlap_table(gt, pred)
        accepted = _match_instances(iou, match_iou)
        tp = len(accepted)
        fp = len(pred_areas) - tp
        fn = len(true_areas) - tp
        iou_sum = sum(float(iou[row, column]) for row, column in accepted)
        buckets[key][0] += tp
        buckets[key][1] += fp
        buckets[key][2] += fn
        buckets[key][3] += iou_sum
    per_tissue: dict[str, dict[str, float | int]] = {}
    tissue_pqs: list[float] = []
    for tissue, (tp_f, fp_f, fn_f, iou_sum) in sorted(buckets.items()):
        tp, fp, fn = int(tp_f), int(fp_f), int(fn_f)
        if tp == 0 and fp == 0 and fn == 0:
            continue
        pq, sq, rq = _pq_from_counts(tp, fp, fn, iou_sum)
        per_tissue[tissue] = {"pq": pq, "sq": sq, "rq": rq, "tp": tp, "fp": fp, "fn": fn}
        tissue_pqs.append(pq)
    return {
        "bPQ": float(np.mean(tissue_pqs)) if tissue_pqs else 0.0,
        "per_tissue": per_tissue,
    }


def _filter_instance_class(
    instance_map: np.ndarray, type_map: np.ndarray, class_id: int
) -> np.ndarray:
    """Return instance map retaining only instances whose pixels match ``class_id``."""
    return np.where(type_map == class_id, instance_map, 0)


def multiclass_pq(
    gt_maps: Sequence[np.ndarray],
    gt_type_maps: Sequence[np.ndarray],
    pred_maps: Sequence[np.ndarray],
    pred_type_maps: Sequence[np.ndarray],
    tissue_labels: Sequence[str | int],
    class_ids: Sequence[int] = (1, 2, 3, 4, 5),
    match_iou: float = 0.5,
) -> dict[str, object]:
    """Compute tissue- and class-averaged multiclass Panoptic Quality (PanNuke mPQ protocol)."""
    if not (
        len(gt_maps)
        == len(gt_type_maps)
        == len(pred_maps)
        == len(pred_type_maps)
        == len(tissue_labels)
    ):
        raise ValueError("All input sequences must have equal length")
    if not 0 < match_iou <= 1:
        raise ValueError("match_iou must be in the interval (0, 1]")

    buckets: dict[tuple[str, int], list[float]] = {}
    for gt, gt_type, pred, pred_type, tissue in zip(
        gt_maps, gt_type_maps, pred_maps, pred_type_maps, tissue_labels, strict=True
    ):
        tissue_key = str(tissue)
        for class_id in class_ids:
            gt_c = _filter_instance_class(gt, gt_type, class_id)
            pred_c = _filter_instance_class(pred, pred_type, class_id)
            _, _, true_areas, pred_areas, iou = _overlap_table(gt_c, pred_c)
            if not len(true_areas) and not len(pred_areas):
                continue
            accepted = _match_instances(iou, match_iou)
            tp = len(accepted)
            fp = len(pred_areas) - tp
            fn = len(true_areas) - tp
            iou_sum = sum(float(iou[row, column]) for row, column in accepted)
            bucket = buckets.setdefault((tissue_key, int(class_id)), [0.0, 0.0, 0.0, 0.0])
            bucket[0] += tp
            bucket[1] += fp
            bucket[2] += fn
            bucket[3] += iou_sum

    per_tissue_classes: dict[str, dict[int, float]] = {}
    per_class_values: dict[int, list[float]] = {int(cid): [] for cid in class_ids}
    all_tissue_means: list[float] = []
    for (tissue_key, class_id), (tp_f, fp_f, fn_f, iou_sum) in sorted(buckets.items()):
        pq, _, _ = _pq_from_counts(int(tp_f), int(fp_f), int(fn_f), iou_sum)
        per_tissue_classes.setdefault(tissue_key, {})[class_id] = pq
        per_class_values[class_id].append(pq)
    for class_scores in per_tissue_classes.values():
        if class_scores:
            all_tissue_means.append(float(np.mean(list(class_scores.values()))))
    per_class = {
        class_id: float(np.mean(scores)) if scores else 0.0
        for class_id, scores in per_class_values.items()
    }
    return {
        "mPQ": float(np.mean(all_tissue_means)) if all_tissue_means else 0.0,
        "per_class": per_class,
        "per_tissue": per_tissue_classes,
    }
