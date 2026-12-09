import json

import numpy as np

from src.provenance import AnalysisProvenance
from src.reporting import (
    analysis_pdf,
    build_artifacts,
    measurements_csv,
    measurements_geojson,
    spatial_morphology,
)


def test_analysis_exports_are_nonempty() -> None:
    image = np.full((24, 24, 3), 220, dtype=np.uint8)
    instances = np.zeros((24, 24), dtype=np.int32)
    instances[4:10, 4:10] = 1
    instances[14:20, 14:20] = 2
    artifacts = build_artifacts(image, instances)
    assert len(artifacts.measurements) == 2
    assert artifacts.overlay.shape == image.shape
    assert measurements_csv(artifacts.measurements).startswith(b"instance_id")
    provenance = AnalysisProvenance.create(
        analysis_id="ANALYSIS-TEST",
        release_id="development",
        operating_mode="research",
        input_sha256="a" * 64,
        input_format="PNG",
        input_width=24,
        input_height=24,
        checkpoint_name="test.pt",
        checkpoint_sha256="b" * 64,
        runtime_device="CPU",
        settings={"use_tta": False, "mask_threshold": 0.5},
    )
    assert analysis_pdf(image, artifacts.overlay, instances > 0, 2, provenance).startswith(
        b"%PDF"
    )


def test_empty_instances_csv_matches_nonempty_header() -> None:
    image = np.full((24, 24, 3), 220, dtype=np.uint8)
    empty_instances = np.zeros((24, 24), dtype=np.int32)
    nonempty_instances = np.zeros((24, 24), dtype=np.int32)
    nonempty_instances[4:10, 4:10] = 1

    empty_artifacts = build_artifacts(image, empty_instances)
    nonempty_artifacts = build_artifacts(image, nonempty_instances)
    assert empty_artifacts.measurements == []

    expected_header = "instance_id,area_px,perimeter_px,eccentricity,centroid_y,centroid_x"
    empty_lines = measurements_csv(empty_artifacts.measurements).decode("utf-8").splitlines()
    nonempty_lines = (
        measurements_csv(nonempty_artifacts.measurements).decode("utf-8").splitlines()
    )

    assert empty_lines == [expected_header]
    assert measurements_csv([]).decode("utf-8").splitlines() == [expected_header]
    assert nonempty_lines[0] == expected_header
    assert len(nonempty_lines) == 2


def test_spatial_morphology_and_qupath_geojson_export() -> None:
    image = np.full((32, 32, 3), 180, dtype=np.uint8)
    instances = np.zeros((32, 32), dtype=np.int32)
    instances[4:10, 4:10] = 1
    instances[18:24, 18:24] = 2

    artifacts = build_artifacts(image, instances)
    spatial = spatial_morphology(image, instances)
    assert set(spatial) == {1, 2}
    assert spatial[1]["nnd_px"] > 10.0
    assert spatial[1]["neighbors_within_50px"] == 1.0

    provenance = AnalysisProvenance.create(
        analysis_id="GEOJSON-TEST",
        release_id="development",
        operating_mode="research",
        input_sha256="a" * 64,
        input_format="PNG",
        input_width=32,
        input_height=32,
        checkpoint_name="test.pt",
        checkpoint_sha256="b" * 64,
        runtime_device="CPU",
        settings={"use_tta": False, "mask_threshold": 0.5},
    )
    payload = json.loads(
        measurements_geojson(
            instances,
            artifacts.measurements,
            provenance,
            qc={"flags": []},
            spatial=spatial,
        ).decode("utf-8")
    )
    assert payload["type"] == "FeatureCollection"
    assert payload["metadata"]["schema"] == "attn-dist-qupath-geojson-v1"
    assert len(payload["features"]) == 2
    first = payload["features"][0]
    assert first["geometry"]["type"] == "Polygon"
    assert first["properties"]["objectType"] == "detection"
    assert "nnd_px" in first["properties"]["measurements"]
