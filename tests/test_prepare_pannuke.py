from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts import prepare_pannuke


def test_prepare_pannuke_writes_types_and_tissues_v3(
    tmp_path: Path, monkeypatch
) -> None:
    image = Image.fromarray(np.full((256, 256, 3), 180, dtype=np.uint8))
    inst_map = np.zeros((256, 256), dtype=np.uint16)
    inst_map[10:20, 10:20] = 1
    type_map = np.zeros((256, 256), dtype=np.uint8)
    type_map[10:20, 10:20] = 2

    fake_stream = {
        f"fold{fold}": [
            {
                "image": image,
                "inst_map": Image.fromarray(inst_map),
                "type_map": Image.fromarray(type_map),
                "tissue": fold,
                "tissue_name": f"Tissue-{fold}",
            }
        ]
        for fold in (1, 2, 3)
    }
    monkeypatch.setattr(prepare_pannuke, "load_streams", lambda: fake_stream)
    out = tmp_path / "pannuke"

    prepare_pannuke.prepare(
        out, include_distances=False, include_metadata=True, fold_counts={1: 1, 2: 1, 3: 1}
    )

    assert (out / "images.npy").is_file()
    assert (out / "instances.npy").is_file()
    assert (out / "folds.npy").is_file()
    assert (out / "instance_types.npy").is_file()
    assert (out / "tissues.npy").is_file()

    saved_types = np.load(out / "instance_types.npy")
    saved_tissues = np.load(out / "tissues.npy")
    assert saved_types.shape == (3, 256, 256)
    assert int(saved_types[0, 12, 12]) == 2
    assert list(saved_tissues) == [1, 2, 3]

    provenance = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["format"] == "prepared-pannuke-v3"
    assert provenance["tissue_names"] == {"1": "Tissue-1", "2": "Tissue-2", "3": "Tissue-3"}
