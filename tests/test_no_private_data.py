from __future__ import annotations

import zipfile
from pathlib import Path


def test_smoke_package_excludes_electricity_maps_if_present():
    path = Path("outputs/final/Spikr_data_smoke.zip")
    if not path.exists():
        return
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
    assert not any("electricity_maps" in name.lower() for name in names)
    assert not any(".env" in name for name in names)

