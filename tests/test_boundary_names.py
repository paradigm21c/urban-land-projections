"""World Bank ADM0 names: double-encoded UTF-8 repair (17_wb_boundaries, pipeline_utils)
and the 02_urban_land_by_country guard against double-encoded names in the boundary cache."""
import importlib.util
import struct
import sys
from pathlib import Path

import pandas as pd
import pytest

from urban_land_projections.pipeline_utils import double_utf8_names, repair_double_utf8

REPO = Path(__file__).resolve().parents[1]
WB_BOUNDARIES = REPO / "01_download" / "17_wb_boundaries.py"
URBAN_LAND = REPO / "03_country_series" / "02_urban_land_by_country.py"

MOJI = "Côte d'Ivoire".encode("utf-8").decode("latin-1")   # as the World Bank file stores it


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("raw, fixed", [
    (MOJI, "Côte d'Ivoire"),
    ("São Tomé and Príncipe".encode().decode("latin-1"), "São Tomé and Príncipe"),
    ("Türkiye".encode().decode("latin-1"), "Türkiye"),
    ("Côte d'Ivoire", "Côte d'Ivoire"),          # already correct
    ("Aruba (Neth.)", "Aruba (Neth.)"),          # ASCII
    ("Đà Nẵng", "Đà Nẵng"),                      # outside Latin-1
])
def test_repair_double_utf8(raw, fixed):
    assert repair_double_utf8(raw) == fixed


def test_non_text_passes_through():
    assert repair_double_utf8(None) is None
    assert pd.isna(repair_double_utf8(float("nan")))


def test_double_utf8_names_lists_only_broken_names():
    assert double_utf8_names([MOJI, "Côte d'Ivoire", None, MOJI]) == [MOJI]


def _dbf(records, fields=(("NAM_0", 30), ("ISO_A3", 3))):
    """A minimal dBase III file with character fields."""
    hdr_len = 32 + 32 * len(fields) + 1
    rec_len = 1 + sum(length for _, length in fields)
    head = struct.pack("<BBBBIHH20x", 3, 125, 6, 16, len(records), hdr_len, rec_len)
    desc = b"".join(struct.pack("<11sc4xBB14x", name.encode(), b"C", length, 0)
                    for name, length in fields)
    body = b"".join(b" " + b"".join(v.encode("utf-8").ljust(length, b" ")
                                    for v, (_, length) in zip(rec, fields))
                    for rec in records)
    return head + desc + b"\r" + body + b"\x1a"


class TestWbBoundaries:

    def test_repair_keeps_the_record_layout(self):
        mod = _load("wb_boundaries_layout", WB_BOUNDARIES)
        data = _dbf([(MOJI, "CIV"), ("Aruba", "ABW")])
        fixed, changes = mod.repair_dbf_bytes(data)
        assert len(fixed) == len(data)
        assert changes == [(0, "NAM_0", MOJI, "Côte d'Ivoire")]
        assert mod.repair_dbf_bytes(fixed)[1] == []           # idempotent
        assert mod.double_encoded_values(fixed) == []
        diff = [i for i, (a, b) in enumerate(zip(data, fixed)) if a != b]
        first = 32 + 32 * 2 + 1 + 1    # header, 2 descriptors, terminator, deletion flag
        assert diff and min(diff) >= first and max(diff) < first + 30

    def test_build_copies_the_shapefile_and_repairs_only_the_dbf(self, tmp_path):
        mod = _load("wb_boundaries_build", WB_BOUNDARIES)
        src, dst = tmp_path / "src", tmp_path / "dst"
        src.mkdir()
        raw = _dbf([(MOJI, "CIV")])
        (src / "WB_GAD_ADM0.dbf").write_bytes(raw)
        for ext in ("shp", "shx", "prj", "cpg"):
            (src / f"WB_GAD_ADM0.{ext}").write_bytes(f"{ext} bytes".encode())
        assert len(mod.build(src, dst)) == 1
        for ext in ("shp", "shx", "prj", "cpg"):
            assert (dst / f"WB_GAD_ADM0.{ext}").read_bytes() == f"{ext} bytes".encode()
        assert mod.double_encoded_values((dst / "WB_GAD_ADM0.dbf").read_bytes()) == []
        assert (src / "WB_GAD_ADM0.dbf").read_bytes() == raw   # the source stays as published

    def test_check_flags_a_dbf_as_published(self, tmp_path):
        mod = _load("wb_boundaries_check", WB_BOUNDARIES)
        p = tmp_path / "WB_GAD_ADM0.dbf"
        p.write_bytes(_dbf([(MOJI, "CIV")]))
        assert mod.main(["--check", str(p)]) == 1
        p.write_bytes(mod.repair_dbf_bytes(p.read_bytes())[0])
        assert mod.main(["--check", str(p)]) == 0


class TestUrbanLandNameGuard:

    def test_double_encoded_names_stop_the_step(self, tmp_path):
        mod = _load("urban_land_names", URBAN_LAND)
        meta = tmp_path / "rid_meta.csv"
        pd.DataFrame({"rid": [1, 2], "wb_a3": ["CIV", "ABW"],
                      "unit_name": [MOJI, "Aruba"]}).to_csv(meta, index=False)
        with pytest.raises(ValueError, match="17_wb_boundaries"):
            mod.check_unit_names(meta)
        pd.DataFrame({"rid": [1], "wb_a3": ["CIV"],
                      "unit_name": ["Côte d'Ivoire"]}).to_csv(meta, index=False)
        mod.check_unit_names(meta)
