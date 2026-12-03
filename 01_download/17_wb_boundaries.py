"""
17_wb_boundaries — World Bank ADM0 boundaries: processed copy with repaired names.

The World Bank Official Boundaries Admin 0 package (WB_GAD_ADM0, release of
2025-06-16, .cpg = UTF-8) stores some names encoded twice: the .dbf holds
"C\u00c3\u00b4te d'Ivoire" for "C\u00f4te d'Ivoire" (also S\u00e3o Tom\u00e9 and
Pr\u00edncipe, T\u00fcrkiye, Cura\u00e7ao, Saint-Barth\u00e9lemy). Every step that names
countries reads these fields (02_urban_land_by_country and the steps after it).

This step copies the shapefile into the processed tree and repairs the
character fields of the .dbf byte for byte: each repaired value is re-padded
to its field width, so the record layout, the other fields and the
.shp/.shx/.prj/.cpg stay identical. The published files are not changed.

Usage:
  python 17_wb_boundaries.py --src <dir with WB_GAD_ADM0.*> --dst <processed dir>
  python 17_wb_boundaries.py --check <WB_GAD_ADM0.dbf>   # exit 1 if a name is still double-encoded
"""
from __future__ import annotations

import argparse
import shutil
import struct
import sys
from pathlib import Path

from urban_land_projections.pipeline_utils import double_utf8_names, repair_double_utf8

STEM = "WB_GAD_ADM0"
SIDECARS = ("shp", "shx", "prj", "cpg")


def dbf_fields(data: bytes) -> list[tuple[str, str, int, int]]:
    """(name, type, offset in the record, length) of each dBase field."""
    hdr_len = struct.unpack_from("<H", data, 8)[0]
    fields, offset, pos = [], 1, 32          # byte 0 of a record: deletion flag
    while pos < hdr_len - 1 and data[pos] != 0x0D:
        name = data[pos:pos + 11].split(b"\0", 1)[0].decode("ascii")
        fields.append((name, chr(data[pos + 11]), offset, data[pos + 16]))
        offset += data[pos + 16]
        pos += 32
    return fields


def _text_cells(data: bytes):
    """(record, field, start, length, text) of every decodable character cell."""
    n_rec, hdr_len, rec_len = struct.unpack_from("<IHH", data, 4)
    text_fields = [f for f in dbf_fields(data) if f[1] == "C"]
    for r in range(n_rec):
        base = hdr_len + r * rec_len
        for name, _, off, length in text_fields:
            raw = data[base + off:base + off + length]
            try:
                text = raw.rstrip(b" \0").decode("utf-8")
            except UnicodeDecodeError:
                continue
            yield r, name, base + off, length, text


def repair_dbf_bytes(data: bytes) -> tuple[bytes, list[tuple[int, str, str, str]]]:
    """The .dbf with double-encoded character values repaired in place, and the
    changes as (record, field, old, new)."""
    out, changes = bytearray(data), []
    for r, name, start, length, text in _text_cells(data):
        fixed = repair_double_utf8(text)
        if fixed == text:
            continue
        enc = fixed.encode("utf-8")
        if len(enc) > length:
            raise ValueError(f"record {r} {name}: repaired value longer than the field")
        out[start:start + length] = enc.ljust(length, b" ")
        changes.append((r, name, text, fixed))
    return bytes(out), changes


def double_encoded_values(data: bytes) -> list[str]:
    """Character values of the .dbf that still look double-encoded."""
    return double_utf8_names(text for *_, text in _text_cells(data))


def build(src: Path, dst: Path) -> list[tuple[int, str, str, str]]:
    """Copy the shapefile from src to dst and repair the names in dst's .dbf."""
    dst.mkdir(parents=True, exist_ok=True)
    for ext in ("dbf", *SIDECARS):
        shutil.copy2(src / f"{STEM}.{ext}", dst / f"{STEM}.{ext}")
    dbf = dst / f"{STEM}.dbf"
    fixed, changes = repair_dbf_bytes(dbf.read_bytes())
    left = double_encoded_values(fixed)
    if left:
        raise SystemExit(f"{dbf}: still double-encoded after the repair: {left}")
    dbf.write_bytes(fixed)
    return changes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", type=Path, help="directory holding WB_GAD_ADM0.* as published")
    ap.add_argument("--dst", type=Path, help="processed directory to write")
    ap.add_argument("--check", type=Path, help="report double-encoded names of a .dbf")
    a = ap.parse_args(argv)
    if a.check:
        left = double_encoded_values(a.check.read_bytes())
        for name in left:
            print(f"double-encoded: {name!r} -> {repair_double_utf8(name)!r}")
        print(f"{a.check}: {len(left)} double-encoded name(s)")
        return 1 if left else 0
    if not (a.src and a.dst):
        ap.error("give --src and --dst, or --check")
    changes = build(a.src, a.dst)
    for r, name, old, new in changes:
        print(f"record {r} {name}: {old!r} -> {new!r}")
    print(f"{len(changes)} value(s) repaired -> {a.dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
