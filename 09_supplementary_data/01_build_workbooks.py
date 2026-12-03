#!/usr/bin/env python3
"""Build the Supplementary Data workbooks: one .xlsx per Supplementary Table.

Reads only the CSVs under <OUT_ROOT>/06_country_table/,
<OUT_ROOT>/07_figures/source_data/ and <OUT_ROOT>/08_tables/ (the outputs of
the table producers), plus files committed under data/static/: st_captions.md
(title and caption of every table, as printed in the Supplementary
Information) and the static inventories st10_satellite_products.csv,
st11_projection_datasets.csv and st23_ensemble_definitions.csv. What each
workbook holds is defined in workbook_tables.py.

Every workbook has the same layout:
  README           line 1 "Supplementary Table <N> — <title>", the caption,
                   any table notes (workbook_tables), then the sheet list,
                   source files, producer scripts and build date
  ★ Primary table  the table, with display column titles
  panel sheets     supporting tables
Values are copied as the producer CSVs store them; number formats only change
how they are displayed.

Nothing is written unless every check passes:
  * every input exists (the message names the file and the script that
    writes it);
  * no input is older than country_table.csv (--allow-stale skips this
    check);
  * every input has the rows, quantities and columns the producers
    write (workbook_tables), and every key has a display label;
  * the headline cells of ST1, ST8, ST9, ST16, ST17, ST18, ST20 and ST22
    equal pipeline_config.HEADLINE_GATE;
  * the output and mirror folders hold no other table workbooks (files
    named ``table_st<N>_*.xlsx`` or ``st_*.xlsx`` that this script does not
    write); --prune-stale moves those into an _archive_stale_<date>/
    subfolder instead.
Workbooks are written to temporary files first and moved into place only when
all of them are written, in every output folder.

Outputs: <OUT_ROOT>/09_supplementary_data/<cited name>.xlsx (--out-dir
overrides); --mirror DIR [DIR ...] copies the built workbooks to more homes.

Usage:
  PYTHONPATH=src python 09_supplementary_data/01_build_workbooks.py \
      [--tables 1,2,22] [--out-dir DIR] [--mirror DIR ...] [--prune-stale] \
      [--allow-stale]
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from urban_land_projections import pipeline_config as cfg  # noqa: E402
import workbook_tables as st  # noqa: E402

# ── Layout ────────────────────────────────────────────────────────────────
OUT_ROOT = Path(cfg.OUT_ROOT)
STATIC_DIR = _HERE.parent / "data" / "static"
CAPTIONS = STATIC_DIR / "st_captions.md"
DEFAULT_OUT = OUT_ROOT / "09_supplementary_data"
MIRROR_HOMES: tuple[Path, ...] = ()  # no default homes here; pass --mirror DIR
GATE = cfg.HEADLINE_GATE
# ──────────────────────────────────────────────────────────────────────────

SCRIPT = "09_supplementary_data/01_build_workbooks.py"
COUNTRY_TABLE_CSV = "06_country_table/country_table.csv"
README = "README"
PRIMARY = "★ Primary table"
README_TITLE = "Supplementary Table {key} — {title}"
SHEET_NAME_BAD = re.compile(r"[\[\]:*?/\\]")
STALE_NAME = re.compile(r"^(table_st\d+_|st_).+\.xlsx$")
TMP_SUFFIX = ".tmp.xlsx"


# ── Captions ──────────────────────────────────────────────────────────────
def read_captions(path: Path) -> dict[str, tuple[str, list[str]]]:
    """{key: (title, paragraphs)} from the "## <key>. <title>" sections.

    Stops at a "## " line without a table number, which would otherwise run on
    into the caption before it.
    """
    out: dict[str, tuple[str, list[str]]] = {}
    key = None
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^## (\d+)\. (.+)$", line)
        if m:
            key = m.group(1)
            out[key] = (m.group(2).strip(), [])
        elif line.startswith("## "):
            raise SystemExit(f"{path}: {line!r} is not a \"## <table number>. <title>\" "
                             "heading")
        elif key is not None and line.strip():
            out[key][1].append(line.strip())
    return out


# ── Inputs ────────────────────────────────────────────────────────────────
def select(keys: str | None) -> tuple[st.TableSpec, ...]:
    """The specs named in "1,2,22" (all when None), in SI order."""
    if keys is None:
        return st.TABLES
    wanted = [k.strip() for k in keys.split(",") if k.strip()]
    known = {s.key: s for s in st.TABLES}
    unknown = [k for k in wanted if k not in known]
    if unknown:
        raise SystemExit(f"unknown table(s) {unknown}; known: {list(known)}")
    return tuple(s for s in st.TABLES if s.key in wanted)


def input_path(spec: st.TableSpec, rel: str) -> Path:
    return (STATIC_DIR if spec.static else OUT_ROOT) / rel


def preflight(specs: tuple[st.TableSpec, ...], allow_stale: bool) -> None:
    """Stop before writing anything if an input is missing or stale."""
    missing, stale = [], []
    master = OUT_ROOT / COUNTRY_TABLE_CSV
    master_t = master.stat().st_mtime if master.exists() else None
    for spec in specs:
        for rel in spec.inputs.values():
            path = input_path(spec, rel)
            writers = ", ".join(spec.producers) or "committed with this script"
            if not path.exists():
                missing.append(f"  ST{spec.key}: {path} (written by {writers})")
            elif (not spec.static and master_t is not None
                  and path.stat().st_mtime < master_t):
                stale.append(f"  ST{spec.key}: {path} is older than {master.name} "
                             f"(rerun {writers})")
    if not CAPTIONS.exists():
        missing.append(f"  captions: {CAPTIONS}")
    if missing:
        raise SystemExit("missing input(s); nothing written:\n" + "\n".join(missing))
    if master_t is None and not allow_stale:
        raise SystemExit(f"{master} not found: cannot check that the inputs are "
                         "current (use --allow-stale to skip the check)")
    if stale and not allow_stale:
        raise SystemExit("stale input(s); nothing written (use --allow-stale to "
                         "override):\n" + "\n".join(stale))


def load(spec: st.TableSpec) -> st.Frames:
    """The spec's CSV inputs, floats parsed exactly as written."""
    return {alias: pd.read_csv(input_path(spec, rel), float_precision="round_trip")
            for alias, rel in spec.inputs.items()}


def gate_failures(spec: st.TableSpec, frames: st.Frames) -> list[str]:
    if spec.gate is None:
        return []
    try:
        rows = spec.gate(frames, GATE)
    except (KeyError, ValueError) as err:       # a headline row is missing
        return [f"  ST{spec.key}: {err}"]
    return [f"  ST{spec.key} {label}: {got} (HEADLINE_GATE {expected})"
            for label, got, expected in rows
            if _plain(got) != _plain(expected)]


def _plain(v):
    """Comparable form of a gate value (numpy scalars and tuples of them)."""
    if isinstance(v, tuple):
        return tuple(_plain(x) for x in v)
    return v.item() if hasattr(v, "item") else v


# ── Workbook ──────────────────────────────────────────────────────────────
def readme_lines(spec: st.TableSpec, caption: tuple[str, list[str]],
                 sheets: list[str], date: str) -> list[str | None]:
    title, paragraphs = caption
    lines: list[str | None] = [README_TITLE.format(key=spec.key, title=title), None]
    for p in paragraphs:
        lines += [p, None]
    for note in spec.notes:
        lines += [note, None]
    lines.append("Sheets: " + "; ".join(sheets) + ".")
    home = "data/static/" if spec.static else "data/derived/"
    lines.append(f"Values are as stored in the source CSV files under {home}; number "
                 "formats round them for display only.")
    if spec.static:
        lines.append("Source: " + "; ".join(f"data/static/{rel}"
                                            for rel in spec.inputs.values())
                     + " (inventory as printed in the Supplementary Information).")
    else:
        lines.append("Source files (under the data root): "
                     + "; ".join(spec.inputs.values()) + ".")
        lines.append("Producer scripts: " + "; ".join(spec.producers) + ".")
    lines.append(f"Built by {SCRIPT} on {date}.")
    return lines


def validate_book(key: str, book: st.Book) -> list[str]:
    """Problems that would surface only while writing the workbook."""
    problems = []
    names = [README, PRIMARY, *book.panels]
    seen: set[str] = set()
    for name in names:
        if (not name or len(name) > 31 or SHEET_NAME_BAD.search(name)
                or name.startswith("'") or name.endswith("'")):
            problems.append(f"ST{key}: invalid sheet name {name!r}")
        if name.casefold() in seen:
            problems.append(f"ST{key}: duplicate sheet name {name!r}")
        seen.add(name.casefold())
    cols = list(book.primary.columns)
    problems += [f"ST{key}: number format for missing column {h!r}"
                 for h in book.formats if h not in cols]
    first = book.primary.iloc[:, 0].astype(str).tolist() if len(cols) else []
    problems += [f"ST{key}: number format for missing row {label!r}"
                 for label in book.row_formats if label not in first]
    return problems


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def write_workbook(path: Path, readme: list[str | None], book: st.Book) -> None:
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter

    sheets = {PRIMARY: book.primary, **book.panels}
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame({README: readme}).to_excel(xw, sheet_name=README,
                                                index=False, header=False)
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
        ws = xw.sheets[README]
        ws.column_dimensions["A"].width = 120
        for (cell,) in ws.iter_rows(min_col=1, max_col=1):
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws["A1"].font = Font(bold=True, size=12)
        for name, df in sheets.items():
            ws = xw.sheets[name]
            ws.freeze_panes = "A2"
            for j, col in enumerate(df.columns, start=1):
                width = max([len(str(col))] + [len(str(v)) for v in df[col]])
                ws.column_dimensions[get_column_letter(j)].width = min(width + 2, 60)
                ws.cell(1, j).font = Font(bold=True)
        ws = xw.sheets[PRIMARY]
        cols = list(book.primary.columns)
        for header, fmt in book.formats.items():
            j = cols.index(header) + 1
            for i in range(2, len(book.primary) + 2):
                if _is_number(ws.cell(i, j).value):
                    ws.cell(i, j).number_format = fmt
        first = book.primary.iloc[:, 0].astype(str).tolist()
        for label, fmt in book.row_formats.items():
            for i, value in enumerate(first, start=2):
                if value != label:
                    continue
                for j in range(1, len(cols) + 1):
                    if _is_number(ws.cell(i, j).value):
                        ws.cell(i, j).number_format = fmt


def stale_workbooks(home: Path) -> list[Path]:
    """Table workbooks in a home that this script does not write."""
    ours = {s.file for s in st.TABLES}
    return sorted(p for p in home.glob("*.xlsx")
                  if STALE_NAME.match(p.name) and p.name not in ours) if home.exists() else []


def archive(paths: list[Path], date: str) -> None:
    for p in paths:
        target = p.parent / f"_archive_stale_{date}"
        target.mkdir(exist_ok=True)
        shutil.move(str(p), str(target / p.name))
        print(f"[archived] {p} -> {target}")


def install(files: dict[Path, Path]) -> None:
    """Copy each source to its target through a temporary file in the target
    folder, then move all temporary files into place."""
    tmps = {}
    try:
        for src, dst in files.items():
            tmp = dst.with_name(dst.name + TMP_SUFFIX)
            if src.resolve() != dst.resolve():
                shutil.copy2(src, tmp)
                tmps[tmp] = dst
        for tmp, dst in tmps.items():
            os.replace(tmp, dst)
    finally:
        for tmp in tmps:
            if tmp.exists():
                tmp.unlink()


# ── Main ──────────────────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> list[Path]:
    ap = argparse.ArgumentParser(description="Build the Supplementary Data workbooks.")
    ap.add_argument("--tables", help='comma-separated table numbers, e.g. "1,2,22"')
    ap.add_argument("--out-dir", type=Path, help=f"default: {DEFAULT_OUT}")
    ap.add_argument("--mirror", nargs="*", type=Path, metavar="DIR",
                    help="copy the workbooks to these directories as well")
    ap.add_argument("--prune-stale", action="store_true",
                    help="move other table workbooks in the output folders into "
                         "an _archive_stale_<date>/ subfolder")
    ap.add_argument("--allow-stale", action="store_true",
                    help="skip the input-age check against country_table.csv")
    args = ap.parse_args(argv)

    out_dir = args.out_dir or DEFAULT_OUT
    mirrors: list[Path] = []
    if args.mirror is not None:
        mirrors = list(args.mirror) or list(MIRROR_HOMES)
        if not mirrors:
            raise SystemExit("--mirror needs directories (no default homes here)")
    homes = [out_dir, *mirrors]
    date = dt.date.today().isoformat()
    stale = [p for h in homes for p in stale_workbooks(h)]
    if stale and not args.prune_stale:
        raise SystemExit("other table workbooks in the output folders; nothing written "
                         "(archive them, or use --prune-stale):\n"
                         + "\n".join(f"  {p}" for p in stale))

    specs = select(args.tables)
    preflight(specs, args.allow_stale)
    captions = read_captions(CAPTIONS)
    frames = {spec.key: load(spec) for spec in specs}
    problems = [f for spec in specs for f in gate_failures(spec, frames[spec.key])]
    if problems:
        raise SystemExit("headline cells differ from HEADLINE_GATE (or are missing); "
                         "nothing written:\n"
                         + "\n".join(problems))
    books: dict[str, st.Book] = {}
    for spec in specs:
        if spec.key not in captions:
            problems.append(f"ST{spec.key}: no caption in {CAPTIONS}")
        try:
            books[spec.key] = spec.build(frames[spec.key])
        except (KeyError, ValueError) as err:
            problems.append(f"ST{spec.key}: {err}")
            continue
        problems += validate_book(spec.key, books[spec.key])
    if problems:
        raise SystemExit("input or workbook check failed; nothing written:\n"
                         + "\n".join(f"  {p}" for p in problems))

    for home in homes:
        home.mkdir(parents=True, exist_ok=True)
    if stale:
        archive(stale, date)
    staged: dict[Path, Path] = {}          # temporary file -> final path
    try:
        for spec in specs:
            target = out_dir / spec.file
            tmp = target.with_name(target.name + TMP_SUFFIX)
            book = books[spec.key]
            write_workbook(tmp, readme_lines(spec, captions[spec.key],
                                             [PRIMARY, *book.panels], date), book)
            staged[tmp] = target
        for tmp, target in staged.items():
            os.replace(tmp, target)
    finally:
        for tmp in staged:
            if tmp.exists():
                tmp.unlink()
    built = [out_dir / spec.file for spec in specs]
    for spec, path in zip(specs, built):
        print(f"ST{spec.key:>4}  {path}")
    for d in mirrors:
        install({path: d / path.name for path in built})
        print(f"copied {len(built)} workbook(s) to {d}")
    return built


if __name__ == "__main__":
    main()
