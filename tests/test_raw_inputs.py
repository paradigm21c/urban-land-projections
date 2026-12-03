#!/usr/bin/env python3
"""
01_download: the raw-input chain, the HUANG stack builder, the tile merge and the
Earth Engine export notebooks.

Raw-input chain: each 1-km input that a later step reads has a
script that builds it, the scripts stop instead of leaving partial or silent
results, and RUNBOOK.md names every script.

05_template_grid      the template grid (pipeline_config.TEMPLATE_TIF, a byte copy of the
                      merged WorldCover 2021 export) and the cell-area raster that
                      01_night_lights_annual and 02_night_lights_monthly read.
14/15_viirs_*_to_1km  VIIRS Black Marble H5 tiles -> the 1-km rasters that
                      01_night_lights_annual and 02_night_lights_monthly read; the
                      default folders come from pipeline_config.
13_viirs_download     LAADS download: verified TLS, safe to rerun, short files fetched again.

HUANG stack builder (01_download/07_huang_stack.py): land cells without a stored
probability (p < 0.01) become 0.0, water and cells outside the source NaN; no -inf.

04_merge_satellite_tiles refuses duplicate and inconsistent tiles.
GEE notebook lint: no undefined names, export names that 04_merge_satellite_tiles
merges, exports behind RUN_EXPORTS, the placeholder project.
"""

import ast
import importlib.util
import re
import ssl
import sys
from fnmatch import fnmatch
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

REPO = Path(__file__).resolve().parent.parent

DOWNLOAD = REPO / "01_download"

TEMPLATE_GRID = REPO / "01_download" / "05_template_grid.py"

VIIRS_DOWNLOAD = REPO / "01_download" / "13_viirs_download.py"

NTL_ANNUAL = REPO / "01_download" / "14_viirs_annual_to_1km.py"

NTL_MONTHLY = REPO / "01_download" / "15_viirs_monthly_to_1km.py"

NTL_ANNUAL_PY = REPO / "04_independent_evidence" / "01_night_lights_annual.py"

NTL_MONTHLY_PY = REPO / "04_independent_evidence" / "02_night_lights_monthly.py"

STEP = 1 / 120

EARTH_RADIUS_KM = 6371.0088

PIXEL_AREA_NAME = "PixelArea_km2_WorldCover_1km_4326.tif"

PIXEL_AREA_READERS = [
    NTL_ANNUAL_PY,
    NTL_MONTHLY_PY,
]

FIELD = "AllAngle_Composite_Snow_Free"

SMALL_GRID = (8, 6, -180.0, 80.0)      # width, height, west, north of the test rasters


def _load(path: Path):
    name = f"_raw_ingest_{path.stem}"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            del sys.modules[name]
            raise
    return sys.modules[name]


def _write(path, arr, res=STEP, crs="EPSG:4326", nodata=0):
    import rasterio
    from rasterio.transform import from_origin
    with rasterio.open(path, "w", driver="GTiff", width=arr.shape[1], height=arr.shape[0],
                       count=1, dtype=arr.dtype, crs=crs, nodata=nodata,
                       transform=from_origin(-180.0, 80.0, res, res)) as dst:
        dst.write(arr, 1)
    return Path(path)


@pytest.fixture(scope="module")
def grid():
    return _load(TEMPLATE_GRID)


@pytest.fixture
def worldcover(tmp_path):
    return _write(tmp_path / "WorldCover_1km_2021_2021.tif",
                  np.arange(6 * 8, dtype=np.uint16).reshape(6, 8))


def _area_path(tmp_path):
    return tmp_path / "out" / "00_Grid" / PIXEL_AREA_NAME


def _run(grid, src, tmp_path, *extra):
    tmpl = tmp_path / "out" / "Ref_WorldCover_1km_2021_2021.tif"
    area = _area_path(tmp_path)
    grid.main(["--worldcover", str(src), "--template-out", str(tmpl),
               "--pixel-area-out", str(area), *extra])
    return tmpl, area


# ── 05_template_grid: template grid and cell areas ─────────────────────────────────────
class TestTemplateGrid:

    @pytest.fixture(autouse=True)
    def _small_grid(self, grid, monkeypatch):
        monkeypatch.setattr(grid, "EXPECTED_GRID", SMALL_GRID)

    def test_template_is_a_byte_copy_of_the_worldcover_export(self, grid, worldcover, tmp_path):
        tmpl, _ = _run(grid, worldcover, tmp_path)
        assert tmpl.read_bytes() == worldcover.read_bytes()

    def test_cell_area_is_the_shared_row_area_on_the_template_grid(self, grid, worldcover,
                                                                   tmp_path, monkeypatch):
        import rasterio

        from urban_land_projections.pipeline_utils import row_pixel_area_km2
        monkeypatch.setattr(grid, "ROWS_PER_PASS", 4)          # 6 rows: written in two blocks
        _, area = _run(grid, worldcover, tmp_path)
        with rasterio.open(worldcover) as t, rasterio.open(area) as a:
            assert (a.width, a.height, a.transform, a.crs) == (t.width, t.height,
                                                               t.transform, t.crs)
            assert a.dtypes[0] == "float32" and a.nodata is None
            assert a.descriptions == ("pixel_area_km2",)
            got = a.read(1)
            rows = row_pixel_area_km2(t.transform, t.height).astype(np.float32)
        np.testing.assert_array_equal(got, np.broadcast_to(rows[:, None], got.shape))
        # independent check: R^2 dlon dlat cos(lat) at the centre of the first row
        lat = np.deg2rad(80.0 - STEP / 2)
        expected = EARTH_RADIUS_KM ** 2 * np.deg2rad(STEP) ** 2 * np.cos(lat)
        assert got[0, 0] == pytest.approx(expected, rel=1e-6)

    def test_matching_outputs_are_kept(self, grid, worldcover, tmp_path, capsys):
        tmpl, area = _run(grid, worldcover, tmp_path)
        before = (tmpl.read_bytes(), area.read_bytes())
        capsys.readouterr()
        _run(grid, worldcover, tmp_path)
        assert capsys.readouterr().out.count("[KEEP]") == 2
        assert (tmpl.read_bytes(), area.read_bytes()) == before

    def test_a_different_template_is_not_overwritten(self, grid, worldcover, tmp_path):
        tmpl = tmp_path / "out" / "Ref_WorldCover_1km_2021_2021.tif"
        tmpl.parent.mkdir(parents=True)
        tmpl.write_bytes(b"another template")
        with pytest.raises(SystemExit, match="differs"):
            _run(grid, worldcover, tmp_path)
        assert tmpl.read_bytes() == b"another template"
        _run(grid, worldcover, tmp_path, "--force")
        assert tmpl.read_bytes() == worldcover.read_bytes()

    def test_cell_areas_on_another_grid_are_not_kept(self, grid, worldcover, tmp_path):
        import rasterio
        area = _area_path(tmp_path)
        area.parent.mkdir(parents=True)
        _write(area, np.ones((3, 3), np.float32), nodata=None)
        with pytest.raises(SystemExit, match="cell areas"):
            _run(grid, worldcover, tmp_path)
        _run(grid, worldcover, tmp_path, "--force")
        with rasterio.open(area) as a:
            assert (a.width, a.height) == (8, 6)

    def test_zeroed_cell_areas_on_the_same_grid_are_not_kept(self, grid, worldcover, tmp_path):
        area = _area_path(tmp_path)
        area.parent.mkdir(parents=True)
        _write(area, np.zeros((6, 8), np.float32), nodata=None)
        with pytest.raises(SystemExit, match="cell areas"):
            _run(grid, worldcover, tmp_path)

    def test_cell_areas_with_a_wrong_last_column_are_not_kept(self, grid, worldcover,
                                                              tmp_path):
        import rasterio

        from urban_land_projections.pipeline_utils import row_pixel_area_km2
        with rasterio.open(worldcover) as t:
            rows = row_pixel_area_km2(t.transform, t.height).astype(np.float32)
        cells = np.repeat(rows[:, None], 8, axis=1)
        cells[:, -1] = 0
        area = _area_path(tmp_path)
        area.parent.mkdir(parents=True)
        _write(area, cells, nodata=None)
        with pytest.raises(SystemExit, match="cell areas"):
            _run(grid, worldcover, tmp_path)

    def test_unreadable_cell_area_file_names_the_way_out(self, grid, worldcover, tmp_path):
        area = _area_path(tmp_path)
        area.parent.mkdir(parents=True)
        area.write_bytes(b"")
        with pytest.raises(SystemExit, match="--force"):
            _run(grid, worldcover, tmp_path)

    def test_an_interrupted_write_leaves_no_output(self, grid, worldcover, tmp_path,
                                                    monkeypatch):
        real_window, calls = grid.Window, []

        def window_then_fail(*args, **kwargs):
            calls.append(args)
            if len(calls) == 2:
                raise RuntimeError("disk full")
            return real_window(*args, **kwargs)

        monkeypatch.setattr(grid, "ROWS_PER_PASS", 4)
        monkeypatch.setattr(grid, "Window", window_then_fail)
        with pytest.raises(RuntimeError, match="disk full"):
            _run(grid, worldcover, tmp_path)
        assert list(_area_path(tmp_path).parent.iterdir()) == []

    @pytest.mark.parametrize("kwargs, match", [({"res": 1 / 60}, "1/120"),
                                               ({"crs": "EPSG:3857"}, "EPSG:4326")],
                             ids=["coarser_cells", "projected"])
    def test_a_grid_other_than_1_120_deg_lat_lon_is_refused(self, grid, tmp_path, kwargs,
                                                             match):
        src = _write(tmp_path / "wc.tif", np.zeros((6, 8), np.uint16), **kwargs)
        with pytest.raises(ValueError, match=match):
            _run(grid, src, tmp_path)
        assert not (tmp_path / "out").exists()

    def test_a_mosaic_with_another_extent_is_refused(self, grid, tmp_path):
        src = _write(tmp_path / "wc.tif", np.zeros((5, 8), np.uint16))
        with pytest.raises(ValueError, match="tile missing"):
            _run(grid, src, tmp_path)
        assert not (tmp_path / "out").exists()

    def test_missing_worldcover_export_names_the_steps_to_run(self, grid, tmp_path):
        with pytest.raises(SystemExit, match="06_Data4Analysis"):
            _run(grid, tmp_path / "missing.tif", tmp_path)

    def test_defaults_are_the_paths_the_pipeline_reads(self, grid):
        from urban_land_projections import pipeline_config as cfg
        data = Path(cfg.DATA_ROOT)
        assert grid.DEFAULT_WORLDCOVER == data / "01_Current" / "WorldCover_1km_2021_2021.tif"
        assert grid.DEFAULT_TEMPLATE == Path(cfg.TEMPLATE_TIF)
        assert grid.DEFAULT_PIXEL_AREA == data / "00_Grid" / PIXEL_AREA_NAME


def test_project_grid_is_the_43201_x_19201_grid_from_180w_80n(grid):
    assert grid.EXPECTED_GRID == (43201, 19201, -180.0, 80.0)


def _constant_is_read(path: Path, filename: str) -> bool:
    """A module-level name bound to a path containing `filename` is read later."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    bound = {target.id for node in ast.walk(tree) if isinstance(node, ast.Assign)
             and filename in ast.unparse(node.value)
             for target in node.targets if isinstance(target, ast.Name)}
    loaded = {node.id for node in ast.walk(tree)
              if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    return bool(bound & loaded)


@pytest.mark.parametrize("reader", PIXEL_AREA_READERS, ids=lambda p: p.stem)
def test_cell_area_readers_use_the_template_grid_output(reader):
    lines = [ln for ln in reader.read_text(encoding="utf-8").splitlines()
             if PIXEL_AREA_NAME in ln]
    assert lines and all(re.search(r"00_Grid\W+" + re.escape(PIXEL_AREA_NAME), ln)
                         for ln in lines)
    assert _constant_is_read(reader, PIXEL_AREA_NAME)


# ── 14/15_viirs_*_to_1km: H5 tiles -> the 1-km rasters 01_night_lights_annual / 02_night_lights_monthly read ─────────────
def _reader_ntl_dir(path: Path) -> Path:
    """The folder a night-lights script reads, from its `NTL_DIR = DATA / "..." / ...` line."""
    match = re.search(r'^NTL_DIR = DATA((?: / "[^"]+")+)', path.read_text(encoding="utf-8"),
                      re.M)
    assert match, f"{path.name}: no NTL_DIR"
    return Path(*re.findall(r'"([^"]+)"', match.group(1)))


@pytest.mark.parametrize("path, cfg_dir, reader", [(NTL_ANNUAL, "NTL_ANNUAL_DIR", NTL_ANNUAL_PY),
                                                   (NTL_MONTHLY, "NTL_MONTHLY_DIR", NTL_MONTHLY_PY)],
                         ids=["annual", "monthly"])
def test_ntl_default_output_folder_is_the_reader_input(path, cfg_dir, reader):
    from urban_land_projections import pipeline_config as cfg
    args = _load(path).parse_args([])
    assert args.out_dir == Path(getattr(cfg, cfg_dir))
    assert args.out_dir == Path(cfg.DATA_ROOT) / _reader_ntl_dir(reader)
    assert args.template == Path(cfg.TEMPLATE_TIF)


@pytest.mark.parametrize("path, product", [(NTL_ANNUAL, "VNP46A4"),
                                           (NTL_MONTHLY, "VNP46A3")],
                         ids=["annual", "monthly"])
def test_ntl_default_h5_root_is_under_the_raw_root(path, product, monkeypatch, tmp_path):
    monkeypatch.setenv("PROJ_RAW_DATA_ROOT", str(tmp_path))
    assert _load(path).parse_args([]).h5_root == tmp_path / "12_NTL" / product


def _reader_glob(path: Path, product: str) -> str:
    match = re.search(r'glob\(f?"(' + product + r'_[^"]*)"\)',
                      path.read_text(encoding="utf-8"))
    assert match, f"{path.name}: no {product} glob"
    return match.group(1)


def test_ntl_output_names_match_the_reader_globs():
    annual = _load(NTL_ANNUAL).output_name("2014", FIELD, "average")
    monthly = _load(NTL_MONTHLY).output_name("20170101", FIELD, "average")
    assert annual == f"VNP46A4_2014_D001__{FIELD}__toTemplate_average.tif"
    assert monthly == f"VNP46A3_20170101__{FIELD}__toTemplate_average.tif"
    assert fnmatch(annual, _reader_glob(NTL_ANNUAL_PY, "VNP46A4").replace("{year}", "2014"))
    assert fnmatch(monthly, _reader_glob(NTL_MONTHLY_PY, "VNP46A3"))


def test_ntl_monthly_label_is_the_period_start_date():
    mod = _load(NTL_MONTHLY)
    assert mod.doy_to_datestr(2017, "032") == "20170201"
    assert mod.doy_to_datestr(2020, "061") == "20200301"      # leap year


def test_ntl_periods_are_zero_padded():
    args = _load(NTL_MONTHLY).parse_args(["--periods", "1", "32", "335"])
    assert args.periods == ["001", "032", "335"]


@pytest.fixture
def template(tmp_path):
    return _write(tmp_path / "template.tif", np.zeros((6, 8), np.uint16))


def _year_folder(tmp_path):
    folder = tmp_path / "h5" / "2014" / "001"
    folder.mkdir(parents=True)
    (folder / "VNP46A4.A2014001.h01v01.002.h5").write_bytes(b"not an hdf5 file")
    return tmp_path / "h5"


@pytest.mark.parametrize("path, label", [(NTL_ANNUAL, "2014"), (NTL_MONTHLY, "20140101")],
                         ids=["annual", "monthly"])
class TestNtlRun:

    def test_missing_h5_root_stops_before_writing(self, path, label, tmp_path, template):
        root, out = tmp_path / "none", tmp_path / "out"
        with pytest.raises(SystemExit, match="13_viirs_download"):
            _load(path).main(["--h5-root", str(root), "--out-dir", str(out),
                              "--template", str(template)])
        assert not root.exists() and not out.exists()

    def test_h5_root_without_year_folders_stops(self, path, label, tmp_path, template):
        root = tmp_path / "h5"
        root.mkdir()
        with pytest.raises(SystemExit, match="year"):
            _load(path).main(["--h5-root", str(root), "--out-dir", str(tmp_path / "out"),
                              "--template", str(template)])

    def test_a_failed_tile_stops_the_run_without_an_output(self, path, label, tmp_path,
                                                           template):
        root, out = _year_folder(tmp_path), tmp_path / "out"
        with pytest.raises(SystemExit, match="2014"):
            _load(path).main(["--h5-root", str(root), "--out-dir", str(out),
                              "--template", str(template), "--workers", "1"])
        assert list(out.iterdir()) == []

    def test_an_existing_output_is_kept_without_force(self, path, label, tmp_path, template,
                                                      capsys):
        mod = _load(path)
        root, out = _year_folder(tmp_path), tmp_path / "out"
        out.mkdir()
        done = out / mod.output_name(label, FIELD, "average")
        done.write_bytes(b"kept")
        mod.main(["--h5-root", str(root), "--out-dir", str(out), "--template", str(template),
                  "--workers", "1"])
        assert done.read_bytes() == b"kept"
        assert "[KEEP]" in capsys.readouterr().out


    def test_a_missing_template_names_template_grid(self, path, label, tmp_path):
        root, out = _year_folder(tmp_path), tmp_path / "out"
        with pytest.raises(SystemExit, match="05_template_grid"):
            _load(path).main(["--h5-root", str(root), "--out-dir", str(out),
                              "--template", str(tmp_path / "none.tif")])
        assert not out.exists()

    def test_a_requested_year_without_a_folder_stops(self, path, label, tmp_path, template):
        root = _year_folder(tmp_path)
        with pytest.raises(SystemExit, match="2015"):
            _load(path).main(["--h5-root", str(root), "--out-dir", str(tmp_path / "out"),
                              "--template", str(template), "--years", "2015"])

    def test_tiles_outside_the_expected_layout_stop_the_run(self, path, label, tmp_path,
                                                            template):
        root = tmp_path / "h5"
        (root / "2014").mkdir(parents=True)
        (root / "2014" / "VNP46A4.A2014001.h01v01.002.h5").write_bytes(b"x")   # no 001/
        with pytest.raises(SystemExit, match="nothing"):
            _load(path).main(["--h5-root", str(root), "--out-dir", str(tmp_path / "out"),
                              "--template", str(template)])

    def test_a_warped_raster_appears_only_when_complete(self, path, label, tmp_path,
                                                        monkeypatch):
        mod = _load(path)
        final = tmp_path / "out" / "x.tif"
        final.parent.mkdir()

        def warp_then_fail(src_files, out_raster, *args):
            Path(out_raster).write_bytes(b"partial")
            raise RuntimeError("killed")

        def warp(src_files, out_raster, *args):
            Path(out_raster).write_bytes(b"done")
            return out_raster

        monkeypatch.setattr(mod, "warp_sources_to_template", warp_then_fail)
        with pytest.raises(RuntimeError, match="killed"):
            mod._warp_atomic(["t.tif"], str(final), "average", None, -999.9, -9999.0, None)
        assert list(final.parent.iterdir()) == []
        monkeypatch.setattr(mod, "warp_sources_to_template", warp)
        mod._warp_atomic(["t.tif"], str(final), "average", None, -999.9, -9999.0, None)
        assert [p.name for p in final.parent.iterdir()] == ["x.tif"]


def test_ntl_an_unknown_period_stops_the_run(tmp_path, template):
    root = _year_folder(tmp_path)
    with pytest.raises(SystemExit, match="nothing"):
        _load(NTL_MONTHLY).main(["--h5-root", str(root), "--out-dir", str(tmp_path / "out"),
                                 "--template", str(template), "--periods", "999"])


# ── 13_viirs_download: LAADS download ────────────────────────────────────────────────────
@pytest.fixture
def laads():
    return _load(VIIRS_DOWNLOAD)


class _FakeLaads:
    """A LAADS folder <src>/001/ holding a.h5 (4 bytes) and b.h5 (3 bytes)."""
    FILES = {"001/a.h5": b"AAAA", "001/b.h5": b"BBB"}

    def __init__(self, short=()):
        self.short = set(short)            # files served one byte short
        self.fetched = []

    def __call__(self, url, token=None, out=None):
        rel = url.split("/src", 1)[1].lstrip("/")
        if rel.endswith(".csv"):
            folder = rel[:-len(".csv")]
            if not folder:
                return "name,size\n001,0\n"
            rows = [f"{key.split('/')[1]},{len(data)}\n" for key, data in self.FILES.items()
                    if key.startswith(folder + "/")]
            return "name,size\n" + "".join(rows)
        self.fetched.append(rel)
        data = self.FILES[rel]
        out.write(data[:-1] if rel in self.short else data)
        return None


def test_laads_requests_verify_the_server_certificate(laads, monkeypatch):
    import urllib.request
    seen = {}

    class _Response:
        def read(self):
            return b"name,size\n"

    def fake_urlopen(request, context=None):
        seen["context"] = context
        return _Response()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    laads.geturl("https://example.invalid/listing.csv", token="secret")
    context = seen["context"]
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
    assert context.minimum_version >= ssl.TLSVersion.TLSv1_2


def test_laads_rerun_keeps_folders_and_fetches_short_files_again(laads, monkeypatch,
                                                                 tmp_path):
    fake = _FakeLaads()
    monkeypatch.setattr(laads, "geturl", fake)
    assert laads.sync("https://h/src", str(tmp_path), "tok") == 0
    (tmp_path / "001" / "a.h5").write_bytes(b"AA")       # cut short by an earlier run
    fake.fetched.clear()
    assert laads.sync("https://h/src", str(tmp_path), "tok") == 0
    assert fake.fetched == ["001/a.h5"]
    assert (tmp_path / "001" / "a.h5").read_bytes() == b"AAAA"


def test_laads_short_download_is_not_kept(laads, monkeypatch, tmp_path):
    monkeypatch.setattr(laads, "geturl", _FakeLaads(short={"001/b.h5"}))
    with pytest.raises(SystemExit):
        laads.sync("https://h/src", str(tmp_path), "tok")
    assert (tmp_path / "001" / "a.h5").read_bytes() == b"AAAA"
    assert sorted(p.name for p in (tmp_path / "001").iterdir()) == ["a.h5"]


def test_laads_token_defaults_to_the_environment(laads, monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(laads, "sync", lambda src, dest, tok: seen.update(tok=tok) or 0)
    monkeypatch.setenv("EARTHDATA_TOKEN", "from-env")
    argv = ["13_viirs_download", "-s", "https://h/src", "-d", str(tmp_path / "d")]
    assert laads._main(argv) == 0 and seen["tok"] == "from-env"
    monkeypatch.delenv("EARTHDATA_TOKEN")
    with pytest.raises(SystemExit):
        laads._main(argv)


def test_laads_curl_fallback_keeps_the_token_off_the_command_line(laads, monkeypatch):
    import subprocess
    seen = {}

    def fake_check_output(args, **kwargs):
        seen.update(args=args, input=kwargs.get("input"))
        return b"name,size\n"

    monkeypatch.setattr(subprocess, "check_output", fake_check_output)
    assert laads.getcURL("https://h/x.csv", {"Authorization": "Bearer secret"}) == "name,size\n"
    assert "secret" not in " ".join(seen["args"])
    assert b"Bearer secret" in seen["input"]


def test_laads_curl_failure_is_reported(laads, monkeypatch, capsys):
    import subprocess

    def failing(args, **kwargs):
        raise subprocess.CalledProcessError(22, args, output=b"404 Not Found")

    monkeypatch.setattr(subprocess, "check_output", failing)
    assert laads.getcURL("https://h/x.csv", {"user-agent": "ua"}) is None
    assert "404 Not Found" in capsys.readouterr().err


# ── RUNBOOK.md names every acquisition script ─────────────────────────────────
def test_runbook_names_every_download_script():
    runbook = (REPO / "01_download" / "RUNBOOK.md").read_text(encoding="utf-8")
    scripts = sorted(p.name for p in DOWNLOAD.iterdir()
                     if p.suffix in {".py", ".ipynb", ".sh"})
    assert [name for name in scripts if name not in runbook] == []

sys.path.insert(0, str(REPO / "src"))


_HUANG_PATHS = {"07_huang_stack": REPO / "01_download" / "07_huang_stack.py"}

_HUANG_RES = 1.0 / 120.0


def _huang_load(stem):
    name = f"_raw_{stem}"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, _HUANG_PATHS[stem])
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def _huang_write_tif(path, arr, dtype, nodata=None, descs=None, origin=(0.0, 1.0)):
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[None]
    count, h, w = arr.shape
    with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=count,
                       dtype=dtype, crs="EPSG:4326", nodata=nodata,
                       transform=from_origin(origin[0], origin[1], _HUANG_RES, _HUANG_RES)) as dst:
        dst.write(arr.astype(dtype))
        for i, d in enumerate(descs or [], start=1):
            dst.set_band_description(i, d)
    return str(path)


# ----------------------------------------------------------- HUANG stack --

def test_huang_stack_zero_on_land_nan_elsewhere(tmp_path, monkeypatch):
    mod = _huang_load("07_huang_stack")
    nd = -1.7976931348623157e308
    raw = np.full((6, 6), nd, dtype=np.float64)
    raw[0, 0] = 0.5                                  # a stored probability
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    _huang_write_tif(raw_dir / "urban-ssp2.tif", raw, "float64", nodata=nd)
    land = np.zeros((6, 8), dtype=np.int32)
    land[:, :3] = 1                                  # land: cols 0-2 and 6-7
    land[:, 6:] = 1                                  # (cols 6-7 lie outside the raw grid)
    monkeypatch.setattr(mod, "RAW_DIR", raw_dir)
    monkeypatch.setattr(mod, "OUT_DIR", tmp_path / "out")
    monkeypatch.setattr(mod, "TEMPLATE_TIF",
                        _huang_write_tif(tmp_path / "tmpl.tif", np.zeros((6, 8)), "uint16", nodata=0))
    monkeypatch.setattr(mod, "LAND_MASK_TIF",
                        _huang_write_tif(tmp_path / "land.tif", land, "int32", nodata=0),
                        raising=False)
    mod.main()
    with rasterio.open(tmp_path / "out" / "HUANG_0p008333deg_SSP2_2050_2050.tif") as src:
        a = src.read(1)
        assert np.isnan(src.nodata)
        assert src.descriptions == ("2050",)
    assert not np.isinf(a).any()
    assert a[0, 0] == 0.5
    assert (a[:, :3][1:] == 0.0).all() and (a[0, 1:3] == 0.0).all()   # land, p < 0.01
    assert np.isnan(a[:, 3:6]).all()                                  # water
    assert np.isnan(a[:, 6:]).all()                                   # outside the source grid

INGEST = REPO / "01_download"


DEFAULT_EE_PROJECT = "ee-YOUR-PROJECT"     # the release default is a placeholder


def _load_tiles(path: Path):
    name = f"_evidence_{path.stem}"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            del sys.modules[name]
            raise
    return sys.modules[name]


# ── 04_merge_satellite_tiles refuses duplicate and inconsistent tiles ────────
MERGE_TILES = REPO / "01_download" / "04_merge_satellite_tiles.py"


def _tile(path, west, dtype="float32", names=("U_X_2017", "U_X_2018")):
    import rasterio
    from rasterio.transform import from_origin
    with rasterio.open(path, "w", driver="GTiff", width=4, height=4, count=len(names),
                       dtype=dtype, crs="EPSG:4326",
                       transform=from_origin(west, 10.0, STEP, STEP)) as dst:
        dst.write(np.zeros((len(names), 4, 4), dtype=dtype))
        for i, n in enumerate(names, start=1):
            dst.set_band_description(i, n)
    return path


class TestMergeTileChecks:

    def test_download_copies_are_refused(self, tmp_path, monkeypatch):
        merger = _load_tiles(MERGE_TILES)
        monkeypatch.setattr(merger, "OUT", tmp_path / "out")    # never the real output folder
        folder = tmp_path / "UrbanFrac_TEST_fixed1km_2017_2018"
        folder.mkdir()
        _tile(folder / "t_tile_000.tif", 0.0)
        _tile(folder / "t_tile_000 (1).tif", 0.0)
        with pytest.raises(ValueError, match="duplicate"):
            merger.process_one_folder(str(folder))

    def test_same_extent_under_another_name_is_refused(self, tmp_path):
        merger = _load_tiles(MERGE_TILES)
        tiles = [_tile(tmp_path / "a.tif", 0.0), _tile(tmp_path / "b.tif", 0.0)]
        with pytest.raises(ValueError, match="same extent"):
            merger.check_tiles(tiles)

    @pytest.mark.parametrize("kwargs", [{"dtype": "uint16"}, {"names": ("U_X_2017", "U_Y_2018")},
                                        {"names": ("U_X_2017",)}])
    def test_inconsistent_tiles_are_refused(self, tmp_path, kwargs):
        merger = _load_tiles(MERGE_TILES)
        tiles = [_tile(tmp_path / "a.tif", 0.0), _tile(tmp_path / "b.tif", 1.0, **kwargs)]
        with pytest.raises(ValueError, match="differs"):
            merger.check_tiles(tiles)

    def test_clean_tiles_pass(self, tmp_path):
        merger = _load_tiles(MERGE_TILES)
        merger.check_tiles([_tile(tmp_path / "a.tif", 0.0), _tile(tmp_path / "b.tif", 1.0)])

    def test_a_failed_folder_fails_the_run(self, tmp_path, monkeypatch, capsys):
        """A folder that is not merged must not end the run with exit status 0."""
        from concurrent.futures import ThreadPoolExecutor
        merger = _load_tiles(MERGE_TILES)
        for name in ("UrbanFrac_GOOD_fixed1km_2017_2018", "UrbanFrac_BAD_fixed1km_2017_2018"):
            (tmp_path / name).mkdir()

        def fake_process(folder_path):
            name = Path(folder_path).name
            if "BAD" in name:
                raise ValueError("duplicate tiles")
            return (name, "OK")

        monkeypatch.setattr(merger, "ROOT", tmp_path)
        monkeypatch.setattr(merger, "OUT", tmp_path / "out")
        monkeypatch.setattr(merger, "ProcessPoolExecutor", ThreadPoolExecutor)
        monkeypatch.setattr(merger, "process_one_folder", fake_process)
        with pytest.raises(SystemExit) as exc:
            merger.main()
        assert exc.value.code not in (0, None)
        assert "UrbanFrac_BAD_fixed1km_2017_2018" in str(exc.value.code)
        assert "UrbanFrac_BAD_fixed1km_2017_2018: FAILED" in capsys.readouterr().out


# ── GEE notebook lint ────────────────────────────────────────────────────────
GEE_NOTEBOOKS = ["01_gee_export_10m", "02_gee_export_30m", "03_gee_export_100m_300m"]


def _notebook_code(stem):
    import nbformat
    nb = nbformat.read(INGEST / f"{stem}.ipynb", as_version=4)
    return "\n".join(line for c in nb.cells if c.cell_type == "code"
                     for line in c.source.splitlines()
                     if not line.lstrip().startswith(("%", "!")))


def _undefined_names(code):
    """Names read somewhere but bound nowhere in the notebook (pyflakes-lite)."""
    import ast
    import builtins
    bound, loads = set(dir(builtins)), set()
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Name):
            (bound if isinstance(node.ctx, (ast.Store, ast.Del)) else loads).add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bound.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
    return sorted(loads - bound)


@pytest.mark.parametrize("stem", GEE_NOTEBOOKS)
def test_gee_notebook_has_no_undefined_names(stem):
    assert _undefined_names(_notebook_code(stem)) == []


def test_gee_export_names_are_the_ones_merge_tiles_merges():
    import ast
    merger = _load_tiles(MERGE_TILES)
    cfg = _load_tiles(REPO / "src" / "urban_land_projections" / "pipeline_config.py")
    product_files = {Path(p).name for p in cfg.CURRENT_PRODUCTS.values()}
    for stem in GEE_NOTEBOOKS:
        for node in ast.walk(ast.parse(_notebook_code(stem))):
            if isinstance(node, ast.Constant) and str(node.value).startswith("UrbanFrac_"):
                parsed = merger.parse_urbanfrac_folder(node.value)
                assert parsed, f"{stem}: {node.value} is not a folder name 04_merge_satellite_tiles merges"
                product, res_km, y1, y2 = parsed
                fname = f"{product}_{res_km}km_{y1}_{y2}.tif"
                assert fname in product_files, f"{stem}: {fname}"


def _live_export_calls(code):
    """Top-level calls that start Earth Engine exports outside `if RUN_EXPORTS:`."""
    import ast
    found = []

    def visit(node, guarded):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        if (isinstance(node, ast.If) and isinstance(node.test, ast.Name)
                and node.test.id == "RUN_EXPORTS"):
            for n in node.body:
                visit(n, True)
            for n in node.orelse:
                visit(n, guarded)
            return
        if isinstance(node, ast.Call) and not guarded:
            f = node.func
            name = f.id if isinstance(f, ast.Name) else getattr(f, "attr", "")
            if name.startswith(("export_", "run_")):
                found.append((name, node.lineno))
        for child in ast.iter_child_nodes(node):
            visit(child, guarded)

    for stmt in ast.parse(code).body:
        visit(stmt, False)
    return found


@pytest.mark.parametrize("stem", GEE_NOTEBOOKS)
def test_gee_notebook_exports_wait_for_the_run_switch(stem):
    code = _notebook_code(stem)
    assert "RUN_EXPORTS = False" in code
    assert _live_export_calls(code) == []


@pytest.mark.parametrize("stem", GEE_NOTEBOOKS)
def test_gee_notebook_initialises_the_expected_project(stem):
    import re
    projects = set(re.findall(r"ee\.Initialize\(project=[\"']([^\"']+)", _notebook_code(stem)))
    assert projects == {DEFAULT_EE_PROJECT}
