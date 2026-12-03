#!/usr/bin/env python3
"""
pipeline_utils: decoders, the forecast-stack nodata rule and band years.

All tests use in-memory numpy arrays, no raster I/O.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from urban_land_projections.pipeline_utils import (
    band_years,
    decode_future,
    decode_int10000,
    forecast_stack_nodata,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# decode_int10000
class TestDecodeInt10000:
    """decode_int10000: integer 0..10000 -> float32 fraction.

    Default: negative values and values > 10000 are NaN; zero is preserved
    as 0.0 (legitimate zero-urban pixel). Callers that want zero read as
    nodata pass ``nodata=0``.
    """

    def test_valid_range_1_to_10000(self):
        arr = np.array([1, 5000, 10000], dtype=np.int16)
        result = decode_int10000(arr)
        expected = np.array([0.0001, 0.5, 1.0], dtype=np.float32)
        np.testing.assert_allclose(result, expected, rtol=1e-5)

    def test_zero_preserved_by_default(self):
        """Legitimate zero-urban pixel stays 0.0."""
        arr = np.array([0], dtype=np.int16)
        result = decode_int10000(arr)
        np.testing.assert_allclose(result, [0.0])

    def test_zero_becomes_nan_when_nodata_is_zero(self):
        """Zero as nodata is opt-in via ``nodata=0``."""
        arr = np.array([0, 5000], dtype=np.int16)
        result = decode_int10000(arr, nodata=0)
        assert np.isnan(result[0])
        np.testing.assert_allclose(result[1], 0.5, rtol=1e-5)

    def test_custom_nodata_sentinel(self):
        """Arbitrary nodata sentinel (e.g. -9999) maps to NaN."""
        arr = np.array([-9999, 0, 5000], dtype=np.int32)
        result = decode_int10000(arr, nodata=-9999)
        assert np.isnan(result[0])
        np.testing.assert_allclose(result[1], 0.0)
        np.testing.assert_allclose(result[2], 0.5, rtol=1e-5)

    def test_negative_values_become_nan(self):
        arr = np.array([-1, -100, -32768], dtype=np.int16)
        result = decode_int10000(arr)
        assert np.all(np.isnan(result)), "All negative values should be NaN"

    def test_above_10000_becomes_nan(self):
        arr = np.array([10001, 20000, 32767], dtype=np.int16)
        result = decode_int10000(arr)
        assert np.all(np.isnan(result)), "Values > 10000 should be NaN"

    def test_output_dtype_is_float32(self):
        arr = np.array([5000], dtype=np.int16)
        result = decode_int10000(arr)
        assert result.dtype == np.float32

    def test_preserves_shape(self):
        arr = np.ones((3, 4), dtype=np.int16) * 5000
        result = decode_int10000(arr)
        assert result.shape == (3, 4)

    def test_boundary_10000(self):
        arr = np.array([10000], dtype=np.int16)
        result = decode_int10000(arr)
        np.testing.assert_allclose(result, [1.0], rtol=1e-5)

    def test_boundary_1(self):
        arr = np.array([1], dtype=np.int16)
        result = decode_int10000(arr)
        np.testing.assert_allclose(result, [0.0001], rtol=1e-5)

    def test_mixed_valid_and_invalid_default(self):
        """Default: zero preserved, negatives + >10000 are NaN."""
        arr = np.array([-1, 0, 1, 5000, 10000, 10001], dtype=np.int16)
        result = decode_int10000(arr)
        assert np.isnan(result[0])  # -1
        np.testing.assert_allclose(result[1], 0.0)                # 0 preserved
        np.testing.assert_allclose(result[2], 0.0001, rtol=1e-5)  # 1
        np.testing.assert_allclose(result[3], 0.5, rtol=1e-5)     # 5000
        np.testing.assert_allclose(result[4], 1.0, rtol=1e-5)     # 10000
        assert np.isnan(result[5])  # 10001


# decode_future: binary01
class TestDecodeFutureBinary01:
    def test_zero_and_one(self):
        arr = np.array([0, 1], dtype=np.int8)
        result = decode_future(arr, "binary01")
        np.testing.assert_allclose(result, [0.0, 1.0])

    def test_negative_becomes_nan(self):
        arr = np.array([-1], dtype=np.int8)
        result = decode_future(arr, "binary01")
        assert np.isnan(result[0])

    def test_above_one_becomes_nan(self):
        arr = np.array([2, 5], dtype=np.int8)
        result = decode_future(arr, "binary01")
        assert np.all(np.isnan(result))

    def test_output_dtype_float32(self):
        arr = np.array([0, 1], dtype=np.int8)
        result = decode_future(arr, "binary01")
        assert result.dtype == np.float32


# decode_future: isa100
class TestDecodeFutureIsa100:
    def test_zero(self):
        arr = np.array([0], dtype=np.int16)
        result = decode_future(arr, "isa100")
        np.testing.assert_allclose(result, [0.0])

    def test_fifty(self):
        arr = np.array([50], dtype=np.int16)
        result = decode_future(arr, "isa100")
        np.testing.assert_allclose(result, [0.5])

    def test_hundred(self):
        arr = np.array([100], dtype=np.int16)
        result = decode_future(arr, "isa100")
        np.testing.assert_allclose(result, [1.0])

    def test_above_100_becomes_nan(self):
        """Values > 100 scale to > 1.0 and are then set to NaN."""
        arr = np.array([101, 200], dtype=np.int16)
        result = decode_future(arr, "isa100")
        assert np.all(np.isnan(result))

    def test_negative_becomes_nan(self):
        arr = np.array([-10], dtype=np.int16)
        result = decode_future(arr, "isa100")
        assert np.isnan(result[0])


# decode_future: prob01
class TestDecodeFutureProb01:
    def test_valid_range(self):
        arr = np.array([0.0, 0.5, 1.0], dtype=np.float32)
        result = decode_future(arr, "prob01")
        np.testing.assert_allclose(result, [0.0, 0.5, 1.0])

    def test_negative_becomes_nan(self):
        arr = np.array([-0.1], dtype=np.float32)
        result = decode_future(arr, "prob01")
        assert np.isnan(result[0])

    def test_above_one_becomes_nan(self):
        arr = np.array([1.01], dtype=np.float32)
        result = decode_future(arr, "prob01")
        assert np.isnan(result[0])


# decode_future: lulc:N
class TestDecodeFutureLulc:
    def test_lulc_13_urban_class(self):
        arr = np.array([0, 5, 13, 13, 1], dtype=np.int8)
        result = decode_future(arr, "lulc:13")
        np.testing.assert_allclose(result, [0.0, 0.0, 1.0, 1.0, 0.0])

    def test_lulc_4_urban_class(self):
        arr = np.array([1, 2, 3, 4, 5, 6], dtype=np.int8)
        result = decode_future(arr, "lulc:4")
        np.testing.assert_allclose(result, [0.0, 0.0, 0.0, 1.0, 0.0, 0.0])

    def test_lulc_non_finite_becomes_nan(self):
        """Float inputs: NaN in arr propagates to NaN in result."""
        arr = np.array([np.nan, 13], dtype=np.float32)
        result = decode_future(arr, "lulc:13")
        assert np.isnan(result[0])
        np.testing.assert_allclose(result[1], 1.0)

    def test_lulc_integer_nodata_becomes_nan(self):
        """Integer LULC with ``nodata`` param: sentinel maps to NaN, not 0."""
        arr = np.array([255, 0, 13, 13], dtype=np.uint8)
        result = decode_future(arr, "lulc:13", nodata=255)
        assert np.isnan(result[0])                     # 255 sentinel
        np.testing.assert_allclose(result[1], 0.0)     # 0 = non-urban class
        np.testing.assert_allclose(result[2:], [1.0, 1.0])

    def test_lulc_integer_no_nodata_preserves_zeros(self):
        """Without ``nodata``, non-urban ints map to 0.0 (the default)."""
        arr = np.array([0, 5, 13], dtype=np.uint8)
        result = decode_future(arr, "lulc:13")
        np.testing.assert_allclose(result, [0.0, 0.0, 1.0])

    def test_lulc_output_dtype_float32(self):
        arr = np.array([4, 0], dtype=np.int8)
        result = decode_future(arr, "lulc:4")
        assert result.dtype == np.float32


# forecast_stack_nodata — template-inherited nodata=0 on 1-km projection stacks
class TestForecastStackNodata:
    """02_Future stacks inherit nodata=0 from the WorldCover template, which
    collides with legitimate non-urban zeros."""

    @pytest.mark.parametrize("nd", [0, 0.0, None])
    def test_zero_or_missing_sentinel_is_dropped(self, nd):
        assert forecast_stack_nodata(nd) is None

    @pytest.mark.parametrize("nd", [255, 127, -128, -3.4028230607370965e38])
    def test_real_sentinels_are_kept(self, nd):
        assert forecast_stack_nodata(nd) == float(nd)

    def test_nan_sentinel_is_kept(self):
        assert np.isnan(forecast_stack_nodata(float("nan")))

    @pytest.mark.parametrize("mode,arr", [
        ("binary01", np.array([0, 1, 0], dtype=np.float32)),
        ("prob01", np.array([0.0, 0.4, 0.0], dtype=np.float32)),
        ("isa100", np.array([0, 40, 0], dtype=np.float32)),
    ])
    def test_zero_urban_pixels_survive_decode(self, mode, arr):
        """Stack nodata 0.0 must not turn non-urban pixels into NaN."""
        result = decode_future(arr, mode, nodata=forecast_stack_nodata(0.0))
        assert np.isfinite(result).all()
        np.testing.assert_allclose(result[[0, 2]], [0.0, 0.0])

    def test_raw_template_nodata_would_drop_zeros(self):
        """Documents the hazard the helper guards against."""
        arr = np.array([0, 1, 0], dtype=np.float32)
        result = decode_future(arr, "binary01", nodata=0.0)
        assert np.isnan(result[[0, 2]]).all()


# band_years
class TestBandYears:
    def _make_mock_src(self, descriptions):
        """Create a mock rasterio DatasetReader with given band descriptions."""
        mock = MagicMock()
        mock.count = len(descriptions)
        mock.descriptions = tuple(descriptions)
        return mock

    def test_basic_year_extraction(self):
        src = self._make_mock_src(["C3S_1992", "C3S_1993", "C3S_1994"])
        result = band_years(src)
        assert result == [1992, 1993, 1994]

    def test_unparseable_returns_minus_one(self):
        src = self._make_mock_src(["band_one", "no_year_here"])
        result = band_years(src)
        assert result == [-1, -1]

    def test_mixed_parseable_and_unparseable(self):
        src = self._make_mock_src(["GHSL_2000", "unknown", "GHSL_2010"])
        result = band_years(src)
        assert result == [2000, -1, 2010]

    def test_none_description_returns_minus_one(self):
        src = self._make_mock_src([None, "C3S_2020"])
        result = band_years(src)
        assert result == [-1, 2020]

    def test_result_length_matches_band_count(self):
        src = self._make_mock_src(["a_2000", "b_2001", "c_2002", "d_2003"])
        result = band_years(src)
        assert len(result) == 4

    def test_empty_source(self):
        src = self._make_mock_src([])
        result = band_years(src)
        assert result == []

    def test_description_with_multiple_years_takes_first(self):
        """The regex finds the first 4-digit sequence."""
        src = self._make_mock_src(["GHSL_2000_to_2010"])
        result = band_years(src)
        assert result == [2000]


def test_no_release_test_module_is_skipped_wholesale():
    """No test module skips itself wholesale: a module-level skip hides a
    whole test module and shows up only as '1 skipped' in every run."""
    token = "allow_module_level" + "=True"
    here = Path(__file__).resolve()
    offenders = [p.name for p in sorted(here.parent.glob("test_*.py"))
                 if p != here and token in p.read_text(encoding="utf-8")]
    assert offenders == []
