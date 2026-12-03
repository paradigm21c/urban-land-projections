#!/usr/bin/env python3
"""
pipeline_config: paths, product dictionaries and shared constants.

Paths, product dictionaries,
model-mode inference, input validation, output-directory builder, GHS-POP
epoch snapping, and KG climate zone mappings.

No raster I/O; these only check the config data structures and pure functions.

Shared constants in pipeline_config:

- FUTURE_PRODUCTS_MAIN = the one-RCP-per-SSP main-analysis projection ensemble
  (7 families x 5 SSPs = 35).
- DEGENERATE_ENVELOPE_EPS = 1e-5, one value for the country table and Fig 5
  (Supplementary Methods S3: "scenario range width below 10-5").

Verifies that CURRENT_PRODUCTS in pipeline_config contains the full
set of 11 satellite product keys and no typos (e.g. GCL10 instead of GLC10).
"""

import importlib.util
import os
import sys
from pathlib import Path

import pytest

from urban_land_projections.pipeline_config import (
    CURRENT_PRODUCTS,
    DATA_ROOT,
    GHS_POP_EPOCHS,
    KG_MAIN_ZONES,
    KG_ZONE_ID,
    KNOWN_FUTURE_MODELS,
    TEMPLATE_TIF,
    ghspop_nearest_epoch,
    infer_future_mode,
    validate_inputs,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Helpers
_ON_HPC = DATA_ROOT.exists()

CANONICAL_PRODUCT_KEYS = {
    "C3S", "ESRI", "GHSL", "GISA", "LC100",
    "GISD30", "GLC10", "GLCFCS",
    "WSF_1985_2015", "WorldCover", "NLCD",
}

CANONICAL_MODEL_KEYS = {"CHEN", "GAO", "HE", "HOU", "HUANG", "LI", "ZHANG"}

VALID_MODES = {"binary01", "isa100", "prob01"}

VALID_MODE_PREFIXES = {"lulc:"}


# DATA_ROOT / TEMPLATE_TIF
@pytest.mark.skipif(not _ON_HPC, reason="DATA_ROOT not present on this machine")
def test_data_root_exists():
    assert DATA_ROOT.is_dir(), f"DATA_ROOT does not exist: {DATA_ROOT}"


def test_template_tif_path_format():
    """TEMPLATE_TIF must be an absolute path ending in .tif."""
    assert TEMPLATE_TIF.endswith(".tif"), (
        f"TEMPLATE_TIF should end with .tif, got: {TEMPLATE_TIF}"
    )
    assert os.path.isabs(TEMPLATE_TIF), (
        f"TEMPLATE_TIF should be an absolute path, got: {TEMPLATE_TIF}"
    )


# CURRENT_PRODUCTS
def test_current_products_count():
    assert len(CURRENT_PRODUCTS) == 11, (
        f"Expected 11 satellite products, got {len(CURRENT_PRODUCTS)}: "
        f"{sorted(CURRENT_PRODUCTS.keys())}"
    )


def test_current_products_keys():
    assert set(CURRENT_PRODUCTS.keys()) == CANONICAL_PRODUCT_KEYS, (
        f"Key mismatch.\n"
        f"  Missing : {CANONICAL_PRODUCT_KEYS - set(CURRENT_PRODUCTS.keys())}\n"
        f"  Extra   : {set(CURRENT_PRODUCTS.keys()) - CANONICAL_PRODUCT_KEYS}"
    )


def test_current_products_values_are_strings():
    for key, path in CURRENT_PRODUCTS.items():
        assert isinstance(path, str), (
            f"CURRENT_PRODUCTS['{key}'] is {type(path).__name__}, expected str"
        )


# KNOWN_FUTURE_MODELS
def test_known_future_models_count():
    assert len(KNOWN_FUTURE_MODELS) == 7, (
        f"Expected 7 model families, got {len(KNOWN_FUTURE_MODELS)}: "
        f"{sorted(KNOWN_FUTURE_MODELS.keys())}"
    )


def test_known_future_models_keys():
    assert set(KNOWN_FUTURE_MODELS.keys()) == CANONICAL_MODEL_KEYS, (
        f"Key mismatch.\n"
        f"  Missing : {CANONICAL_MODEL_KEYS - set(KNOWN_FUTURE_MODELS.keys())}\n"
        f"  Extra   : {set(KNOWN_FUTURE_MODELS.keys()) - CANONICAL_MODEL_KEYS}"
    )


def test_all_model_modes_are_valid():
    for model, mode in KNOWN_FUTURE_MODELS.items():
        is_plain = mode in VALID_MODES
        is_lulc = any(mode.startswith(p) for p in VALID_MODE_PREFIXES)
        assert is_plain or is_lulc, (
            f"Model '{model}' has unrecognised mode '{mode}'. "
            f"Valid plain modes: {VALID_MODES}; valid prefixes: {VALID_MODE_PREFIXES}"
        )


def test_lulc_modes_have_integer_class():
    """lulc:N modes must have an integer class code after the colon."""
    for model, mode in KNOWN_FUTURE_MODELS.items():
        if mode.startswith("lulc:"):
            class_str = mode.split(":")[1]
            assert class_str.isdigit(), (
                f"Model '{model}' has lulc mode '{mode}' but class '{class_str}' "
                "is not a valid integer"
            )


# infer_future_mode()
@pytest.mark.parametrize("prefix,expected", [
    # CHEN 2022 is a 7-class LULC product where class 6 = Urban; decoding it
    # as binary01 gives the water fraction instead of urban.
    ("CHEN_SSP2_2050", "lulc:6"),
    ("LI_SSP1_2030", "binary01"),
    ("HE_SSP3_2060", "isa100"),
    ("GAO_SSP5_2100", "prob01"),
    ("HUANG_SSP2_2050", "prob01"),
    ("HOU_SSP1_2030", "lulc:13"),
    ("ZHANG_SSP5_2100", "lulc:4"),
])
def test_infer_future_mode_known(prefix, expected):
    assert infer_future_mode(prefix) == expected


def test_infer_future_mode_case_insensitive():
    """The function uppercases the prefix, so lowercase input should work."""
    assert infer_future_mode("chen_SSP2_2050") == "lulc:6"


def test_infer_future_mode_unknown_raises():
    with pytest.raises(ValueError, match="Unrecognised future product prefix"):
        infer_future_mode("UNKNOWN_SSP2_2050")


def test_infer_future_mode_empty_raises():
    with pytest.raises((ValueError, IndexError)):
        infer_future_mode("")


# validate_inputs()
def test_validate_inputs_existing_paths(tmp_path):
    f1 = tmp_path / "a.tif"
    f2 = tmp_path / "b.tif"
    f1.touch()
    f2.touch()
    validate_inputs(str(f1), str(f2))


def test_validate_inputs_missing_raises():
    with pytest.raises(FileNotFoundError, match="Required input files not found"):
        validate_inputs("/nonexistent/path/fake_raster.tif")


def test_validate_inputs_partial_missing(tmp_path):
    f1 = tmp_path / "exists.tif"
    f1.touch()
    with pytest.raises(FileNotFoundError, match="Required input files not found"):
        validate_inputs(str(f1), "/nonexistent/missing.tif")


# ghspop_nearest_epoch()
@pytest.mark.parametrize("year,expected", [
    (1985, 1985),
    (1987, 1985),
    (1988, 1990),
    (2000, 2000),
    (2017, 2015),
    (2018, 2020),
    (2020, 2020),
    (2028, 2030),
    (2030, 2030),
    (2050, 2030),
])
def test_ghspop_nearest_epoch(year, expected):
    assert ghspop_nearest_epoch(year) == expected, (
        f"ghspop_nearest_epoch({year}) should be {expected}"
    )


def test_ghspop_epochs_are_sorted():
    assert GHS_POP_EPOCHS == sorted(GHS_POP_EPOCHS)


# KG_MAIN_ZONES
def test_kg_main_zones_covers_1_to_30():
    expected_classes = set(range(1, 31))
    actual_classes = set(KG_MAIN_ZONES.keys())
    assert actual_classes == expected_classes, (
        f"KG_MAIN_ZONES should cover classes 1-30.\n"
        f"  Missing: {expected_classes - actual_classes}\n"
        f"  Extra  : {actual_classes - expected_classes}"
    )


def test_kg_main_zones_values_are_five_zones():
    unique_zones = set(KG_MAIN_ZONES.values())
    assert len(unique_zones) == 5, (
        f"Expected 5 unique zones, got {len(unique_zones)}: {unique_zones}"
    )


def test_kg_zone_id_has_5_entries():
    assert len(KG_ZONE_ID) == 5, (
        f"Expected 5 entries in KG_ZONE_ID, got {len(KG_ZONE_ID)}"
    )


def test_kg_zone_id_keys_match_main_zones_values():
    zone_names_from_main = set(KG_MAIN_ZONES.values())
    zone_names_from_id = set(KG_ZONE_ID.keys())
    assert zone_names_from_main == zone_names_from_id, (
        f"KG_ZONE_ID keys should match KG_MAIN_ZONES values.\n"
        f"  MAIN values: {zone_names_from_main}\n"
        f"  ID keys    : {zone_names_from_id}"
    )


def test_kg_zone_id_values_are_1_to_5():
    assert set(KG_ZONE_ID.values()) == {1, 2, 3, 4, 5}


# is_scenario_product(): one RCP per SSP for the main analysis
class TestIsScenarioProduct:
    @pytest.mark.parametrize("product", [
        "CHEN_SSP1_RCP26", "HE_SSP1_RCP2.6", "HOU_SSP1_RCP2.6",
        "CHEN_SSP2_RCP45", "HE_SSP3_RCP7.0", "CHEN_SSP4_RCP34", "HOU_SSP4_RCP3.4",
        "CHEN_SSP5_RCP85", "HE_SSP5_RCP8.5",
        "GAO_SSP1", "LI_SSP4", "HUANG_SSP5", "ZHANG_SSP3",
    ])
    def test_kept(self, product):
        from urban_land_projections.pipeline_config import is_scenario_product
        assert is_scenario_product(product)

    @pytest.mark.parametrize("product", [
        "CHEN_SSP1_RCP19", "HE_SSP1_RCP1.9", "HOU_SSP4_RCP6.0", "CHEN_SSP4_RCP60",
        "CHEN_SSP5_RCP34", "HE_SSP5_RCP3.4", "NOT_A_PRODUCT",
    ])
    def test_dropped(self, product):
        from urban_land_projections.pipeline_config import is_scenario_product
        assert not is_scenario_product(product)

REPO = Path(__file__).resolve().parent.parent

CFG = REPO / "src" / "urban_land_projections" / "pipeline_config.py"


def _cfg():
    name = "_config_under_test"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, CFG)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def test_main_forecast_products_filter_the_full_list():
    c = _cfg()
    assert c.FUTURE_PRODUCTS_MAIN == {k: v for k, v in c.FUTURE_PRODUCTS.items()
                                      if c.is_scenario_product(k)}


def test_main_forecast_products_are_the_one_rcp_ensemble():
    c = _cfg()
    if not c.FUTURE_PRODUCTS:
        pytest.skip("projection stacks not on disk (FUTURE_DIR absent)")
    main = c.FUTURE_PRODUCTS_MAIN
    assert len(main) == len(c.MODEL_FAMILIES) * len(c.SCENARIO_RCP) == 35
    assert c.one_rcp_problems(list(main)) == []


def test_degenerate_envelope_eps_is_one_shared_value():
    assert _cfg().DEGENERATE_ENVELOPE_EPS == 1e-5

CANONICAL_KEYS = {
    "C3S",
    "ESRI",
    "GHSL",
    "GISA",
    "LC100",
    "GISD30",
    "GLC10",
    "GLCFCS",
    "WSF_1985_2015",
    "WorldCover",
    "NLCD",  # WSF_2015_2019 is not in the set (only 2 data points, anomalous)
}


def test_canonical_keys_present():
    assert set(CURRENT_PRODUCTS.keys()) == CANONICAL_KEYS, (
        f"Key mismatch.\n"
        f"  Expected : {sorted(CANONICAL_KEYS)}\n"
        f"  Got      : {sorted(CURRENT_PRODUCTS.keys())}\n"
        f"  Missing  : {CANONICAL_KEYS - set(CURRENT_PRODUCTS.keys())}\n"
        f"  Extra    : {set(CURRENT_PRODUCTS.keys()) - CANONICAL_KEYS}"
    )


def test_no_gcl10_typo():
    assert "GCL10" not in CURRENT_PRODUCTS, (
        "Typo detected: 'GCL10' found in CURRENT_PRODUCTS. Should be 'GLC10'."
    )


def test_all_paths_are_strings():
    for key, path in CURRENT_PRODUCTS.items():
        assert isinstance(path, str), (
            f"CURRENT_PRODUCTS['{key}'] is not a str: {type(path)}"
        )


if __name__ == "__main__":
    test_canonical_keys_present()
    test_no_gcl10_typo()
    test_all_paths_are_strings()
    print("All product key tests passed.")
