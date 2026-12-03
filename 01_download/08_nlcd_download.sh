#!/bin/bash
#SBATCH --job-name=nlcd_download
# Partition is site-specific. Set it at submit time, e.g.:
#   sbatch --partition="${SLURM_PARTITION:-day}" 01_download/08_nlcd_download.sh
# Or export SBATCH_PARTITION.
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/nlcd_download_%j.txt
# ============================================================
# Download Annual NLCD Land Cover (1999–2024) from MRLC
#
# Source:  https://www.mrlc.gov/data/project/annual-nlcd
# Format: GeoTIFF, 30m, Albers Equal Area, CONUS
# Size:   ~1.3 GB per year (zipped), ~34 GB total
# Classes: 11-95 (urban land fraction uses 22-24)
#   21 = Developed, Open Space (<20% impervious; not counted)
#   22 = Developed, Low Intensity (20-49%)
#   23 = Developed, Medium Intensity (50-79%)
#   24 = Developed, High Intensity (>80%)
#
# Usage (from the repository root):
#   bash 01_download/08_nlcd_download.sh              # download all years
#   bash 01_download/08_nlcd_download.sh 2019 2021    # download specific years
#   sbatch 01_download/08_nlcd_download.sh            # submit as SLURM job
# ============================================================

set -euo pipefail

# Output dir: $NLCD_DIR, else <raw root>/12_Auxdata/08_NLCD, where the raw-data
# root is $PROJ_RAW_DATA_ROOT, else the parent of the input root ($PROJ_DATA_ROOT,
# default <repo>/data/inputs). Under sbatch the script runs from a spool copy,
# so the repository root is the folder sbatch was called from.
if [ -n "${SLURM_JOB_ID:-}" ]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
else
    REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
fi
DATA_ROOT="${PROJ_DATA_ROOT:-${REPO_ROOT}/data/inputs}"
RAW_ROOT="${PROJ_RAW_DATA_ROOT:-$(dirname "$DATA_ROOT")}"
OUT_DIR="${NLCD_DIR:-${RAW_ROOT}/12_Auxdata/08_NLCD}"
BASE_URL="https://www.mrlc.gov/downloads/sciweb1/shared/mrlc/data-bundles"
PATTERN="Annual_NLCD_LndCov_{YEAR}_CU_C1V1"

mkdir -p "$OUT_DIR"

# Years to download: all 1999-2024 or specific years from args
if [ $# -gt 0 ]; then
    YEARS=("$@")
else
    YEARS=($(seq 1999 2024))
fi

echo "============================================================"
echo "NLCD Annual Land Cover Download"
echo "  Output: $OUT_DIR"
echo "  Years:  ${YEARS[*]}"
echo "  Total:  ${#YEARS[@]} files (~$((${#YEARS[@]} * 1300 / 1024)) GB)"
echo "============================================================"
echo ""

DOWNLOADED=0
SKIPPED=0
FAILED=0

for YEAR in "${YEARS[@]}"; do
    FNAME="${PATTERN/\{YEAR\}/$YEAR}"
    ZIP_URL="${BASE_URL}/${FNAME}.zip"
    ZIP_FILE="${OUT_DIR}/${FNAME}.zip"
    TIF_FILE="${OUT_DIR}/${FNAME}.tif"

    # Skip if TIF already extracted
    if [ -f "$TIF_FILE" ]; then
        echo "[SKIP] $YEAR — TIF already exists ($(du -h "$TIF_FILE" | cut -f1))"
        SKIPPED=$((SKIPPED + 1))
        continue
    fi

    # Download if ZIP doesn't exist
    if [ ! -f "$ZIP_FILE" ]; then
        echo "[DOWN] $YEAR — downloading from MRLC..."
        if ! wget -q --show-progress -O "$ZIP_FILE" "$ZIP_URL"; then
            echo "[FAIL] $YEAR — download failed"
            rm -f "$ZIP_FILE"
            FAILED=$((FAILED + 1))
            continue
        fi
    fi

    # Extract TIF from ZIP
    echo "[EXTR] $YEAR — extracting..."
    if unzip -o -j "$ZIP_FILE" "*.tif" -d "$OUT_DIR" > /dev/null 2>&1; then
        # Rename to consistent pattern if needed
        EXTRACTED=$(find "$OUT_DIR" -name "*${YEAR}*.tif" -newer "$ZIP_FILE" | head -1)
        if [ -n "$EXTRACTED" ] && [ "$EXTRACTED" != "$TIF_FILE" ]; then
            mv "$EXTRACTED" "$TIF_FILE"
        fi
        echo "[OK]   $YEAR — $(du -h "$TIF_FILE" | cut -f1)"
        DOWNLOADED=$((DOWNLOADED + 1))

        # Remove ZIP to save space
        rm -f "$ZIP_FILE"
    else
        echo "[FAIL] $YEAR — extraction failed"
        FAILED=$((FAILED + 1))
    fi
done

echo ""
echo "============================================================"
echo "Summary: $DOWNLOADED downloaded, $SKIPPED skipped, $FAILED failed"
echo "Total disk: $(du -sh "$OUT_DIR" | cut -f1)"
echo "============================================================"
