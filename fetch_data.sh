#!/usr/bin/env bash
# Fetch the derived-data archive from Zenodo and unpack it into ./data/.
# Reproduces all figures + headline numbers without the raw rasters.
set -euo pipefail

# Verify data/SHA256SUMS.txt (it covers data/inputs/ and data/derived/).
# A mismatch or a missing checksum file is an error.
verify_checksums() {
    local root="$1" sums_dir
    for sums_dir in "${root}"; do
        if [ -f "${sums_dir}/SHA256SUMS.txt" ]; then
            if ( cd "${sums_dir}" && sha256sum -c --quiet SHA256SUMS.txt ); then
                echo "checksums OK (${sums_dir}/SHA256SUMS.txt)"
                return 0
            fi
            echo "ERROR: checksum mismatch in ${sums_dir} (FAILED lines above)." >&2
            return 1
        fi
    done
    echo "ERROR: no SHA256SUMS.txt found under ${root}; the archive cannot be verified." >&2
    return 1
}

# Re-check an unpacked tree without downloading:
#   bash fetch_data.sh --verify data
# This checks the deposited state: run_all.sh rewrites data/derived/ in place,
# so after a run the check reports mismatches.
if [ "${1:-}" = "--verify" ]; then
    verify_checksums "${2:?usage: bash fetch_data.sh --verify <data dir>}"
    exit $?
fi

# Tier to fetch: derived (default, ≈60 MB download (~115 MB unpacked),
# reproduces all figures). The raw 1 km rasters are not deposited (third-party
# sources: 01_download/DATA_SOURCES.md). See data/README.md.
TIER="${1:-derived}"

# Deposited-bundle version. Override for a later revision:
#   ZENODO_VERSION=v7 bash fetch_data.sh
# The default must equal the BUNDLE_VERSION file inside the archive.
VERSION="${ZENODO_VERSION:-v7}"

case "$TIER" in
    derived) ARCHIVE="urban_land_projections_derived_${VERSION}.tar.gz" ;;
    raw)
        echo "ERROR: the raw 1 km rasters are not deposited. Download them from the" >&2
        echo "  sources in 01_download/DATA_SOURCES.md (steps: 01_download/RUNBOOK.md)." >&2
        exit 1
        ;;
    *)
        echo "ERROR: unknown tier '$TIER' (expected 'derived')." >&2
        echo "  usage: [ZENODO_RECORD=1234567] bash fetch_data.sh [derived]" >&2
        exit 1
        ;;
esac

# Zenodo record id. Fill it after deposit, or pass it at call time:
#   ZENODO_RECORD=1234567 bash fetch_data.sh [derived]
ZENODO_RECORD="${ZENODO_RECORD:-YYYYYYY}"
URL="https://zenodo.org/records/${ZENODO_RECORD}/files/${ARCHIVE}"

here="$(cd "$(dirname "$0")" && pwd)"   # repo root
dest="${here}/data"
mkdir -p "$dest"

# A Zenodo record id is numeric; the unfilled placeholder above is not.
case "$ZENODO_RECORD" in
    ''|*[!0-9]*)
        echo "ERROR: set ZENODO_RECORD to the numeric Zenodo record id (or edit this script)." >&2
        echo "  e.g.  ZENODO_RECORD=1234567 bash fetch_data.sh" >&2
        exit 1 ;;
esac

echo "Downloading ${URL}"
curl -fSL "$URL" -o "${dest}/${ARCHIVE}"

echo "Unpacking into ${dest}"
tar -xzf "${dest}/${ARCHIVE}" -C "$dest"
rm -f "${dest}/${ARCHIVE}"

# The archive holds inputs/, derived/ and the checksum/manifest files, so
# SHA256SUMS.txt lands in data/. A mismatch or a missing checksum file stops here.
verify_checksums "${dest}" || exit 1

cat <<'EOF'
Done. Layout you should see:
  data/inputs/03_Boundary_data/  World Bank ADM0 boundaries
  data/inputs/05_Grouping_data/  World Bank income and urban population tables
  data/inputs/12_Auxdata/        UN WPP population
  data/inputs/14_UrbanAtlas/     Urban Atlas class areas
  data/derived/02_groupings/ ... 09_supplementary_data/   one folder per stage
Next: bash run_all.sh   (PROJ_DATA_ROOT defaults to ./data/inputs, PROJ_OUT_ROOT to ./data/derived).
EOF
