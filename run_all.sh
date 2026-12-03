#!/usr/bin/env bash
# run_all.sh: run the analysis stage by stage, in folder order.
#
#   bash run_all.sh                 stages 06-09 from the deposited data in data/inputs + data/derived
#                                   (fetch it first: bash fetch_data.sh)
#   bash run_all.sh --full          stages 02-09 from the harmonized 1 km rasters
#                                   (see 01_download/RUNBOOK.md; hours; memory grows with PIPELINE_WORKERS)
#   bash run_all.sh --from 07 --to 07   one stage or a range (here: figures only)
#   bash run_all.sh --list          print the scripts that would run, then exit
#
# Stage 01_download is never run here: it needs provider accounts and ~300 GB of
# raw data, and its scripts are run by hand (01_download/RUNBOOK.md).
#
# Run order is the lexical order of the stage folders and of the scripts in
# them. A script whose name starts with a digit is a step; in 07_figures every
# ed*/fig*/si* script is a step; other .py files are helper modules. After each
# step its expected outputs (pipeline_config.STEP_EXPECTED_OUTPUTS) are checked.
# Stages 02-06 and 09 stop at the first failing step; stages 07 and 08 run every
# step and stop at the end of the stage if any failed.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PROJ_DATA_ROOT="${PROJ_DATA_ROOT:-$ROOT/data/inputs}"
export PROJ_OUT_ROOT="${PROJ_OUT_ROOT:-$ROOT/data/derived}"
export MPLBACKEND="${MPLBACKEND:-Agg}"
# A stray PAPER_SCOPE would switch the country set and the figure folders;
# a stray COUNTRY_TABLE would point the steps at another country table.
unset PAPER_SCOPE COUNTRY_TABLE

FROM=06
TO=09
LIST=0
PREFLIGHT_ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --full) FROM=02; PREFLIGHT_ARGS=(--full); shift ;;
        --from) FROM="${2:?--from needs a stage number}"; shift 2 ;;
        --to)   TO="${2:?--to needs a stage number}"; shift 2 ;;
        --list) LIST=1; shift ;;
        -h|--help) sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown argument: $1 (see bash run_all.sh --help)" >&2; exit 2 ;;
    esac
done
FROM=$(printf '%02d' "$((10#$FROM))")
TO=$(printf '%02d' "$((10#$TO))")
if [ "$FROM" -lt 2 ] || [ "$TO" -gt 9 ] || [ "$FROM" -gt "$TO" ]; then
    echo "stage range $FROM-$TO is outside 02-09" >&2
    exit 2
fi
# Stages 02-04 read the 1 km rasters; 05-09 read only the deposited tables.
if [ "$FROM" -lt 5 ] && [ "${#PREFLIGHT_ARGS[@]}" -eq 0 ]; then
    PREFLIGHT_ARGS=(--full)
fi

# ── Resolve the step scripts of every selected stage ──────────────────────
stage_scripts() {   # $1 = stage folder; prints its step scripts in run order
    local dir="$1" f base
    for f in "$dir"/*; do
        [ -f "$f" ] || continue
        base="$(basename "$f")"
        case "$base" in
            [0-9][0-9]_*.py|[0-9][0-9]_*.sh) echo "$f" ;;
            ed[0-9][0-9]_*.py|fig[0-9][0-9]_*.py|si[0-9][0-9]_*.py)
                [ "$dir" = "07_figures" ] && echo "$f" ;;
        esac
    done | LC_ALL=C sort
}

STAGES=()
ALL_SCRIPTS=()
for dir in $(ls -d [0-9][0-9]_*/ | tr -d / | LC_ALL=C sort); do
    num="${dir%%_*}"
    [ "$num" = "01" ] && continue
    if [ "$num" -lt "$FROM" ] || [ "$num" -gt "$TO" ]; then continue; fi
    scripts=$(stage_scripts "$dir")
    if [ -z "$scripts" ]; then
        echo "ERROR: stage folder $dir has no step scripts" >&2
        exit 1
    fi
    STAGES+=("$dir")
    while read -r s; do ALL_SCRIPTS+=("$s"); done <<< "$scripts"
done

if [ "$LIST" -eq 1 ]; then
    printf '%s\n' "${ALL_SCRIPTS[@]}"
    exit 0
fi

echo "=== urban-land-projections run_all.sh: stages $FROM-$TO ==="
echo "    PROJ_DATA_ROOT = $PROJ_DATA_ROOT"
echo "    PROJ_OUT_ROOT  = $PROJ_OUT_ROOT"
echo "    PYTHON         = $PYTHON"
echo

"$PYTHON" preflight.py "${PREFLIGHT_ARGS[@]}"
echo
# Every registered step of the selected stages must be on disk, and every step
# on disk must be registered: nothing is skipped silently.
"$PYTHON" -m urban_land_projections.check_outputs --plan "$FROM" "$TO" "${ALL_SCRIPTS[@]}"

run_step() {   # $1 = script path; returns non-zero on a failed run or missing outputs
    local f="$1" t0 t1 rc=0
    echo "--- $f ---"
    t0=$(date +%s)
    case "$f" in
        *.sh) bash "$f" || rc=$? ;;
        *)    "$PYTHON" "$f" || rc=$? ;;
    esac
    t1=$(date +%s)
    if [ "$rc" -ne 0 ]; then
        echo "[FAIL] $f (exit $rc, $((t1 - t0)) s)"
        return 1
    fi
    if ! "$PYTHON" -m urban_land_projections.check_outputs "$f"; then
        echo "[FAIL] $f (expected outputs missing)"
        return 1
    fi
    echo "[PASS] $f ($((t1 - t0)) s)"
}

PASS=0
for dir in "${STAGES[@]}"; do
    echo
    echo "=== Stage $dir ==="
    FAILED=()
    for f in "${ALL_SCRIPTS[@]}"; do
        [ "${f%%/*}" = "$dir" ] || continue
        if run_step "$f"; then
            PASS=$((PASS + 1))
        else
            FAILED+=("$f")
            case "$dir" in
                07_*|08_*) ;;   # collect, report at the end of the stage
                *) echo "Stopping: $dir needs every step to pass." >&2; exit 1 ;;
            esac
        fi
    done
    if [ "${#FAILED[@]}" -gt 0 ]; then
        echo "Stopping after $dir: ${#FAILED[@]} step(s) failed: ${FAILED[*]}" >&2
        exit 1
    fi
done

echo
echo "=== Done: $PASS step(s) passed, stages $FROM-$TO ==="
