"""Output checks used by run_all.sh (registry: pipeline_config.STEP_EXPECTED_OUTPUTS).

  python -m urban_land_projections.check_outputs <script> ...
      every listed script (path relative to the repository root) left its outputs
  python -m urban_land_projections.check_outputs --plan <first stage> <last stage> <script> ...
      the scripts about to run are exactly the registered scripts of those stages
      (a renamed or deleted step fails here instead of being skipped)

Exits non-zero and names what is missing.
"""
import sys
from pathlib import PurePosixPath

from urban_land_projections.pipeline_config import OUT_ROOT, STEP_EXPECTED_OUTPUTS, validate_step_outputs


def _stage(script: str) -> int:
    return int(PurePosixPath(script).parts[0].split("_", 1)[0])


def check_plan(first: int, last: int, scripts: list) -> int:
    planned = {PurePosixPath(s).as_posix() for s in scripts}
    registered = {k for k in STEP_EXPECTED_OUTPUTS if first <= _stage(k) <= last}
    missing = sorted(registered - planned)
    unknown = sorted(planned - registered)
    for s in missing:
        print(f"[plan] registered step not found on disk: {s}", file=sys.stderr)
    for s in unknown:
        print(f"[plan] script not registered in STEP_EXPECTED_OUTPUTS: {s}", file=sys.stderr)
    return 1 if (missing or unknown) else 0


def check_scripts(scripts: list) -> int:
    failed = 0
    for script in scripts:
        try:
            validate_step_outputs(script, OUT_ROOT)
            print(f"[outputs OK] {script}")
        except (FileNotFoundError, KeyError) as exc:
            print(f"[outputs MISSING] {exc}", file=sys.stderr)
            failed += 1
    return 1 if failed else 0


def main(argv: list) -> int:
    if not argv:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    if argv[0] == "--plan":
        if len(argv) < 3:
            print(__doc__.strip(), file=sys.stderr)
            return 2
        return check_plan(int(argv[1]), int(argv[2]), argv[3:])
    return check_scripts(argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
