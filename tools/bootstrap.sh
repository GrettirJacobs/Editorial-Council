#!/usr/bin/env bash
# Council fresh-clone bootstrap (E / CV-7).
#
# Recreates each spine clerk's virtualenv from its pinned requirements.txt so a
# clean clone — at ANY path, not just ~/council — becomes runnable. The path
# layer (clerks/shared/paths.py) makes the code location-independent; this script
# makes the dependencies reproducible.
#
# Usage:
#   tools/bootstrap.sh             # create venvs + install for every spine clerk
#   tools/bootstrap.sh --force     # delete and rebuild existing venvs
#   tools/bootstrap.sh --check     # no install; just verify the layout + manifests
#
# Idempotent: an existing venv is reused (pip install is re-run, cheap on a warm
# cache) unless --force is given. Requires: python3 (>=3.12 recommended — the
# pins were frozen on 3.12) with the venv module.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CLERKS="$ROOT/clerks"

FORCE=0
CHECK=0
for arg in "$@"; do
  case "$arg" in
    --force) FORCE=1 ;;
    --check) CHECK=1 ;;
    *) echo "unknown arg: $arg" >&2; exit 2 ;;
  esac
done

# The 12 editorial-pipeline clerks (the release spine). Discovered as: any clerk
# dir under clerks/ carrying a requirements.txt. Kept explicit so a stray
# requirements.txt elsewhere can't pull a non-spine clerk into the release set.
SPINE=(
  annotation-clerk briefing-clerk character-clerk continuity-clerk
  manuscript-io-clerk outline-clerk pacing-clerk plot-clerk
  style-guide-clerk theme-clerk voice-clerk worldbuilding-clerk
)

echo "Council bootstrap — repo root: $ROOT"
command -v python3 >/dev/null || { echo "FATAL: python3 not found" >&2; exit 1; }
echo "  python3: $(python3 --version 2>&1)"

fail=0
for c in "${SPINE[@]}"; do
  d="$CLERKS/$c"
  req="$d/requirements.txt"
  if [[ ! -f "$req" ]]; then
    echo "  MISSING manifest: $c/requirements.txt" >&2; fail=1; continue
  fi
  if [[ "$CHECK" == 1 ]]; then
    echo "  ok   $c (manifest present)"; continue
  fi
  venv="$d/venv"
  if [[ "$FORCE" == 1 && -d "$venv" ]]; then rm -rf "$venv"; fi
  if [[ ! -d "$venv" ]]; then
    python3 -m venv "$venv"
  fi
  "$venv/bin/python3" -m pip install --quiet --upgrade pip
  "$venv/bin/python3" -m pip install --quiet -r "$req"
  echo "  ✓ $c"
done
# The orchestrator (pipeline.py) is the entrypoint a user actually runs. It is
# stdlib-only except for shared/contracts.py (Pydantic), so it needs its own
# provisioned interpreter too — otherwise `pipeline.py` raises
# ModuleNotFoundError: pydantic on a fresh clone (the EG-3 stranger-smoke gap).
orch="$CLERKS/pipeline-orchestrator"
if [[ ! -f "$orch/requirements.txt" ]]; then
  echo "  MISSING manifest: pipeline-orchestrator/requirements.txt" >&2; fail=1
elif [[ "$CHECK" == 1 ]]; then
  echo "  ok   pipeline-orchestrator (manifest present)"
else
  ovenv="$orch/venv"
  if [[ "$FORCE" == 1 && -d "$ovenv" ]]; then rm -rf "$ovenv"; fi
  if [[ ! -d "$ovenv" ]]; then python3 -m venv "$ovenv"; fi
  "$ovenv/bin/python3" -m pip install --quiet --upgrade pip
  "$ovenv/bin/python3" -m pip install --quiet -r "$orch/requirements.txt"
  echo "  ✓ pipeline-orchestrator"
fi

[[ "$fail" == 0 ]] || { echo "bootstrap: missing manifests above" >&2; exit 1; }

if [[ "$CHECK" == 1 ]]; then
  echo "Layout check passed (12 clerk manifests + orchestrator present). No venvs created."
  exit 0
fi

echo "Bootstrap complete. Smoke-check the orchestrator:"
echo "  $orch/venv/bin/python3 $orch/pipeline.py --help"
