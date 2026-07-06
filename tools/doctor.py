#!/usr/bin/env python3
"""``council doctor`` — fresh-machine preflight for the OSR council.

A thin *aggregator* over checks that already exist (``tools/bootstrap.sh
--check`` for the clerk manifests, the ``clerks/shared/paths.py`` layer, the
tiny ollama/minimax probes from ``pipeline.py``). It does NOT reimplement the
pipeline — it answers one question a newcomer asks: "is this checkout wired up
enough to turn a public-domain manuscript into an editorial brief?"

This is the human-facing front of the Phase-3 **EC-internal** exit-ladder rung
(Development_Plan §1). The *executable* green/red fitness function that runs the
real stranger smoke + the full test suite is ``council ci`` (tools/ec_internal.py);
``doctor`` is its preflight summary and is what a stranger runs first.

Deliberately stdlib-only (+ the paths layer) so it runs on a minimal clone with
no clerk venvs provisioned. Exit 0 iff no check is FAIL (WARN/INFO never fail).
"""
from __future__ import annotations

import json
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "clerks" / "shared"))
import paths  # noqa: E402

OK, WARN, FAIL, INFO = "OK", "WARN", "FAIL", "INFO"
_GLYPH = {OK: "✅", WARN: "⚠️ ", FAIL: "❌", INFO: "•"}


# --- individual checks (each returns (level, name, detail)) ------------------

def check_python() -> tuple[str, str, str]:
    v = sys.version_info
    lvl = OK if (v.major, v.minor) >= (3, 12) else FAIL
    return lvl, "python", f"{v.major}.{v.minor}.{v.micro} (need >=3.12)"


def check_path_layer() -> tuple[str, str, str]:
    roots = {"COUNCIL_ROOT": paths.COUNCIL_ROOT, "CLERKS_ROOT": paths.CLERKS_ROOT,
             "MANUSCRIPTS_ROOT": paths.MANUSCRIPTS_ROOT, "DOCS_ROOT": paths.DOCS_ROOT}
    missing = [k for k, p in roots.items() if not p.exists()]
    if missing:
        return FAIL, "path-layer", f"missing roots: {', '.join(missing)}"
    return OK, "path-layer", f"COUNCIL_ROOT={paths.COUNCIL_ROOT}"


def check_clerk_manifests() -> tuple[str, str, str]:
    script = ROOT / "tools" / "bootstrap.sh"
    if not script.exists():
        return FAIL, "clerk-manifests", "tools/bootstrap.sh missing"
    r = subprocess.run(["bash", str(script), "--check"],
                       capture_output=True, text=True, timeout=60)
    if r.returncode == 0:
        ok = sum(1 for ln in r.stdout.splitlines() if ln.strip().startswith("ok "))
        return OK, "clerk-manifests", f"{ok} spine manifests present"
    miss = [ln.strip() for ln in (r.stdout + r.stderr).splitlines()
            if "MISSING" in ln]
    return FAIL, "clerk-manifests", "; ".join(miss) or "bootstrap --check failed"


def check_registry() -> tuple[str, str, str]:
    reg = paths.DOCS_ROOT / "manuscript_corpus_registry.json"
    if not reg.exists():
        # The public export ships no docs/ corpus registry and needs none — a
        # stranger runs on their own manuscripts (WARN, not FAIL).
        return WARN, "registry", f"{reg.name} absent (optional — no corpus registry in this checkout)"
    try:
        d = json.loads(reg.read_text())
    except json.JSONDecodeError as exc:
        return FAIL, "registry", f"invalid JSON: {exc}"
    works = d.get("manuscripts")
    if not isinstance(works, list) or not works:
        return FAIL, "registry", "no 'manuscripts' list"
    split = (d.get("_meta") or {}).get("split_actual")
    return OK, "registry", f"{len(works)} works" + (f"; ML split {split}" if split else "")


def check_bundled_pd_work() -> tuple[str, str, str]:
    """A bundled PD source is what EC-internal turns into a brief end-to-end."""
    src = paths.MANUSCRIPTS_ROOT / "dorian_gray" / "source.txt"
    if src.exists() and src.stat().st_size > 0:
        return OK, "bundled-pd-work", "manuscripts/dorian_gray/source.txt"
    return FAIL, "bundled-pd-work", "manuscripts/dorian_gray/source.txt missing/empty"


def _ollama_reachable(timeout: float = 2.0) -> bool:
    # Canonical copy lives in pipeline.py:_ollama_reachable; duplicated as ~6
    # stdlib lines so doctor needn't import the orchestrator on a minimal clone.
    import os
    url = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11435").rstrip("/")
    try:
        with urllib.request.urlopen(f"{url}/api/tags", timeout=timeout):
            return True
    except (urllib.error.URLError, OSError):
        return False


def _minimax_key_available() -> bool:
    import os
    if os.environ.get("MINIMAX_API_KEY"):
        return True
    creds = paths.CREDENTIALS_FILE
    mio_env = paths.CLERKS_ROOT / "manuscript-io-clerk" / ".env"
    for f in (creds, mio_env):
        if f.exists():
            for line in f.read_text().splitlines():
                if line.strip().startswith("MINIMAX_API_KEY=") and line.split("=", 1)[1].strip():
                    return True
    return False


def check_inference_backend() -> tuple[str, str, str]:
    """Need at least one way to run inference: a reachable Ollama (local/Spark)
    or a MiniMax key (cloud eval backend). Neither = WARN (layout still
    inspectable, but no run will complete)."""
    ollama = _ollama_reachable()
    minimax = _minimax_key_available()
    if ollama:
        return OK, "inference", "local Ollama reachable"
    if minimax:
        return OK, "inference", "MiniMax key present (cloud eval backend)"
    return WARN, "inference", "no Ollama at OLLAMA_URL and no MiniMax key — no run will complete"


CHECKS = [check_python, check_path_layer, check_clerk_manifests,
          check_registry, check_bundled_pd_work, check_inference_backend]


def run_checks() -> list[tuple[str, str, str]]:
    return [c() for c in CHECKS]


def main(argv: list[str] | None = None) -> int:
    results = run_checks()
    print("council doctor — OSR preflight\n")
    for lvl, name, detail in results:
        print(f"  {_GLYPH[lvl]} {name:<16} {detail}")
    fails = [r for r in results if r[0] == FAIL]
    warns = [r for r in results if r[0] == WARN]
    print()
    if fails:
        print(f"❌ {len(fails)} check(s) failed — not operational. "
              f"Fix the above, then re-run `council doctor`.")
        return 1
    if warns:
        print(f"⚠️  preflight OK with {len(warns)} warning(s) — layout is sound; "
              f"resolve warnings before expecting a full run.")
        return 0
    print("✅ preflight green — the checkout is wired to run.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
