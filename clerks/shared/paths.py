"""Council path layer (E / CV-6) — the single source of truth for repo-relative
locations, so a fresh clone runs from *any* directory, not just ``~/council``.

The defaults are **computed from this file's own location** — this module lives
at ``<COUNCIL_ROOT>/clerks/shared/paths.py``, so ``parents[2]`` is the repo root
regardless of where the tree was cloned. Every default is overridable by an
environment variable for unusual deployments (split manuscript storage, a
relocated queue, container layouts, …).

The orchestrator (``pipeline.py``) exports ``COUNCIL_ROOT`` + ``MANUSCRIPTS_ROOT``
into the subprocess environment so every clerk it spawns inherits a consistent
root without each clerk needing to recompute it.

Pure stdlib; no internal imports — importable both as ``from shared import paths``
(repo-root tooling, ``clerks/`` on ``sys.path``) and as ``import paths``
(sibling clerks that put ``clerks/shared`` on ``sys.path``).
"""
import os
from pathlib import Path


def _env_path(var: str, default: Path) -> Path:
    """Resolve ``var`` from the environment (``~`` expanded), else ``default``."""
    val = os.environ.get(var)
    return Path(val).expanduser() if val else default


# Repo root: <root>/clerks/shared/paths.py -> parents[2] == <root>.
COUNCIL_ROOT = _env_path("COUNCIL_ROOT", Path(__file__).resolve().parents[2])

# In-repo trees.
CLERKS_ROOT = _env_path("CLERKS_ROOT", COUNCIL_ROOT / "clerks")
MANUSCRIPTS_ROOT = _env_path("MANUSCRIPTS_ROOT", COUNCIL_ROOT / "manuscripts")
DOCS_ROOT = _env_path("COUNCIL_DOCS_ROOT", COUNCIL_ROOT / "docs")

# Private (non-PD) manuscript corpus — the family / the restricted tier manuscripts and their
# derived analysis, SEGREGATED out of the public-bound tracked tree (Phase-3 data
# segregation). The default is a path OUTSIDE the repo so a stray ``git add .``
# can never re-track it; override with ``MANUSCRIPT_ROOT``. Resolution FAILS CLOSED
# by construction: a reader of this root gets an out-of-repo path, so a missing
# private corpus raises naturally (FileNotFoundError) instead of silently reading a
# bundled in-tree copy — which would defeat the segregation. The public OSS fork
# never sets ``MANUSCRIPT_ROOT`` and never carries this content.
PRIVATE_MANUSCRIPT_ROOT = _env_path("MANUSCRIPT_ROOT", Path.home() / "council-data")


def private_manuscript_dir(slug: str) -> Path:
    """Directory of a private (non-PD) manuscript under ``$MANUSCRIPT_ROOT``.

    Returns ``PRIVATE_MANUSCRIPT_ROOT / slug`` — a pure path join; existence is the
    caller's concern (read-time ``FileNotFoundError`` is the fail-closed signal).
    Callers must NOT hardcode the private corpus path; routing through here keeps
    the spelled-out family path out of every tracked source file (the leak the
    Phase-3 segregation removes)."""
    return PRIVATE_MANUSCRIPT_ROOT / slug

# Sibling council-queue checkout (optional — a fresh clone may not have it; the
# orchestrator skips queue escalation gracefully when this path is absent).
QUEUE_CLI = _env_path("COUNCIL_QUEUE_CLI", Path.home() / "council-queue" / "queue")

# User-home runtime config (XDG-style; not in the repo). Overridable so a
# packaged deploy can point at a managed secrets location.
OPENCLAW_CONFIG_DIR = _env_path(
    "OPENCLAW_CONFIG_DIR", Path.home() / ".config" / "openclaw")
CREDENTIALS_FILE = _env_path(
    "COUNCIL_CREDENTIALS_FILE", OPENCLAW_CONFIG_DIR / "credentials.env")
BOT_TOKENS_FILE = _env_path(
    "COUNCIL_BOT_TOKENS_FILE", OPENCLAW_CONFIG_DIR / "bot_tokens.json")


def export_env() -> None:
    """Publish the resolved roots into ``os.environ`` so spawned clerk
    subprocesses inherit a consistent layout. Idempotent; called by the
    orchestrator before it runs any stage."""
    os.environ.setdefault("COUNCIL_ROOT", str(COUNCIL_ROOT))
    os.environ.setdefault("MANUSCRIPTS_ROOT", str(MANUSCRIPTS_ROOT))
    os.environ.setdefault("CLERKS_ROOT", str(CLERKS_ROOT))


# --- Manuscript directory resolution -------------------------------
# Works are organised into category subfolders (``01_OC_*`` / ``02_IC_*`` / …)
# and named ``<copyright>_<form>_<author>_<title>`` — "the name is the address".
# A work's category folder is derivable from its leading ``OC_``/``IC_`` token,
# so resolution needs no mapping table. This resolver also keeps OLD references
# working (flat layout, short legacy slugs) so the migration can't strand a
# caller — that is the whole point: one lookup, fewer path mistakes.
import re as _re  # local alias; keeps the module's public surface stdlib-only

_CATEGORY_BY_PREFIX = {"OC": "_OC_", "IC": "_IC_", "JP": "_JP_", "TM": "_TM_"}
# Subdirs under manuscripts/ that are NOT manuscripts. The ``*/slug`` glob below
# must never resolve a work into one of these —: a slug colliding with a
# ``gold_claim_bank/<slug>`` dir made the fetch-drainer deposit into it and
# clobber gitignored offset-basis source files. Category folders (``NN_OC_*``)
# are matched separately above and are unaffected.
_INFRA_DIRS = {"gold_claim_bank", "workset", "silver_corpus", "_removed_duplicates"}
_legacy_alias_cache: dict | None = None


def _category_folder(mid: str, root: Path):
    """Return the category subfolder a new-convention slug belongs in
    (e.g. ``OC_novel_…`` -> the ``NN_OC_*`` dir), or ``None``."""
    token = _CATEGORY_BY_PREFIX.get(mid.split("_", 1)[0])
    if not token:
        return None
    for d in sorted(root.glob(f"*{token}*")):
        if d.is_dir():
            return d.name
    return None


def _legacy_aliases() -> dict:
    """``{legacy_slug: canonical_slug}`` from the registries; cached. Best-effort
    — a missing/garbled registry just yields no aliases (never raises)."""
    global _legacy_alias_cache
    if _legacy_alias_cache is not None:
        return _legacy_alias_cache
    import json
    aliases: dict = {}
    for name in ("manuscript_corpus_registry.json",
                 "manuscript_corpus_registry_restricted_tier.json"):
        try:
            data = json.loads((DOCS_ROOT / name).read_text())
            for m in data.get("manuscripts", []):
                legacy, slug = m.get("legacy_slug"), m.get("slug")
                if legacy and slug:
                    aliases[legacy] = slug
        except Exception:
            continue
    _legacy_alias_cache = aliases
    return aliases


def resolve_manuscript_dir(manuscript_id: str, root: Path | None = None) -> Path:
    """Locate a manuscript's directory regardless of layout.

    Order: (1) flat ``root/<id>`` (test fixtures + unmigrated works);
    (2) name-is-address ``root/<category>/<id>`` for ``OC_``/``IC_`` slugs;
    (3) glob any one-level subfolder; (4) legacy-slug alias via the registry.
    Falls back to the *intended* convention path (so a not-yet-created work
    resolves to where it should be written). Never raises."""
    root = root if root is not None else MANUSCRIPTS_ROOT
    flat = root / manuscript_id
    if flat.exists():
        return flat
    cat = _category_folder(manuscript_id, root)
    if cat and (root / cat / manuscript_id).exists():
        return root / cat / manuscript_id
    hits = [h for h in sorted(root.glob(f"*/{manuscript_id}"))
            if h.parent.name not in _INFRA_DIRS]
    if hits:
        return hits[0]
    canon = _legacy_aliases().get(manuscript_id)
    if canon and canon != manuscript_id:
        return resolve_manuscript_dir(canon, root)
    return (root / cat / manuscript_id) if cat else flat
