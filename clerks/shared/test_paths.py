#!/usr/bin/env python3
"""Unit tests for the Council path layer helpers (clerks/shared/paths.py).

Scope: the UNIT behavior of the small helpers — ``_env_path`` (env-var override
+ ``~`` expansion + falsy fall-through), ``_category_folder`` (the actual
``OC``/``IC``/``JP``/``TM`` prefix tokens), ``_legacy_aliases`` (registry load,
module-level caching, graceful fallback on a missing/garbled registry),
``export_env`` (idempotent ``setdefault``), and ``private_manuscript_dir``
(fail-closed out-of-repo default). The corpus-level scenarios of
``resolve_manuscript_dir`` are already covered by
``clerks/pipeline-orchestrator/test_pipeline.py::TestManuscriptResolver`` and are
NOT duplicated here.

Hermetic: every test uses a TemporaryDirectory and/or ``patch.dict(os.environ)``
and restores any monkeypatched module constant in ``finally``/``tearDown``. It
never touches the real ``~/council-data`` or mutates the real environment.

Run: python3 test_paths.py
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402


class TestEnvPath(unittest.TestCase):
    """``_env_path(var, default)`` — env override, ``~`` expansion, falsy fall-through."""

    DEFAULT = Path("/some/default/location")

    def test_unset_returns_default(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PATHS_TEST_VAR", None)
            self.assertEqual(paths._env_path("PATHS_TEST_VAR", self.DEFAULT), self.DEFAULT)

    def test_set_overrides_default(self):
        with mock.patch.dict(os.environ, {"PATHS_TEST_VAR": "/override/here"}):
            self.assertEqual(paths._env_path("PATHS_TEST_VAR", self.DEFAULT),
                             Path("/override/here"))

    def test_tilde_is_expanded(self):
        with mock.patch.dict(os.environ, {"PATHS_TEST_VAR": "~/sub/dir"}):
            got = paths._env_path("PATHS_TEST_VAR", self.DEFAULT)
            self.assertEqual(got, Path.home() / "sub" / "dir")
            self.assertNotIn("~", str(got))

    def test_empty_string_falls_through_to_default(self):
        # "" is falsy -> the override is ignored and the default wins. This is the
        # fail-safe that keeps an accidentally-blank export from blanking a root.
        with mock.patch.dict(os.environ, {"PATHS_TEST_VAR": ""}):
            self.assertEqual(paths._env_path("PATHS_TEST_VAR", self.DEFAULT), self.DEFAULT)

    def test_returns_path_instance_for_default_str(self):
        # default is returned untouched (already a Path); override is wrapped in Path.
        with mock.patch.dict(os.environ, {"PATHS_TEST_VAR": "relative/path"}):
            got = paths._env_path("PATHS_TEST_VAR", self.DEFAULT)
            self.assertIsInstance(got, Path)
            self.assertEqual(got, Path("relative/path"))


class TestCategoryFolder(unittest.TestCase):
    """``_category_folder(mid, root)`` — leading-token -> ``NN_<TOKEN>_*`` subdir."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        # One dir per real prefix token (the convention's NN_<TOKEN>_* layout).
        (self.root / "01_OC_Out_Copyright_Manuscripts").mkdir()
        (self.root / "02_IC_In_Copyright_Manuscripts").mkdir()
        (self.root / "03_JP_private_manuscripts").mkdir()
        (self.root / "04_TM_Team_Manuscripts").mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def test_oc_prefix(self):
        self.assertEqual(paths._category_folder("OC_novel_london_cotw", self.root),
                         "01_OC_Out_Copyright_Manuscripts")

    def test_ic_prefix(self):
        self.assertEqual(paths._category_folder("IC_novel_someone_title", self.root),
                         "02_IC_In_Copyright_Manuscripts")

    def test_jp_prefix(self):
        self.assertEqual(paths._category_folder("JP_novel_private_grey", self.root),
                         "03_JP_private_manuscripts")

    def test_tm_prefix(self):
        self.assertEqual(paths._category_folder("TM_short_team_thing", self.root),
                         "04_TM_Team_Manuscripts")

    def test_unknown_prefix_returns_none(self):
        # A slug whose leading token isn't a known category yields None.
        self.assertIsNone(paths._category_folder("ZZ_novel_unknown", self.root))

    def test_no_underscore_token_returns_none(self):
        # split("_", 1)[0] of a bare token that isn't a category key -> None.
        self.assertIsNone(paths._category_folder("flatworkname", self.root))

    def test_no_matching_dir_returns_none(self):
        # Known prefix, but no matching category dir present on disk -> None.
        empty = tempfile.TemporaryDirectory()
        try:
            self.assertIsNone(paths._category_folder("OC_x", Path(empty.name)))
        finally:
            empty.cleanup()

    def test_picks_first_sorted_match(self):
        # Two dirs both match *_OC_*; sorted() makes the choice deterministic.
        other = tempfile.TemporaryDirectory()
        try:
            r = Path(other.name)
            (r / "09_OC_Late").mkdir()
            (r / "01_OC_Early").mkdir()
            self.assertEqual(paths._category_folder("OC_x", r), "01_OC_Early")
        finally:
            other.cleanup()


class TestLegacyAliases(unittest.TestCase):
    """``_legacy_aliases()`` — registry load, caching, graceful missing/garbled."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.docs = Path(self.tmp.name)
        self._orig_docs = paths.DOCS_ROOT
        self._orig_cache = paths._legacy_alias_cache
        paths.DOCS_ROOT = self.docs
        paths._legacy_alias_cache = None  # start from a clean cache each test

    def tearDown(self):
        paths.DOCS_ROOT = self._orig_docs
        paths._legacy_alias_cache = self._orig_cache
        self.tmp.cleanup()

    def _write_registry(self, name, payload):
        import json
        (self.docs / name).write_text(json.dumps(payload))

    def test_loads_legacy_to_canonical_mapping(self):
        self._write_registry("manuscript_corpus_registry.json", {
            "manuscripts": [{"slug": "OC_novel_london_cotw", "legacy_slug": "cotw"}]})
        self.assertEqual(paths._legacy_aliases(), {"cotw": "OC_novel_london_cotw"})

    def test_merges_both_registry_files(self):
        self._write_registry("manuscript_corpus_registry.json", {
            "manuscripts": [{"slug": "OC_a", "legacy_slug": "a_old"}]})
        self._write_registry("manuscript_corpus_registry_restricted_tier.json", {
            "manuscripts": [{"slug": "JP_b", "legacy_slug": "b_old"}]})
        self.assertEqual(paths._legacy_aliases(),
                         {"a_old": "OC_a", "b_old": "JP_b"})

    def test_missing_registry_yields_empty_no_raise(self):
        # No files written at all -> empty dict, never raises (the fail-soft path).
        self.assertEqual(paths._legacy_aliases(), {})

    def test_garbled_registry_yields_empty_no_raise(self):
        (self.docs / "manuscript_corpus_registry.json").write_text("{not json at all")
        self.assertEqual(paths._legacy_aliases(), {})

    def test_entry_missing_slug_or_legacy_is_skipped(self):
        self._write_registry("manuscript_corpus_registry.json", {"manuscripts": [
            {"slug": "OC_has_no_legacy"},            # no legacy_slug -> skip
            {"legacy_slug": "orphan_no_slug"},       # no slug -> skip
            {"slug": "OC_good", "legacy_slug": "g"},  # kept
        ]})
        self.assertEqual(paths._legacy_aliases(), {"g": "OC_good"})

    def test_result_is_cached_after_first_call(self):
        self._write_registry("manuscript_corpus_registry.json", {
            "manuscripts": [{"slug": "OC_a", "legacy_slug": "a_old"}]})
        first = paths._legacy_aliases()
        self.assertEqual(first, {"a_old": "OC_a"})
        # Cache is populated; the module-level slot holds the same object.
        self.assertIsNotNone(paths._legacy_alias_cache)
        self.assertIs(paths._legacy_aliases(), first)

    def test_cache_short_circuits_disk_changes(self):
        # Prime the cache empty (no registry), then add a registry; the cached
        # empty result must persist until the cache is explicitly invalidated.
        self.assertEqual(paths._legacy_aliases(), {})
        self._write_registry("manuscript_corpus_registry.json", {
            "manuscripts": [{"slug": "OC_a", "legacy_slug": "a_old"}]})
        self.assertEqual(paths._legacy_aliases(), {})  # still cached-empty
        paths._legacy_alias_cache = None               # invalidate
        self.assertEqual(paths._legacy_aliases(), {"a_old": "OC_a"})

    def test_empty_cache_dict_is_not_reloaded(self):
        # An *empty dict* cache ({}) is `is not None` -> must short-circuit and NOT
        # fall through to a reload (guards the `is not None` vs truthiness boundary).
        paths._legacy_alias_cache = {}
        self._write_registry("manuscript_corpus_registry.json", {
            "manuscripts": [{"slug": "OC_a", "legacy_slug": "a_old"}]})
        self.assertEqual(paths._legacy_aliases(), {})


class TestExportEnv(unittest.TestCase):
    """``export_env()`` — publishes roots via ``setdefault`` (idempotent, non-clobbering)."""

    VARS = ("COUNCIL_ROOT", "MANUSCRIPTS_ROOT", "CLERKS_ROOT")

    def test_sets_roots_when_unset(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            for v in self.VARS:
                os.environ.pop(v, None)
            paths.export_env()
            self.assertEqual(os.environ["COUNCIL_ROOT"], str(paths.COUNCIL_ROOT))
            self.assertEqual(os.environ["MANUSCRIPTS_ROOT"], str(paths.MANUSCRIPTS_ROOT))
            self.assertEqual(os.environ["CLERKS_ROOT"], str(paths.CLERKS_ROOT))

    def test_does_not_clobber_existing(self):
        # setdefault must preserve a value the orchestrator/operator already set.
        with mock.patch.dict(os.environ, {"COUNCIL_ROOT": "/preset/root"}, clear=False):
            os.environ.pop("MANUSCRIPTS_ROOT", None)
            os.environ.pop("CLERKS_ROOT", None)
            paths.export_env()
            self.assertEqual(os.environ["COUNCIL_ROOT"], "/preset/root")
            # the unset ones still get filled
            self.assertEqual(os.environ["MANUSCRIPTS_ROOT"], str(paths.MANUSCRIPTS_ROOT))

    def test_idempotent(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            for v in self.VARS:
                os.environ.pop(v, None)
            paths.export_env()
            snapshot = {v: os.environ[v] for v in self.VARS}
            paths.export_env()  # second call must change nothing
            self.assertEqual({v: os.environ[v] for v in self.VARS}, snapshot)


class TestPrivateManuscriptDir(unittest.TestCase):
    """``private_manuscript_dir(slug)`` — fail-closed out-of-repo path join."""

    def test_joins_slug_under_private_root(self):
        # Pure path join under the resolved PRIVATE_MANUSCRIPT_ROOT (no I/O).
        got = paths.private_manuscript_dir("my_family_work")
        self.assertEqual(got, paths.PRIVATE_MANUSCRIPT_ROOT / "my_family_work")

    def test_default_root_is_outside_repo(self):
        # The default must live OUTSIDE the repo tree so a stray `git add .` can
        # never re-track the private corpus (the Phase-3 segregation guarantee).
        default = paths.PRIVATE_MANUSCRIPT_ROOT
        # Only meaningful when MANUSCRIPT_ROOT wasn't overridden in this env.
        if "MANUSCRIPT_ROOT" not in os.environ:
            self.assertEqual(default, Path.home() / "council-data")
        # Containment is a path-parent check, not a string prefix (``council`` is a
        # string prefix of ``council-data`` but ``council-data`` is not inside it).
        self.assertNotIn(paths.COUNCIL_ROOT, default.parents,
                         "private root must not be inside COUNCIL_ROOT")
        self.assertNotEqual(default, paths.COUNCIL_ROOT)

    def test_respects_env_override_via_env_path(self):
        # The constant is import-time resolved, but the resolution rule is _env_path;
        # prove the override mechanism the constant is built from honors MANUSCRIPT_ROOT.
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"MANUSCRIPT_ROOT": td}):
                resolved = paths._env_path("MANUSCRIPT_ROOT", Path.home() / "council-data")
                self.assertEqual(resolved / "slug", Path(td) / "slug")

    def test_does_not_touch_filesystem(self):
        # Existence is the caller's concern; the helper must not create anything.
        got = paths.private_manuscript_dir("definitely_nonexistent_slug_xyz")
        self.assertFalse(got.exists())


if __name__ == "__main__":
    unittest.main()
