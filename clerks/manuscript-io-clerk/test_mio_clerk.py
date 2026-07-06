#!/usr/bin/env python3
"""Isolated unit tests for manuscript-io-clerk's pure logic (A5 coverage).

Covers the deterministic surface — env-file parsing, slugification, editorial
response parsing (think-block + fenced/unfenced JSON), evaluation-set schema
validation, and the quoted-text verifier's type guard — without the OpenAI SDK
or a live manuscript tree. The OpenAI import is now lazy (inside
call_editorial_clerk), so this module imports stdlib-only and runs under system
python (no clerk venv needed). The network/FS-bound correction path of
verify_quoted_text is exercised by the e2e brief rung, not here.

Run: python3 test_mio_clerk.py
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mio_clerk as mio
import llm_backends  # shared; stdlib-only at import (local-only guard tests)


class TestParseEnvFile(unittest.TestCase):
    def test_skips_comments_blanks_and_malformed(self):
        with tempfile.NamedTemporaryFile("w", suffix=".env", delete=False) as f:
            f.write("# a comment\n\nKEY=value\nMALFORMED\n  SPACED = trimmed \n")
            p = Path(f.name)
        try:
            env = mio._parse_env_file(p)
            self.assertEqual(env["KEY"], "value")
            self.assertEqual(env["SPACED"], "trimmed")
            self.assertNotIn("MALFORMED", env)
        finally:
            p.unlink()

    def test_missing_file_returns_empty(self):
        self.assertEqual(mio._parse_env_file(Path("/no/such/file.env")), {})


class TestEgressBackstopWiring(unittest.TestCase):
    """Regression for the→ NameError: call_editorial_clerk's
    connection-level egress backstop referenced ``llm_backends`` but the only import
    was scoped inside the sibling _assert_local_only_backend, so a real ``evaluate``
    (the smoke / e2e_brief CI rung) crashed with ``NameError: name 'llm_backends' is
    not defined`` at mio_clerk.py:688 — silently red-ing the daily OSR --full CI while
    every unit suite stayed green (the call path was untested). Guard both the import
    scope and that the backstop is actually reached on the call path."""

    def test_llm_backends_is_module_level(self):
        # A function-local import does not bind on the module; True only with the fix.
        self.assertTrue(hasattr(mio, "llm_backends"))
        self.assertTrue(hasattr(mio.llm_backends, "_assert_egress_allowed"))

    def test_call_editorial_clerk_reaches_egress_backstop(self):
        # Drive the local backend past line 688 with a stub openai + a spy on the
        # backstop. Pre-fix this raised NameError before the spy ran; post-fix the spy
        # is reached, proving ``llm_backends`` resolves in call_editorial_clerk's scope.
        import types
        sentinel = {"hit": False}
        stub = types.ModuleType("openai")
        stub.OpenAI = lambda *a, **k: object()
        sys.modules["openai"] = stub
        orig = mio.llm_backends._assert_egress_allowed

        def _spy(base_url):
            sentinel["hit"] = True
            raise RuntimeError("STOP-after-backstop")  # short-circuit before any network

        mio.llm_backends._assert_egress_allowed = _spy
        try:
            with self.assertRaises(RuntimeError):
                mio.call_editorial_clerk({}, "sys", "user", backend="local")
        finally:
            mio.llm_backends._assert_egress_allowed = orig
            sys.modules.pop("openai", None)
        self.assertTrue(sentinel["hit"],
                        "egress backstop at call_editorial_clerk was not reached")


class TestSlugify(unittest.TestCase):
    def test_collapse_and_strip(self):
        self.assertEqual(mio.slugify("  The Call! of the Wild "), "the_call_of_the_wild")

    def test_max_len_truncation(self):
        self.assertEqual(len(mio.slugify("a" * 100)), 40)

    def test_empty_falls_back(self):
        self.assertEqual(mio.slugify("!!!"), "untitled")


class TestParseEditorialResponse(unittest.TestCase):
    def test_fenced_json_with_think_block(self):
        raw = '<think>reasoning</think>\n```json\n{"type": "synopsis"}\n```'
        think, obj = mio.parse_editorial_response(raw)
        self.assertEqual(think, "reasoning")
        self.assertEqual(obj, {"type": "synopsis"})

    def test_unfenced_json_object(self):
        think, obj = mio.parse_editorial_response('{"type": "direct_answer"}')
        self.assertIsNone(think)
        self.assertEqual(obj["type"], "direct_answer")

    def test_think_block_does_not_swallow_json(self):
        # a brace inside <think> must not be mistaken for the payload
        raw = '<think>maybe {not this}</think> {"type": "synopsis"}'
        _, obj = mio.parse_editorial_response(raw)
        self.assertEqual(obj, {"type": "synopsis"})

    def test_no_json_raises(self):
        with self.assertRaises(ValueError):
            mio.parse_editorial_response("no json at all here")


class TestValidateEvaluationSet(unittest.TestCase):
    def test_unknown_type_flagged(self):
        problems = mio.validate_evaluation_set({"type": "bogus"})
        self.assertTrue(any("unknown top-level type" in p for p in problems))

    def test_valid_minimal_evaluation_set(self):
        obj = {
            "type": "evaluation_set", "manuscript_id": "m", "chapter": 1,
            "scene": 1, "summary": "ok",
            "evaluations": [{
                "id": "e1", "category": "grammar", "severity": "minor",
                "location": {"quoted_text": "a phrase"}, "characters": [],
                "finding": "f", "suggested_correction": "c", "rationale": "r",
                "narrative_context": "n", "confidence": 0.9,
            }],
        }
        self.assertEqual(mio.validate_evaluation_set(obj), [])

    def test_bad_category_and_severity_flagged(self):
        obj = {
            "type": "evaluation_set", "manuscript_id": "m", "chapter": 1,
            "scene": 1, "summary": "ok",
            "evaluations": [{
                "id": "e1", "category": "style", "severity": "catastrophic",
                "location": {"quoted_text": "x"}, "characters": [],
                "finding": "f", "suggested_correction": "c", "rationale": "r",
                "narrative_context": "n", "confidence": 0.9,
            }],
        }
        problems = mio.validate_evaluation_set(obj)
        self.assertTrue(any("category" in p for p in problems))
        self.assertTrue(any("severity" in p for p in problems))


class TestVerifyQuotedTextGuard(unittest.TestCase):
    def test_non_evaluation_set_returns_zero(self):
        # type guard short-circuits before any filesystem access
        self.assertEqual(
            mio.verify_quoted_text({"type": "synopsis"}, "any_mid", {"slug": "ch1"}), 0)


class TestLocalOnlyEgressGuard(unittest.TestCase):
    """mio_egress: mio bypasses llm_backends, so its editorial call
    site must itself fail-closed under COUNCIL_LOCAL_ONLY=1 (the 6th site)."""

    def setUp(self):
        self._prev = os.environ.get("COUNCIL_LOCAL_ONLY")

    def tearDown(self):
        if self._prev is None:
            os.environ.pop("COUNCIL_LOCAL_ONLY", None)
        else:
            os.environ["COUNCIL_LOCAL_ONLY"] = self._prev

    def test_cloud_backend_refused_under_local_only(self):
        os.environ["COUNCIL_LOCAL_ONLY"] = "1"
        with self.assertRaises(llm_backends.LocalOnlyViolation):
            mio._assert_local_only_backend("minimax")

    def test_local_backend_allowed_under_local_only(self):
        os.environ["COUNCIL_LOCAL_ONLY"] = "1"
        # loopback backend is fine — no raise (returns None)
        self.assertIsNone(mio._assert_local_only_backend("local"))

    def test_cloud_backend_allowed_when_not_local_only(self):
        os.environ.pop("COUNCIL_LOCAL_ONLY", None)
        self.assertIsNone(mio._assert_local_only_backend("minimax"))


class TestGiantHardening(unittest.TestCase):
    """GIANT-HARDENING fixes: 6 giants got permanently stranded because all of an
    evaluate run's attempts landed inside one transient MiniMax instant-reject
    window. FIX 1 = the cloud client rides out a dip (SDK max_retries + timeout);
    FIX 2 = the real exception is captured (type/message/status) instead of being
    silently re-inferred; FIX 3 = the billed evaluate call finally emits a
    cost_ledger.jsonl row. Local ($0) path behaviour must be unchanged."""

    def setUp(self):
        # A19 INC-3b: the cloud editorial path now consults the rights gate. These
        # tests exercise the (stubbed) MiniMax client config, not §13 routing, so
        # declare PD so the gate passes (the gate's own matrix lives in
        # clerks/shared/test_llm_backends_rights.py::TestMioEditorialGate).
        os.environ["COUNCIL_CONTENT_SENSITIVITY"] = "pd"
        self.addCleanup(os.environ.pop, "COUNCIL_CONTENT_SENSITIVITY", None)

    def _stub_openai(self, capture, *, usage=None, raise_first=None):
        """Install a stub `openai` module. `capture` records the OpenAI(**kwargs)
        client-init kwargs; the returned client's create() optionally raises
        `raise_first` once then returns a response carrying `usage`."""
        import types
        state = {"calls": 0}

        class _Resp:
            def __init__(self, content, usage_obj):
                self.choices = [types.SimpleNamespace(
                    message=types.SimpleNamespace(content=content))]
                self.usage = usage_obj

        class _Usage:
            def __init__(self, d):
                self._d = d

            def model_dump(self):
                return dict(self._d)

        class _Completions:
            def create(self, **kwargs):
                state["calls"] += 1
                if raise_first is not None and state["calls"] == 1:
                    raise raise_first
                u = _Usage(usage) if usage is not None else None
                return _Resp('{"type": "synopsis"}', u)

        class _Client:
            def __init__(self, *a, **k):
                capture.update(k)
                self.chat = types.SimpleNamespace(completions=_Completions())

        stub = types.ModuleType("openai")
        stub.OpenAI = _Client
        sys.modules["openai"] = stub
        return state

    def tearDown(self):
        sys.modules.pop("openai", None)

    # ---- FIX 1: cloud client is constructed to ride out a transient dip --------
    def test_cloud_client_sets_retries_and_timeout(self):
        capture = {}
        self._stub_openai(capture, usage={"prompt_tokens": 10,
                                          "completion_tokens": 5})
        content, usage = mio.call_editorial_clerk(
            {"MINIMAX_API_KEY": "k"}, "sys", "user", backend="minimax")
        self.assertEqual(content, '{"type": "synopsis"}')
        # The default never-retry posture (max_retries small/0) was the bug; the
        # fix raises it >0 with a bounded per-request timeout so a dip is ridden out.
        self.assertIn("max_retries", capture)
        self.assertGreater(capture["max_retries"], 0)
        self.assertIn("timeout", capture)
        self.assertGreater(capture["timeout"], 0)

    def test_local_client_unchanged_no_retry_kwargs(self):
        # Local ($0 loopback) path MUST be unaffected — no retry/timeout injection.
        capture = {}
        self._stub_openai(capture, usage=None)
        # Drive past the egress backstop without a network hop.
        orig = mio.llm_backends._assert_egress_allowed
        mio.llm_backends._assert_egress_allowed = lambda *a, **k: None
        try:
            content, usage = mio.call_editorial_clerk(
                {}, "sys", "user", backend="local")
        finally:
            mio.llm_backends._assert_egress_allowed = orig
        self.assertEqual(content, '{"type": "synopsis"}')
        self.assertNotIn("max_retries", capture)
        self.assertNotIn("timeout", capture)

    def test_retryable_then_success_via_evaluate_one(self):
        # _evaluate_one's own per-attempt loop re-calls after a *parse* failure;
        # the SDK rides out transient HTTP dips. Here we prove that a call which
        # raises once then succeeds is retried to success when wrapped so the
        # first raw response is unparseable and the second is valid JSON.
        import types
        attempts = {"n": 0}

        def _fake_call(env, sp, up, backend):
            attempts["n"] += 1
            if attempts["n"] == 1:
                return ("garbage, no json", {})       # forces a parse retry
            return ('{"type": "synopsis"}', {"prompt_tokens": 3,
                                             "completion_tokens": 1})

        with _patched(mio, "call_editorial_clerk", _fake_call), \
                _patched(mio, "_record_evaluate_cost", lambda *a, **k: None), \
                _tmp_chapter() as (mid, chapter):
            rec = mio._evaluate_one({}, "sys", mid, chapter, None, "minimax")
        self.assertIsNotNone(rec)
        self.assertEqual(attempts["n"], 2)            # retried after the first

    # ---- FIX 2: the real exception type/message/status is captured ------------
    def test_exception_text_is_captured(self):
        import io
        import contextlib

        class _Boom(Exception):
            status_code = 429

        def _raise(env, sp, up, backend):
            raise _Boom("minimax instant reject (rate window)")

        buf = io.StringIO()
        with _patched(mio, "call_editorial_clerk", _raise), \
                _patched(mio, "_record_evaluate_cost", lambda *a, **k: None), \
                _tmp_chapter() as (mid, chapter), \
                contextlib.redirect_stdout(buf):
            rec = mio._evaluate_one({}, "sys", mid, chapter, None, "minimax")
        self.assertIsNone(rec)                        # control flow unchanged
        out = buf.getvalue()
        self.assertIn("_Boom", out)                   # exception TYPE captured
        self.assertIn("instant reject", out)          # message captured
        self.assertIn("429", out)                     # HTTP status captured

    # ---- FIX 3: a cost_ledger row is written for the evaluate stage -----------
    def test_ledger_row_written_for_evaluate(self):
        import json as _json
        rows = []
        # Patch the module-bound cost_ledger.record to capture the row args.
        fake = types_module_with_record(rows)
        with _patched(mio, "cost_ledger", fake):
            mio._record_evaluate_cost("minimax", "ok", 1.23,
                                      {"prompt_tokens": 100,
                                       "completion_tokens": 50}, "some_ms")
        self.assertEqual(len(rows), 1)
        backend, status, latency, usage, kw = rows[0]
        self.assertEqual(backend, "minimax")
        self.assertEqual(status, "ok")
        self.assertEqual(kw["stage"], "evaluate")     # the previously-missing stage
        self.assertEqual(kw["work"], "some_ms")
        self.assertEqual(usage["prompt_tokens"], 100)

    def test_ledger_local_backend_priced_zero(self):
        rows = []
        fake = types_module_with_record(rows)
        with _patched(mio, "cost_ledger", fake):
            mio._record_evaluate_cost("local", "ok", 0.5, {}, "ms")
        # local maps to the ledger's $0 'qwen' key (gpu_amortized), NOT 'local'.
        self.assertEqual(rows[0][0], "qwen")

    def test_ledger_absent_module_is_noop(self):
        with _patched(mio, "cost_ledger", None):
            # must not raise when the shared module is unavailable
            mio._record_evaluate_cost("minimax", "ok", 1.0, {}, "ms")


# --- tiny test helpers (stdlib only) ---------------------------------------
import contextlib as _contextlib
import tempfile as _tempfile
import shutil as _shutil


@_contextlib.contextmanager
def _patched(obj, name, value):
    sentinel = object()
    old = getattr(obj, name, sentinel)
    setattr(obj, name, value)
    try:
        yield
    finally:
        if old is sentinel:
            delattr(obj, name)
        else:
            setattr(obj, name, old)


def types_module_with_record(rows):
    import types
    m = types.ModuleType("cost_ledger")

    def _record(backend, status, latency_s, usage=None, work=None, stage=None):
        rows.append((backend, status, latency_s, usage,
                     {"work": work, "stage": stage}))
    m.record = _record
    return m


@_contextlib.contextmanager
def _tmp_chapter():
    """Create a throwaway manuscript tree with one chapter so _evaluate_one can
    write raw_response.txt / read text.txt. Yields (manuscript_id, chapter)."""
    root = Path(_tempfile.mkdtemp())
    prev_root = mio.MANUSCRIPTS_ROOT
    mio.MANUSCRIPTS_ROOT = root
    mid = "tmp_ms"
    slug = "chapter_01_intro"
    cdir = root / mid / "chapters" / slug
    cdir.mkdir(parents=True)
    (cdir / "text.txt").write_text("Once upon a time.", encoding="utf-8")
    chapter = {"index": 1, "title": "Intro", "slug": slug,
               "word_count": 4, "exceeds_soft_limit": False}
    try:
        yield mid, chapter
    finally:
        mio.MANUSCRIPTS_ROOT = prev_root
        _shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
