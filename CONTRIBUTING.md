# Contributing to Council

Thanks for your interest! Council is maintained by a solo maintainer, so this
document is short and honest about what that means.

## Ground rules

- **Be kind.** Reviews and issues are conversations, not battles.
- **Public-domain data only.** Never include copyrighted text or personal
  material in issues, fixtures, sample manuscripts, or test data — not even
  short excerpts. Sample data must come from verifiably public-domain sources
  (e.g., Project Gutenberg), and please say where it came from.
- **One change per pull request.** Small, focused PRs get reviewed; grab-bag
  PRs stall. Please don't reformat or "improve" code unrelated to your change.
- **Discuss features first.** Open an issue before writing a large feature —
  it may already be out of scope or planned differently.

## Getting set up

```bash
git clone <your fork>
cd <repo>
tools/bootstrap.sh   # creates one virtualenv per clerk from pinned manifests
```

Python 3.10+ is expected. Each clerk is isolated in its own venv; the
orchestrator carries the shared dependencies.

## Running the tests

The test suite is **fully offline** — no API keys, no network, no model server:

```bash
python3 tools/run_all_tests.py
```

Every `test_*.py` under `clerks/`, `tools/`, and `scripts/` is a runnable that
exit-codes its own result. A PR should leave the suite green and, for behavior
changes, add or extend a test alongside the code it covers.

Tests that hit a live model (local Ollama or a cloud API) are maintainer-run
and are not required for contributions — if your change genuinely needs one,
note that in the PR and describe how you verified it.

## What to expect from the maintainer

- **Best-effort review cadence** — usually within a week or two, no SLA.
- Bug fixes and small quality improvements are the easiest merges.
- Large features, new agents, or architectural changes may be declined even
  if well-made — the project deliberately stays small. An issue first saves
  everyone time.
- Security or data-leak reports: see `SECURITY.md` (please don't open a
  public issue containing the leaked content itself).

## License

By contributing, you agree your contributions are licensed under the
repository's MIT license.
