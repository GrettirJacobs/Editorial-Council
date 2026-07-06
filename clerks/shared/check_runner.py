#!/usr/bin/env python3
"""check_runner.py — PC(4): the exit-code→escalation seam for standing health checks.

The invariant (research spec claude_C + codex_C, same as sweep_loop): **exit code
attests execution; the council-queue fingerprint attests the standing fault.**
Alerts are state, not events — level-triggered through the PC(1) helper:

  wrapped check exits 0      → `queue clear  --fingerprint check:<name>`  (auto-resolve)
  wrapped check exits non-0  → `queue assert --fingerprint check:<name>`  (idempotent)

SF-24 findings mode (`--findings-json GLOB`): for checks that always exit 0 and
emit a JSON findings report (doc-consistency), fingerprint each finding —
sha1 over (check descriptor + finding minus volatile keys like line/snippet) —
and diff against this runner's per-check state file:

  new fingerprint      → assert `check:<name>:<sha12>` (one row per finding class)
  fingerprint vanished → clear  (the doc was fixed; auto-resolve)
  fingerprint repeats  → nothing (suppressed by construction — the SF-24 fix)

The runner itself exits 0 when it executed (even if the wrapped check failed —
that failure lives in the queue, not in systemd's unit state); non-zero only if
the runner is broken. $0 / LLM-free.

Usage:
  check_runner.py --name workset [--high] -- /usr/bin/python3 scripts/workset_clerk.py check --all-manuscripts
  check_runner.py --name doc-consistency \
      --findings-json 'reports/doc-consistency/*.json' \
      -- /usr/bin/python3 audit.py
  check_runner.py --name X --report-only -- cmd ...   # print intended actions, no side effects
"""
import argparse
import glob as globlib
import hashlib
import json
import os
import subprocess
import sys

# Repo-relative (E / CV-6): honor COUNCIL_QUEUE_CLI, else the sibling checkout.
QUEUE_CLI = os.path.expanduser(
    os.environ.get("COUNCIL_QUEUE_CLI", "~/council-queue/queue"))
AGENT = "check-runner"
STATE_DIR = os.path.expanduser("~/.local/state/council-check-runner")
OUTPUT_TAIL = 800
# Per-finding keys that churn when unrelated doc lines move; excluded from fingerprints
# so a finding's identity survives cosmetic drift (the SF-24 repeat-suppression point).
VOLATILE_FINDING_KEYS = {"line", "snippet"}


# --- thin command seams (tests stub these) ---
def _queue(args):
    return subprocess.call([sys.executable, QUEUE_CLI] + args)


def _run(cmd):
    """Run the wrapped check; (rc, output_tail). rc None = could not even spawn."""
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        return p.returncode, (p.stdout or "")[-OUTPUT_TAIL:]
    except OSError as exc:
        return None, f"spawn failed: {exc}"


# --- state I/O (findings fingerprints only; mirrors sweep_loop's asserted set) ---
def _state_path(name, state_dir):
    return os.path.join(state_dir, f"{name}.json")


def _read_state(name, state_dir):
    try:
        with open(_state_path(name, state_dir)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"asserted": []}


def _write_state(name, state_dir, state):
    os.makedirs(state_dir, exist_ok=True)
    tmp = _state_path(name, state_dir) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2, sort_keys=True)
    os.replace(tmp, _state_path(name, state_dir))


# --- findings fingerprinting (SF-24) ---
def _stable(finding):
    if isinstance(finding, dict):
        return {k: v for k, v in finding.items() if k not in VOLATILE_FINDING_KEYS}
    return finding


def finding_fingerprints(name, report_path):
    """{fingerprint: short_title} for every finding in a doc-consistency-shaped report.

    Accepts either {"results": [...]} or a bare list of {"check": ..., "result":
    {"findings": [...]}} items. Finding values may be strings or dicts.
    """
    with open(report_path) as f:
        doc = json.load(f)
    items = doc.get("results") if isinstance(doc, dict) else doc
    fps = {}
    for item in items or []:
        if not isinstance(item, dict):
            continue
        check = item.get("check") or {}
        for finding in (item.get("result") or {}).get("findings") or []:
            payload = json.dumps({"check": check, "finding": _stable(finding)},
                                 sort_keys=True, default=str)
            h = hashlib.sha1(payload.encode()).hexdigest()[:12]
            kind = check.get("kind", "finding") if isinstance(check, dict) else "finding"
            text = finding if isinstance(finding, str) else json.dumps(_stable(finding), default=str)
            fps[f"check:{name}:{h}"] = f"{kind}: {text[:120]}"
    return fps


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="check identity; fingerprint = check:<name>")
    ap.add_argument("--high", action="store_true", help="assert failures at priority high")
    ap.add_argument("--findings-json", default=None,
                    help="SF-24 mode: glob of JSON findings reports; newest is diffed")
    ap.add_argument("--state-dir", default=STATE_DIR)
    ap.add_argument("--report-only", action="store_true",
                    help="print intended actions; no queue calls, no state writes")
    ap.add_argument("cmd", nargs=argparse.REMAINDER,
                    help="-- followed by the check command")
    args = ap.parse_args(argv)
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if not cmd:
        ap.error("no check command given (append: -- cmd args...)")

    rc, tail = _run(cmd)
    priority = "high" if args.high else "normal"
    base_fp = f"check:{args.name}"
    actions = []  # (kind, fingerprint, queue_args)

    if rc == 0:
        actions.append(("clear", base_fp,
                        ["clear", "--fingerprint", base_fp, "--notes", "check passed"]))
    else:
        title = f"check {args.name} failed (rc={rc})"
        actions.append(("assert", base_fp,
                        ["assert", "--fingerprint", base_fp, "--agent", AGENT,
                         "--title", title, "--reason", "standing health check failed",
                         "--context", json.dumps({"rc": rc, "cmd": cmd, "output_tail": tail}),
                         "--priority", priority]))

    state = _read_state(args.name, args.state_dir)
    if args.findings_json:
        unreadable_fp = f"check:{args.name}:report-unreadable"
        paths = sorted(globlib.glob(os.path.expanduser(args.findings_json)))
        current = None
        if paths:
            try:
                current = finding_fingerprints(args.name, paths[-1])
            except (OSError, ValueError) as exc:
                tail = f"findings report unreadable: {paths[-1]}: {exc}"
        if current is None:
            actions.append(("assert", unreadable_fp,
                            ["assert", "--fingerprint", unreadable_fp, "--agent", AGENT,
                             "--title", f"check {args.name}: no readable findings report",
                             "--reason", tail or f"no files match {args.findings_json}",
                             "--context", json.dumps({"glob": args.findings_json}),
                             "--priority", priority]))
        else:
            actions.append(("clear", unreadable_fp,
                            ["clear", "--fingerprint", unreadable_fp, "--notes", "report readable"]))
            prev = set(state.get("asserted", []))
            for fp in sorted(set(current) - prev):
                actions.append(("assert", fp,
                                ["assert", "--fingerprint", fp, "--agent", AGENT,
                                 "--title", f"{args.name}: {current[fp]}",
                                 "--reason", "finding present in latest report",
                                 "--context", json.dumps({"report": paths[-1]}),
                                 "--priority", "normal"]))
            for fp in sorted(prev - set(current)):
                actions.append(("clear", fp,
                                ["clear", "--fingerprint", fp, "--notes", "finding no longer in report"]))
            state["asserted"] = sorted(current)

    for kind, fp, qargs in actions:
        print(f"action: queue {kind} {fp}")
    if args.report_only:
        print("(report-only: no queue calls, no state writes)")
        return 0
    for kind, fp, qargs in actions:
        _queue(qargs)
    if args.findings_json:
        _write_state(args.name, args.state_dir, state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
