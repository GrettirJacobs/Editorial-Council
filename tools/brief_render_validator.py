#!/usr/bin/env python3
"""tools/brief_render_validator.py — deterministic acceptance test for the
EDITORIAL-BRIEF RENDER: flag internally-contradictory / category-error render
artifacts in a rendered ``editorial_brief.md`` (RQ5).

It is the read-side mirror of the three post-drain ``briefing_clerk`` render
fixes (secondary-framework-vs-resist-primary, POV/tense-on-drama, theme
negative-assertion) — the independent regression catcher that, once those fixes
land and the works re-render, goes green on exactly the works it flags today.
It EDITS NOTHING and GATES NOTHING by default (report mode); pass ``--strict``
for the exit-1 contract (a future ``council ci`` rung, once briefs are clean).
This is the same relationship ``leak_linter.py`` has to ``build_fork_export``:
the fixes PREVENT the defect, this DETECTS it post-render, corpus-wide.

§13-safe by construction: it emits rule ids, line numbers, render LABELS
(framework names, ``Pov: third-limited``) and the slug — never manuscript prose
(the one claim-text check truncates to a short leading trigger phrase).

Checks (BLOCKER = a self-contradiction / category error; WARN = a softer signal):
  B  resist-primary   a ``**Primary framework:**`` that resists every template
                      (value starts "none" / contains "resist") followed, in the
                      same Plot Structure section, by a bare
                      ``**Secondary frameworks:**`` line — the brief both "resists
                      any unifying template" and "follows these templates". The S2
                      relabel ``Partial template echoes`` is the accepted post-fix
                      shape and is NOT flagged.
  B  drama-pov-tense  a dramatic-form work (slug ``OC_drama_*`` / ``*_drama_*``, or
                      --deep ``grounding.json`` form==drama) whose Style Profile
                      renders a concrete ``**Pov:**`` / ``**Tense:**`` value
                      instead of ``N/A — dramatic form``.
  B  journey-descent  (--deep) a redemptive-monomyth ``**Primary framework:**``
                      (Hero's Journey / Rebirth / Story Circle) rendered at HIGH
                      confidence on a work whose ``plot/detection.json`` arc carries
                      a RECOVERY-shaped label silently hiding a destruction ending —
                      a Tragedy/Icarus archetype at ANY confidence, or a final arc
                      sentence ending in destruction with no recovery clause. The
                      read-side mirror of the gap the
                      ``_framework_coherence_flag`` misses: it requires a HIGH-conf
                      Tragedy archetype, so it lets dorian_gray (no Tragedy
                      archetype; council sev-5) and frankenstein (Tragedy only
                      ``moderate``; sev-4) render an un-redeemed fall as a redemptive
                      journey. SHAPE-anchored: an arc the producer ALREADY labels a
                      tragedy / inversion (captain_hatteras, last_of_mohicans) is a
                      coherent tragic monomyth and is escaped, as is a brief already
                      carrying a framework-contestation note (auto-green).
  W  pov-pole         (--deep) the brief's ``**Pov:**`` pole disagrees with the
                      deterministic ``voice/voice_profile.json`` narration.dominant
                      when that pole is decided AND holds a clear majority of
                      chapters (shifts surfaced in the message, never silently
                      authoritative — POV spec B2/B3).
  W  neg-assertion    a leading-absence claim ("No reference to …", "There is no
                      …") inside the unsupported-claims list (the shape).
  W  zero-sections    a brief with zero ``## `` sections (render failure / a stale
                      pre-sectioned format).

Usage:
  python3 brief_render_validator.py <slug-or-path> [--deep]
  python3 brief_render_validator.py --all [--deep] [--summary] [--json] [--strict]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from brief_quality import MANUSCRIPTS, _resolve_brief  # noqa: E402

BLOCKER, WARN = "BLOCKER", "WARN"

_PRIMARY = "**Primary framework:**"
_SECONDARY = "**Secondary frameworks:**"
# A real primary never starts with "none" or contains "resist" (the classifier's
# explicit no-unifying-template marker). Narrow + safe (Secondary_Framework spec).
_RESIST = re.compile(r"^(none|.*\bresist)", re.I)
# Unsupported-claim list item: ``- `dim` (id): "claim text"`` (any dimension).
_CLAIM = re.compile(r"^- `[^`]+`[^:]*:\s*\"(.+)\"\s*$")
# Leading META-absence assertions (the analyst asserting something is ABSENT —
# the negative-assertion shape). Anchored at the START of the claim with
# multiword anchors (and NO greedy gap) so a narrative "...X is mentioned..." or a
# bare "No one …" quote cannot match; nouns are optionally plural.
_NEG = re.compile(
    r"^(there (is|are) no\b|no (references?|mentions?|evidence|indications?|signs?|"
    r"explicit|direct|dialogue|instances?)\b|absence of\b|the (chapter|text|"
    r"passage|scene|work) (does not|contains no|has no|lacks)\b|does not (mention|"
    r"reference|contain|depict|portray)\b)",
    re.I,
)

# A redemptive-monomyth primary framework rendered authoritatively on a SILENTLY
# un-redeemed arc is the gap the _framework_coherence_flag (briefing_clerk.py)
# MISSES: that guard fires only on a HIGH-confidence Tragedy archetype, so it lets
# dorian_gray (no Tragedy archetype; council sev-5) and frankenstein (Tragedy only
# 'moderate'; sev-4) through — both carry a RECOVERY-shaped arc label ("Man in Hole")
# that hides a destruction ending. This is the read-side mirror. SHAPE-anchored to
# keep FPs out: a live --all scan tightens to 3 (dorian_gray, frankenstein,
# first_men_in_moon) once the tragic-shape escape + terminal-sentence test + the
# "bare death is too weak" exclusion replace a naive destruction-anywhere match.
_REDEMPTIVE_FRAMEWORKS = ("hero's journey", "hero’s journey", "rebirth",
                          "cinderella", "story circle", "monomyth")
_TRAGEDY_ARCHETYPES = ("tragedy", "icarus", "into the abyss")
# escape: an arc the producer ALREADY labels a tragedy / inversion / "no
# recovery" is a self-consistent tragic monomyth (a coherent reading, surfaced in
# the brief) — NOT the silent mislabel we catch. So captain_hatteras / joan_of_arc /
# last_of_mohicans / call_of_the_canyon (all "Tragedy …" shapes) are deliberately
# escaped; the target is a RECOVERY-shaped label hiding a destruction ending.
# `\btragedy\b` (the noun) escapes an arc labelled a Tragedy as a WHOLE; a "tragic
# subplot" modifier on a recovery shape (first_men_in_moon: "Man in a Hole (with
# tragic subplot)") is NOT escaped — the redemptive primary still glosses it.
_TRAGIC_SHAPE_RE = re.compile(r"\btragedy\b|invert|no recovery|un-?redeem", re.I)
# Terminal-destruction vs recovery, read ONLY from the producer's emotional_arc
# (LLM analysis, never source prose). Destruction is tested on the arc's FINAL
# sentence (a terminal descent, not a mid-arc peril); recovery suppresses if found
# ANYWHERE (dorian: "…ultimate destruction", no recovery → fires). Bare "death/dies"
# is deliberately EXCLUDED — too weak (near-death, "false death of Jane", a side
# character's death); the strong terminal nouns below carry the signal.
_DESTRUCTION_RE = re.compile(
    r"\b(destruction|destroyed|self-destruct\w*|ruin\w*|damnation|annihilat\w*|"
    r"downfall|perish\w*|doom\w*|demise|suicide|madness|insanity)\b", re.I)
_RECOVERY_RE = re.compile(
    r"\b(hope\w*|resilien\w*|redeem\w*|redemption|recover\w*|ascend\w*|matur\w*|"
    r"triumph\w*|restor\w*|rescu\w*|reconcil\w*|salvation|renewal|reborn|grace|"
    r"peace|healing|reunit\w*|self-actualiz\w*|climbs? out|claws? out|resolv\w*|"
    r"relief|rebuild\w*|homeward|emerges?|happy ending)\b", re.I)
# The eventual render fix (broaden the coherence flag → render a caveat) auto-greens
# this rule; a brief already carrying that contestation note is escaped.
_CONTEST_MARKERS = ("mis-register", "verify the framework", "un-redeemed", "contested")


def _is_drama(brief: Path, deep: bool) -> bool:
    name = brief.parent.name.lower()
    if name.startswith("oc_drama") or "_drama_" in name:
        return True
    if deep:
        # form actually lives in manifest.json (briefing_clerk reads manuscript['form']);
        # grounding.json kept as a fallback. Tolerate any malformed sidecar.
        for fname in ("manifest.json", "grounding.json"):
            sc = brief.parent / fname
            if not sc.is_file():
                continue
            try:
                data = json.loads(sc.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            forms = [data.get("form")]
            for k in ("manuscript", "manifest"):
                sub = data.get(k)
                if isinstance(sub, dict):
                    forms.append(sub.get("form"))
            if any(isinstance(v, str) and v.lower() == "drama" for v in forms):
                return True
    return False


def _label_value(line: str, label: str) -> str:
    return line.split(label, 1)[1].strip()


def _pov_pole(value: str) -> str | None:
    v = value.lower()
    has_first, has_third = "first" in v, "third" in v
    if has_first and not has_third:
        return "first"
    if has_third and not has_first:
        return "third"
    return None


def check_brief(brief: Path, deep: bool = False) -> list[tuple]:
    """Return a list of (severity, rule, slug, line_no, detail) for one brief."""
    slug = brief.parent.name
    text = brief.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    out: list[tuple] = []

    # section-tracked single pass
    section = None
    primary = None  # (line_no, value, section) of the most recent primary
    for i, line in enumerate(lines, 1):
        if line.startswith("## ") and not line.startswith("###"):
            section = line[3:].strip()
            primary = None  # framework labels never cross a section boundary

        # --- B resist-primary ---
        if _PRIMARY in line:
            primary = (i, _label_value(line, _PRIMARY), section)
        elif _SECONDARY in line and primary and section == primary[2]:
            if _RESIST.match(primary[1].lower()):
                out.append((BLOCKER, "resist-primary", slug, i,
                            f"bare 'Secondary frameworks' under a resist primary "
                            f"({primary[1][:48]!r} @L{primary[0]})"))

        # --- W neg-assertion (unsupported-claims list) ---
        # §13: emit ONLY the rule-matched leading trigger phrase (group 0), never
        # the claim body — a claim can embed a verbatim source quote after the
        # absence phrase, which must not leave the system.
        m = _CLAIM.match(line)
        if m:
            nm = _NEG.match(m.group(1).strip())
            if nm:
                out.append((WARN, "neg-assertion", slug, i,
                            f"leading-absence claim trigger {nm.group(0)!r}"))

    # --- B drama-pov-tense ---
    if _is_drama(brief, deep):
        for i, line in enumerate(lines, 1):
            for label in ("**Pov:**", "**Tense:**"):
                if label in line:
                    val = _label_value(line, label)
                    if not val.lower().startswith("n/a"):
                        out.append((BLOCKER, "drama-pov-tense", slug, i,
                                    f"dramatic form renders {label[2:-2]} {val!r} "
                                    f"(expected 'N/A — dramatic form')"))

    # --- W pov-pole / B journey-descent (--deep, prose only) ---
    if deep and not _is_drama(brief, deep):
        out.extend(_pov_pole_check(brief, slug, lines))
        out.extend(_journey_descent_check(brief, slug, text, lines))

    # --- W zero-sections ---
    if not any(l.startswith("## ") and not l.startswith("###") for l in lines):
        out.append((WARN, "zero-sections", slug, 1,
                    "brief renders zero '## ' sections (render failure / stale format)"))

    return out


def _pov_pole_check(brief: Path, slug: str, lines: list[str]) -> list[tuple]:
    vp = brief.parent / "voice" / "voice_profile.json"
    if not vp.is_file():
        return []
    try:
        data = json.loads(vp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return []
    # voice_profile.json is LLM-derived → tolerate any shape (LLM-output-shape
    # fragility class); a malformed sidecar yields no finding, never a crash.
    narr = data.get("narration") if isinstance(data, dict) else None
    if not isinstance(narr, dict):
        return []
    dominant = narr.get("dominant")
    if dominant not in ("first", "third"):
        return []
    dist = narr.get("distribution")
    if not isinstance(dist, dict):
        return []
    total = sum(v for v in dist.values() if isinstance(v, (int, float)))
    dom_n = dist.get(dominant, 0)
    if not total or not isinstance(dom_n, (int, float)):
        return []
    majority = dom_n / total
    if majority < 0.6:                       # not a strong deterministic read
        return []
    out = []
    for i, line in enumerate(lines, 1):
        if "**Pov:**" in line:
            pole = _pov_pole(_label_value(line, "**Pov:**"))
            if pole and pole != dominant:
                out.append((WARN, "pov-pole", slug, i,
                            f"Pov pole {pole!r} disagrees with narration.dominant "
                            f"{dominant!r} ({majority:.0%} of chapters; "
                            f"shifts={narr.get('shifts')})"))
    return out


def _journey_descent_check(brief: Path, slug: str, text: str,
                           lines: list[str]) -> list[tuple]:
    """BLOCKER when the brief RENDERS a redemptive-monomyth primary framework at
    high confidence on a work whose plot/detection.json arc is a RECOVERY-shaped
    label silently hiding a destruction ending — the case the coherence
    flag misses (dorian_gray: no Tragedy archetype; frankenstein: Tragedy only
    'moderate'). detection.json is producer-derived → tolerate any shape, no crash."""
    # already-addressed escape: a rendered framework-contestation note clears it.
    if any(m in text.lower() for m in _CONTEST_MARKERS):
        return []
    det = brief.parent / "plot" / "detection.json"
    if not det.is_file():
        return []
    try:
        data = json.loads(det.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return []
    if not isinstance(data, dict):
        return []
    ea = data.get("emotional_arc") if isinstance(data.get("emotional_arc"), dict) else {}
    # type-guard the two LLM string fields (a truthy non-string would crash .lower()/
    # .strip() and the blanket run() except would then SILENTLY DROP the whole brief —
    # mirrors the isinstance guards in _is_drama / _pov_pole_check; LLM-output-shape class).
    shape = ea.get("shape")
    shape = shape.lower() if isinstance(shape, str) else ""
    # escape: a producer-labelled tragic / inverted / no-recovery arc is a
    # self-consistent tragic monomyth (coherent + surfaced) — not the silent mislabel.
    if _TRAGIC_SHAPE_RE.search(shape):
        return []
    desc = ea.get("description")
    desc = desc if isinstance(desc, str) else ""
    # branch (a): a Tragedy archetype (ANY confidence) UNDER a recovery-shaped arc —
    # the contradiction the high-conf-only guard misses (frankenstein).
    tragedy_arch = any(
        isinstance(a, dict)
        and any(k in (a.get("name", "") or "").lower() for k in _TRAGEDY_ARCHETYPES)
        for a in (data.get("archetypes") or []))
    # branch (b): the arc's FINAL sentence ends in destruction with NO recovery
    # clause anywhere in the description (dorian, which has no Tragedy archetype).
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", desc.strip()) if s]
    last = sentences[-1].lower() if sentences else ""
    arc_descent = bool(_DESTRUCTION_RE.search(last)
                       and not _RECOVERY_RE.search(desc.lower()))
    if not (tragedy_arch or arc_descent):
        return []
    branch = ("a Tragedy archetype under a recovery-shaped arc" if tragedy_arch
              else "the arc ends in destruction with no recovery")
    # Gate 1 — the brief renders a redemptive-monomyth primary at high confidence.
    # §13: emit the render LABEL (the brief's own framework value) + the branch
    # signal only — never the arc description or any manuscript prose.
    out = []
    for i, line in enumerate(lines, 1):
        if _PRIMARY not in line:
            continue
        val = _label_value(line, _PRIMARY)
        vlow = val.lower()
        if "high confidence" in vlow and any(k in vlow for k in _REDEMPTIVE_FRAMEWORKS):
            out.append((BLOCKER, "journey-descent", slug, i,
                        f"redemptive-monomyth primary {val[:52]!r} rendered "
                        f"high-confidence but {branch}"))
    return out


def run(briefs: list[Path], deep: bool = False) -> dict:
    findings: list[tuple] = []
    for b in briefs:
        try:
            findings.extend(check_brief(b, deep=deep))
        except Exception:   # one malformed brief must not abort a corpus-wide scan
            continue
    blockers = [f for f in findings if f[0] == BLOCKER]
    by_rule: dict[str, int] = {}
    for sev, rule, *_ in findings:
        by_rule[rule] = by_rule.get(rule, 0) + 1
    return {
        "scanned": len(briefs), "findings": findings, "blockers": blockers,
        "by_rule": by_rule, "exit_code": 1 if blockers else 0,
    }


def render(report: dict, summary: bool = False) -> str:
    blk = report["blockers"]
    warns = [f for f in report["findings"] if f[0] == WARN]
    lines = ["=== brief render validator (RQ5) ==="]
    lines.append(f"scanned {report['scanned']} brief(s)")
    lines.append(f"verdict: {'❌ DEFECTS' if blk else '✅ CLEAN'} "
                 f"({len(blk)} blocker(s), {len(warns)} warn(s))")
    if report["by_rule"]:
        lines.append("  by rule: " + ", ".join(
            f"{r}={n}" for r, n in sorted(report["by_rule"].items())))
    if summary:
        return "\n".join(lines)
    for sev, rule, slug, line_no, detail in report["findings"]:
        loc = f"{slug}:{line_no}" if line_no else slug
        lines.append(f"  [{sev:<7}] ({rule}) {loc} — {detail}")
    return "\n".join(lines)


def _all_briefs() -> list[Path]:
    return sorted(MANUSCRIPTS.glob("**/editorial_brief.md"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", nargs="?", help="slug or path to an editorial_brief.md")
    ap.add_argument("--all", action="store_true", help="scan every brief on disk")
    ap.add_argument("--deep", action="store_true",
                    help="cross-reference sidecars (voice_profile.json POV pole; grounding.json form)")
    ap.add_argument("--summary", action="store_true", help="verdict + per-rule counts only")
    ap.add_argument("--json", action="store_true", help="emit findings as JSON")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 on any BLOCKER (default: report-only, always exit 0)")
    args = ap.parse_args(argv)

    if args.all:
        briefs = _all_briefs()
    elif args.target:
        b = _resolve_brief(args.target)
        if not b:
            print(json.dumps({"error": f"no editorial_brief.md for {args.target!r}"}))
            return 2
        briefs = [b]
    else:
        ap.error("give a target slug/path or --all")

    report = run(briefs, deep=args.deep)
    if args.json:
        print(json.dumps({
            "scanned": report["scanned"], "by_rule": report["by_rule"],
            "exit_code": report["exit_code"],
            "findings": [{"severity": s, "rule": r, "slug": sl, "line": ln, "detail": d}
                         for s, r, sl, ln, d in report["findings"]],
        }, ensure_ascii=False, indent=2))
    else:
        print(render(report, summary=args.summary))
    return report["exit_code"] if args.strict else 0


if __name__ == "__main__":
    raise SystemExit(main())
