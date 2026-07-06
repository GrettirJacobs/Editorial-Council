"""Arc health assessment — deterministic checks on extracted character data.

Seven deterministic checks plus one LLM-assisted check (McKee gaps).
"""
from __future__ import annotations


def run_health_assessment(arcs: dict, cumulative: dict,
                          outline: dict, total_chapters: int) -> dict:
    """Run all health checks. Returns health.json structure."""
    findings = []
    finding_counter = [0]

    def _add(ftype: str, severity: str, character: str,
             description: str, evidence: dict, recommendation: str = ""):
        finding_counter[0] += 1
        findings.append({
            "finding_id": f"arc_health_{finding_counter[0]:03d}",
            "type": ftype,
            "severity": severity,
            "character": character,
            "description": description,
            "evidence": evidence,
            "recommendation": recommendation,
        })

    for cid, arc in arcs.get("arcs", {}).items():
        traj = cumulative.get("characters", {}).get(cid, {}).get("state_trajectory", [])
        chapters_with_state = cumulative.get("characters", {}).get(cid, {}).get("chapters_with_state", [])

        if not traj:
            continue

        # --- orphaned_arc ---
        last_chapter = max(t["chapter"] for t in traj) if traj else 0
        has_setup = any(t.get("direction") in ("ascending", "descending", "pivot") for t in traj[:len(traj) // 2 + 1])
        has_resolution = any(t.get("direction") == "resolution" for t in traj)
        if has_setup and not has_resolution and last_chapter < total_chapters * 0.7:
            _add("orphaned_arc", "warning", cid,
                 f"{cid}'s arc has setup beats but no resolution, and last appears at ch{last_chapter} ({last_chapter}/{total_chapters}).",
                 {"last_beat_chapter": last_chapter, "total_chapters": total_chapters, "has_resolution": False},
                 "Either resolve this arc or acknowledge its abandonment in the narrative.")

        # --- unearned_arc ---
        resolution_beats = [t for t in traj if t.get("direction") == "resolution"]
        pressure_beats = [t for t in traj if t.get("direction") in ("crisis", "pivot", "descending")]
        if resolution_beats and len(pressure_beats) < 2:
            _add("unearned_arc", "error", cid,
                 f"{cid}'s arc resolves but has only {len(pressure_beats)} pressure beat(s) before resolution.",
                 {"pressure_count": len(pressure_beats), "resolution_chapter": resolution_beats[0]["chapter"]},
                 "Add scenes showing escalating pressure before the resolution.")

        # --- contradictory_arc (typed: oscillation / pivot / isolated reversal) ---
        # A close-in (≤2 ch) ascending↔descending flip is only a defect when it is an
        # ISOLATED, unmotivated reversal. Deliberate psychological oscillation,
        # social-entrapment volatility, and fulcrum pivots are intentional craft — the
        # council debate found the old binary "error" fired on every Gothic /
        # decadent / realist novel (Frankenstein's Gothic oscillation, Dorian's
        # corruption swings, Lydgate's entrapment, Raskolnikov's murder-fulcrum). So
        # classify before flagging: ≥2 close reversals = oscillation; a pivot/crisis beat
        # adjacent = fulcrum pivot (both info); a lone reversal stays a (downgraded)
        # warning so a genuinely unmotivated flip is not silently suppressed.
        opposites = {("ascending", "descending"), ("descending", "ascending")}
        close_reversals = []
        for i in range(1, len(traj)):
            prev_dir = traj[i - 1].get("direction", "static")
            curr_dir = traj[i].get("direction", "static")
            if (prev_dir, curr_dir) in opposites and 0 < traj[i]["chapter"] - traj[i - 1]["chapter"] <= 2:
                close_reversals.append(i)
        is_oscillation = len(close_reversals) >= 2
        for i in close_reversals:
            prev_dir = traj[i - 1].get("direction", "static")
            curr_dir = traj[i].get("direction", "static")
            from_ch, to_ch = traj[i - 1]["chapter"], traj[i]["chapter"]
            evidence = {"from_chapter": from_ch, "to_chapter": to_ch,
                        "from_direction": prev_dir, "to_direction": curr_dir}
            near_pivot = any(t.get("direction") in ("pivot", "crisis")
                             for t in traj[max(0, i - 1):i + 2])
            if is_oscillation:
                _add("arc_oscillation", "info", cid,
                     f"{cid} oscillates direction ({prev_dir} → {curr_dir}) between ch{from_ch} and ch{to_ch} — "
                     f"one of {len(close_reversals)} close-in reversals (psychological oscillation / "
                     f"social-entrapment pattern; intentional candidate).",
                     {**evidence, "reversal_count": len(close_reversals)},
                     "Confirm the oscillation is dramatized; no change needed if the volatility is intentional.")
            elif near_pivot:
                _add("arc_pivot", "info", cid,
                     f"{cid} reverses direction ({prev_dir} → {curr_dir}) at a pivot/crisis beat between "
                     f"ch{from_ch} and ch{to_ch} — fulcrum pivot (intentional candidate).",
                     evidence,
                     "Confirm the pivot is dramatized; no change needed if the turn is earned.")
            else:
                _add("contradictory_arc", "warning", cid,
                     f"{cid} reverses direction ({prev_dir} → {curr_dir}) between ch{from_ch} and ch{to_ch} — "
                     f"isolated close-in reversal; verify a catalyzing event motivates it.",
                     evidence,
                     "Add or confirm a catalyzing event between these chapters to motivate the reversal.")

        # --- stalled_arc ---
        if len(chapters_with_state) >= 5:
            static_runs = []
            run_start = None
            for i, t in enumerate(traj):
                if t.get("direction") in ("static", "flat", ""):
                    if run_start is None:
                        run_start = i
                else:
                    if run_start is not None and i - run_start >= 4:
                        static_runs.append((traj[run_start]["chapter"], traj[i - 1]["chapter"]))
                    run_start = None
            if run_start is not None and len(traj) - run_start >= 4:
                static_runs.append((traj[run_start]["chapter"], traj[-1]["chapter"]))

            for start_ch, end_ch in static_runs:
                gap = end_ch - start_ch
                if gap >= 10:
                    _add("stalled_arc", "info", cid,
                         f"{cid}'s arc shows no change from ch{start_ch} to ch{end_ch} ({gap} chapters) despite regular appearances.",
                         {"stall_start": start_ch, "stall_end": end_ch, "gap_chapters": gap})

        # --- proportionality ---
        classification = arc.get("arc_classification", {})
        weiland = classification.get("weiland_type", "flat")
        if weiland in ("positive_change", "negative_change") and len(pressure_beats) < 3:
            _add("proportionality", "warning", cid,
                 f"{cid} has a {weiland} arc but only {len(pressure_beats)} pressure beats — transformation may feel unearned.",
                 {"weiland_type": weiland, "pressure_count": len(pressure_beats)})

        # --- disappearance_gap ---
        if len(chapters_with_state) >= 2:
            sorted_chs = sorted(chapters_with_state)
            for i in range(1, len(sorted_chs)):
                gap = sorted_chs[i] - sorted_chs[i - 1]
                if gap >= 20:
                    _add("disappearance_gap", "info", cid,
                         f"{cid} disappears from ch{sorted_chs[i-1]} to ch{sorted_chs[i]} ({gap} chapters).",
                         {"last_seen": sorted_chs[i - 1], "reappears": sorted_chs[i], "gap_chapters": gap})

    # --- scene_crowding ---
    chapter_arc_counts: dict[int, list[str]] = {}
    for cid in arcs.get("arcs", {}):
        traj = cumulative.get("characters", {}).get(cid, {}).get("state_trajectory", [])
        for t in traj:
            if t.get("direction") not in ("static", "flat", ""):
                ch = t["chapter"]
                chapter_arc_counts.setdefault(ch, []).append(cid)

    crowding = []
    for ch, chars in sorted(chapter_arc_counts.items()):
        if len(chars) > 6:
            crowding.append({
                "chapter": ch,
                "characters_with_active_arcs": len(chars),
                "assessment": "crowded",
            })

    # Overall health score
    error_count = sum(1 for f in findings if f["severity"] == "error")
    warning_count = sum(1 for f in findings if f["severity"] == "warning")
    total_arcs = len(arcs.get("arcs", {}))
    score = max(0.0, 1.0 - (error_count * 0.1 + warning_count * 0.05)) if total_arcs else 0.0

    return {
        "overall_health": {
            "score": round(score, 2),
            "summary": f"{total_arcs} arcs analyzed, {error_count} errors, {warning_count} warnings, {len(findings) - error_count - warning_count} info",
        },
        "findings": findings,
        "scene_crowding": crowding,
    }
