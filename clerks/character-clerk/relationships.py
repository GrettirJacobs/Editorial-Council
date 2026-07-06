"""Relationship evolution tracking — Cambridge arc shapes and interaction mapping."""
from __future__ import annotations

import time


def analyze_relationships(cumulative: dict, arcs: dict) -> dict:
    """Analyze relationship evolution from cumulative pair trajectories.

    Returns relationships.json structure.
    """
    pairs = cumulative.get("relationship_pairs", {})
    analyzed_chars = set(arcs.get("arcs", {}).keys())

    relationships = {}
    for pair_key, pair_data in pairs.items():
        parts = pair_key.split("::")
        if len(parts) != 2:
            continue
        # Only analyze relationships where at least one character got full analysis
        if not (parts[0] in analyzed_chars or parts[1] in analyzed_chars):
            continue

        traj = pair_data.get("trajectory", [])
        if len(traj) < 2:
            continue

        shape = _classify_cambridge_shape(traj)
        phases = _extract_phases(traj)
        power_shifts = _detect_power_shifts(traj)
        interaction_type = _classify_interaction(parts[0], parts[1], arcs)

        relationships[pair_key] = {
            "cambridge_shape": shape,
            "summary": "",
            "phases": phases,
            "power_shifts": power_shifts,
            "arc_interaction_type": interaction_type,
            "interaction_detail": "",
        }

    interaction_map = _build_interaction_map(relationships, arcs)

    return {
        "metadata": {
            "manuscript_id": arcs.get("metadata", {}).get("manuscript_id", ""),
            "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        },
        "relationships": relationships,
        "interaction_map": interaction_map,
    }


def _classify_cambridge_shape(traj: list[dict]) -> str:
    """Classify relationship trajectory into Cambridge shapes."""
    # Map dynamics to a simple positive/negative score
    positive_words = {"deepening", "trust", "ally", "friend", "love", "support", "bond", "growing"}
    negative_words = {"strained", "conflict", "rival", "enemy", "distrust", "tension", "break"}

    scores = []
    for t in traj:
        dynamic = t.get("dynamic", "").lower()
        pos = sum(1 for w in positive_words if w in dynamic)
        neg = sum(1 for w in negative_words if w in dynamic)
        scores.append(pos - neg)

    if not scores:
        return "rise"

    if len(scores) < 2:
        return "rise" if scores[0] >= 0 else "decline"

    # Check for monotonic
    diffs = [scores[i + 1] - scores[i] for i in range(len(scores) - 1)]
    all_up = all(d >= 0 for d in diffs) and scores[-1] > scores[0]
    all_down = all(d <= 0 for d in diffs) and scores[-1] < scores[0]

    if all_up:
        return "rise"
    if all_down:
        return "decline"

    # Check for U-shape (down then up)
    min_idx = scores.index(min(scores))
    if 0 < min_idx < len(scores) - 1:
        if scores[0] > scores[min_idx] and scores[-1] > scores[min_idx]:
            return "u_shape"

    # Default to oscillating
    sign_changes = sum(1 for i in range(1, len(diffs)) if diffs[i - 1] * diffs[i] < 0)
    if sign_changes >= 2:
        return "oscillating"

    return "rise" if scores[-1] >= scores[0] else "decline"


def _extract_phases(traj: list[dict]) -> list[dict]:
    """Group trajectory into phases based on dynamic changes."""
    if not traj:
        return []

    phases = []
    current = {"chapter_range": [traj[0]["chapter"], traj[0]["chapter"]],
               "dynamic": traj[0].get("dynamic", "")}

    for t in traj[1:]:
        d = t.get("dynamic", "")
        if d != current["dynamic"] and d:
            phases.append({
                "chapter_range": current["chapter_range"],
                "dynamic": current["dynamic"],
            })
            current = {"chapter_range": [t["chapter"], t["chapter"]], "dynamic": d}
        else:
            current["chapter_range"][1] = t["chapter"]

    phases.append({"chapter_range": current["chapter_range"], "dynamic": current["dynamic"]})
    return phases


def _detect_power_shifts(traj: list[dict]) -> list[dict]:
    """Detect changes in power balance."""
    shifts = []
    for i in range(1, len(traj)):
        prev_pb = traj[i - 1].get("power_balance", "equal")
        curr_pb = traj[i].get("power_balance", "equal")
        if prev_pb != curr_pb:
            shifts.append({
                "chapter": traj[i]["chapter"],
                "from": prev_pb,
                "to": curr_pb,
                "reason": "",
            })
    return shifts


def _classify_interaction(cid_a: str, cid_b: str, arcs: dict) -> str:
    """Classify the interaction type between two characters' arcs."""
    arc_a = arcs.get("arcs", {}).get(cid_a, {})
    arc_b = arcs.get("arcs", {}).get(cid_b, {})

    wa = arc_a.get("arc_classification", {}).get("weiland_type", "flat")
    wb = arc_b.get("arc_classification", {}).get("weiland_type", "flat")

    # Catalyst: one flat, one changing
    if wa == "flat" and wb != "flat":
        return "catalyst"
    if wb == "flat" and wa != "flat":
        return "catalyst"

    # Parallel: same direction
    if wa == wb and wa != "flat":
        return "parallel"

    # Inverse: opposite directions
    if {wa, wb} == {"positive_change", "negative_change"}:
        return "inverse"

    return "unclassified"


def _build_interaction_map(relationships: dict, arcs: dict) -> dict:
    """Build the interaction map from analyzed relationships."""
    catalyst_pairs = []
    parallel_arcs = []
    inverse_arcs = []

    for pair_key, rel in relationships.items():
        parts = pair_key.split("::")
        itype = rel.get("arc_interaction_type", "")
        if itype == "catalyst":
            catalyst_pairs.append(parts)
        elif itype == "parallel":
            parallel_arcs.append(parts)
        elif itype == "inverse":
            inverse_arcs.append(parts)

    return {
        "catalyst_pairs": catalyst_pairs,
        "parallel_arcs": parallel_arcs,
        "inverse_arcs": inverse_arcs,
        "dependency_chains": [],  # Would need deeper analysis
    }
