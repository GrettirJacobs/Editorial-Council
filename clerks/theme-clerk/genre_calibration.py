"""Genre-aware thematic calibration.

Uses Plot Clerk genre detection + Coyne taxonomy to calibrate
what counts as "too direct," "too obscure," and "expected."
"""
from __future__ import annotations

import json
from pathlib import Path

from knowledge_base import get_genre_expectations, load_theme_definitions


def load_genre_context(manuscripts_root: Path, mid: str) -> dict:
    """Load genre detection from Plot Clerk output."""
    detection_path = manuscripts_root / mid / "plot" / "detection.json"
    if detection_path.exists():
        data = json.loads(detection_path.read_text())
        return data
    return {}


def get_primary_genre(detection: dict) -> str:
    """Extract primary genre from plot detection output."""
    genres = detection.get("genres", [])
    if genres and isinstance(genres[0], dict):
        return genres[0].get("name", "").lower().replace(" ", "_")
    if genres and isinstance(genres[0], str):
        return genres[0].lower().replace(" ", "_")
    return "literary_fiction"  # Default if no detection


def calibrate_directness(genre: str, on_the_nose_count: int,
                         total_chapters: int) -> dict:
    """Assess thematic directness relative to genre norms."""
    expectations = get_genre_expectations(genre)
    norm = expectations.get("directness_norm", "moderate_tolerance")

    density = on_the_nose_count / max(total_chapters, 1)

    if norm == "high_tolerance":
        # Genre fiction: directness is conventional
        if density > 0.3:
            assessment = "notably direct even for this genre"
        elif density > 0.1:
            assessment = "appropriate for genre"
        else:
            assessment = "restrained for genre — may feel thematically thin"
    elif norm == "low_tolerance":
        # Literary fiction: directness is heavy-handed
        if density > 0.1:
            assessment = "more direct than the genre typically expects"
        elif density > 0.03:
            assessment = "moderate directness — within range"
        else:
            assessment = "appropriately implicit"
    else:
        # Moderate tolerance
        if density > 0.2:
            assessment = "notably direct"
        elif density > 0.05:
            assessment = "appropriate"
        else:
            assessment = "restrained"

    return {
        "genre": genre,
        "directness_norm": norm,
        "on_the_nose_density": round(density, 3),
        "assessment": assessment,
        "resolution_expectation": expectations.get("resolution_expectation", ""),
    }


def check_genre_alignment(genre: str, detected_themes: list[str]) -> dict:
    """Check which expected themes are present/absent."""
    expectations = get_genre_expectations(genre)
    expected = set(expectations.get("expected_themes", []))
    defs = load_theme_definitions()

    detected_set = set()
    for t in detected_themes:
        # Normalize: try both the ID and fuzzy matching
        norm = t.lower().replace(" ", "_").replace("-", "_")
        detected_set.add(norm)
        # Also check if the detected theme name matches a definition's name field
        for tid, tdef in defs.items():
            if norm in tdef.get("name", "").lower().replace(" ", "_"):
                detected_set.add(tid)

    present = expected & detected_set
    absent = expected - detected_set
    unexpected = detected_set - expected

    return {
        "expected_themes": sorted(expected),
        "present": sorted(present),
        "absent_but_expected": sorted(absent),
        "unexpected_but_present": sorted(unexpected - {""}),
    }
