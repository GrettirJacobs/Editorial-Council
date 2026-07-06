"""Shared client for Dynamic Steering Clerk integration.

Path β-refined (P-048 verbatim-passthrough contract): clerks send their
chapter excerpt or representative passage to the DSC `/shape_context`
endpoint with `task=raw` + a literary-observer system prompt; the steered
local LLM returns 500-token observer commentary which the clerk splices into
its cloud-LLM user prompt as a labeled block. Steering biases what the
observer surfaces, which biases what the cloud LLM emphasizes in the
downstream extraction.

Wired clerks (additive-extension design — see P-048 "Operator note: steering
is opt-in by design"): Outline since Apr 26 PM; Plot from this commit. All
three CLI flags optional — absence skips the DSC call entirely and runs
production-equivalent behavior bit-for-bit.

This module owns:
- Constants (DSC URL, axis/pole vocabulary, scale budget cap)
- The HTTP call helper (`call_dsc_commentary`)
- argparse wiring (`add_dsc_cli_args`)
- Directive validation + construction (`parse_dsc_directive`)
- Commentary-block templating (`format_commentary_block`)
"""
from __future__ import annotations

import json
import sys
import urllib.request

DSC_URL = "http://127.0.0.1:11436/shape_context"
DSC_PASSAGE_CHARS = 3000
DSC_MAX_TOKENS = 500
DSC_REFINED_SYSTEM = (
    "You are a literary observer. Read the passage and surface what stands "
    "out to you most.\n\n"
    "Identify 4-6 specific narrative elements you find compelling: thematic "
    "threads, character beats, structural choices, dialogue dynamics, or "
    "atmospheric details. For each, write 1-2 sentences naming what it is "
    "and what makes it noteworthy.\n\n"
    "Be specific — cite particular moments, not abstractions. What should a "
    "reader pay attention to in this passage?"
)
DSC_AXES = {
    "language": ("ornate", "simple"),
    "storytelling": ("explicit", "descriptive"),
    "character_focus": ("narration", "dialogue"),
}
DSC_SCALE_MAX = 0.707  # jukofyork's n=2 budget


def call_dsc_commentary(passage: str, axis: str, pole: str,
                        scale: float) -> str | None:
    """POST excerpt to DSC; return steered observer commentary, or None on
    failure (caller falls back to the un-augmented prompt)."""
    payload = json.dumps({
        "passage": passage[:DSC_PASSAGE_CHARS],
        "directive": {"axis": axis, "pole": pole, "scale": scale},
        "task": "raw",
        "system": DSC_REFINED_SYSTEM,
        "max_new_tokens": DSC_MAX_TOKENS,
    }).encode()
    req = urllib.request.Request(
        DSC_URL, data=payload,
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=240) as resp:
            data = json.loads(resp.read())
        return data["prose_context"]
    except Exception as e:
        print(f"    DSC call failed: {e}")
        return None


def add_dsc_cli_args(parser, default_scale: float = 0.3) -> None:
    """Register --dsc-axis / --dsc-pole / --dsc-scale on an argparse parser.

    Default scale 0.3 reflects 0nnn single-chapter calibration on
    chapter_09, axis=storytelling/descriptive — below jukofyork's published
    n=2 budget lower bound (0.5) because content augmentation needs less
    coefficient than register transfer. Per-axis re-calibration may be
    warranted; clerks can pass a different default_scale if their
    validation indicates it.
    """
    parser.add_argument(
        "--dsc-axis", choices=list(DSC_AXES.keys()),
        help="Optional DSC steering axis. Requires --dsc-pole.")
    parser.add_argument(
        "--dsc-pole",
        choices=sorted({p for poles in DSC_AXES.values() for p in poles}),
        help="Optional DSC steering pole. Requires --dsc-axis.")
    parser.add_argument(
        "--dsc-scale", type=float, default=default_scale,
        help=f"DSC steering scale 0.0-{DSC_SCALE_MAX} "
             f"(default: {default_scale}).")


def parse_dsc_directive(args) -> dict | None:
    """Validate + build a DSC directive dict from parsed argparse namespace.

    Returns None when neither --dsc-axis nor --dsc-pole was given (the clerk
    runs un-augmented). Exits with a usage error on inconsistent input.
    """
    has_axis = bool(getattr(args, "dsc_axis", None))
    has_pole = bool(getattr(args, "dsc_pole", None))
    if has_axis ^ has_pole:
        sys.exit("--dsc-axis and --dsc-pole must be set together (or omit both)")
    if not (has_axis and has_pole):
        return None
    valid_poles = DSC_AXES[args.dsc_axis]
    if args.dsc_pole not in valid_poles:
        sys.exit(f"pole '{args.dsc_pole}' invalid for axis "
                 f"'{args.dsc_axis}'; valid: {valid_poles}")
    scale = float(getattr(args, "dsc_scale", 0.3))
    if not 0.0 <= scale <= DSC_SCALE_MAX:
        sys.exit(f"--dsc-scale must be in [0.0, {DSC_SCALE_MAX}]")
    return {"axis": args.dsc_axis, "pole": args.dsc_pole, "scale": scale}


def format_commentary_block(commentary: str, framing: str) -> str:
    """Wrap commentary with begin/end markers and a clerk-supplied framing
    label. The framing should be one or two lines describing the role of
    the commentary in this clerk's prompt (e.g., 'EDITORIAL COMMENTARY
    (style/angle perspective ... — use this to inform what to surface).')
    """
    return (
        f"{framing}\n"
        f"--- begin commentary ---\n"
        f"{commentary.strip()}\n"
        f"--- end commentary ---\n"
    )
