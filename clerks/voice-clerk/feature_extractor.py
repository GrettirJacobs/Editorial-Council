#!/usr/bin/env python3
"""Statistical feature extraction for the Voice Clerk.

Extracts ~35 features per chapter across five levels:
lexical, syntactic, semantic, structural, and function-word.
All features are numeric, stored as a JSON dict per chapter.
"""
from __future__ import annotations

import re
import string
from collections import Counter
from pathlib import Path

import spacy
import textstat
from empath import Empath
from lexicalrichness import LexicalRichness

# Load spaCy model once.
_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm", disable=["ner"])
    return _nlp


# Standard English function words (Burrows' Delta top features).
FUNCTION_WORDS = [
    "the", "and", "to", "of", "a", "in", "that", "it", "was", "is",
    "he", "she", "for", "on", "with", "as", "his", "her", "at", "but",
    "not", "had", "have", "from", "they", "been", "has", "this", "which",
    "or", "an", "were", "we", "their", "would", "be", "there", "if",
    "all", "when", "what", "them", "so", "no", "could", "my", "than",
    "will", "just", "into", "about", "very", "up", "out", "do", "did",
    "said", "its", "only", "then", "now", "him", "how", "like", "more",
    "some", "made", "after", "being", "also", "over", "such", "our",
    "may", "down", "should", "through", "each", "where", "much",
]

_empath = Empath()

# Top Empath categories relevant to fiction voice.
EMPATH_CATEGORIES = [
    "positive_emotion", "negative_emotion", "sadness", "anger",
    "fear", "joy", "trust", "surprise", "anticipation", "disgust",
    "violence", "movement", "communication", "friends", "family",
    "love", "pain", "death", "power", "weakness",
]


def extract_features(text: str) -> dict:
    """Extract a feature vector from a chapter text.

    Returns a dict of ~35 numeric features.
    """
    if not text or len(text.strip()) < 50:
        return {}

    features: dict = {}
    words = text.split()
    word_count = len(words)
    if word_count == 0:
        return {}

    nlp = _get_nlp()
    doc = nlp(text[:100000])  # cap for memory
    sentences = list(doc.sents)
    n_sentences = max(len(sentences), 1)

    # --- Lexical features ---
    features["word_count"] = word_count

    try:
        lex = LexicalRichness(text)
        features["ttr"] = round(lex.ttr, 4)  # type-token ratio
        if word_count >= 50:
            features["mtld"] = round(lex.mtld(threshold=0.72), 2)
        if word_count >= 100:
            features["mattr"] = round(lex.mattr(window_size=50), 4)
    except (ValueError, ZeroDivisionError):
        pass

    # Hapax legomena ratio.
    word_freq = Counter(w.lower() for w in words if w.isalpha())
    hapax = sum(1 for w, c in word_freq.items() if c == 1)
    features["hapax_ratio"] = round(hapax / max(len(word_freq), 1), 4)

    # Average word length.
    alpha_words = [w for w in words if w.isalpha()]
    if alpha_words:
        features["avg_word_length"] = round(
            sum(len(w) for w in alpha_words) / len(alpha_words), 2)

    # --- Syntactic features ---
    sent_lengths = [len(list(s)) for s in sentences]
    features["avg_sentence_length"] = round(
        sum(sent_lengths) / n_sentences, 2)
    if len(sent_lengths) > 1:
        mean_sl = sum(sent_lengths) / n_sentences
        variance = sum((sl - mean_sl) ** 2 for sl in sent_lengths) / n_sentences
        features["sentence_length_std"] = round(variance ** 0.5, 2)

    # POS tag distribution (top tags as proportions).
    pos_counts = Counter(token.pos_ for token in doc)
    total_tokens = max(sum(pos_counts.values()), 1)
    for pos_tag in ["NOUN", "VERB", "ADJ", "ADV", "PRON", "ADP", "DET", "CONJ"]:
        features[f"pos_{pos_tag.lower()}"] = round(
            pos_counts.get(pos_tag, 0) / total_tokens, 4)

    # Punctuation ratios.
    punct_counts = Counter(c for c in text if c in string.punctuation)
    total_chars = max(len(text), 1)
    features["comma_ratio"] = round(punct_counts.get(",", 0) / total_chars * 1000, 2)
    features["period_ratio"] = round(punct_counts.get(".", 0) / total_chars * 1000, 2)
    features["exclamation_ratio"] = round(punct_counts.get("!", 0) / total_chars * 1000, 2)
    features["question_ratio"] = round(punct_counts.get("?", 0) / total_chars * 1000, 2)
    features["dash_ratio"] = round(
        (punct_counts.get("-", 0) + punct_counts.get("—", 0)) / total_chars * 1000, 2)

    # --- Structural features ---
    # Dialogue ratio (rough: count lines with quotes).
    dialogue_lines = sum(1 for line in text.split("\n")
                         if '"' in line or '"' in line or '"' in line)
    total_lines = max(len(text.split("\n")), 1)
    features["dialogue_ratio"] = round(dialogue_lines / total_lines, 4)

    # Narration person — deterministic 1st/3rd-person pronoun signal.
    # Grounds the LLM POV reading (the debate loop mislabeled the first-person
    # Jane Eyre as "third-limited"). The numeric baseline/outlier math skips the
    # string label and treats the ratio as a normal feature.
    _np = detect_narrator_person(text)
    features["narrator_person"] = _np["narrator_person"]
    features["first_person_ratio"] = _np["first_person_ratio"]

    # Paragraph count and avg length.
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    features["paragraph_count"] = len(paragraphs)
    if paragraphs:
        features["avg_paragraph_length"] = round(
            sum(len(p.split()) for p in paragraphs) / len(paragraphs), 2)

    # --- Function word features ---
    text_lower = text.lower()
    text_words_lower = text_lower.split()
    total_words = max(len(text_words_lower), 1)
    fw_counts = Counter(w for w in text_words_lower if w in set(FUNCTION_WORDS))
    for fw in FUNCTION_WORDS[:20]:  # top 20 function words
        features[f"fw_{fw}"] = round(fw_counts.get(fw, 0) / total_words, 4)

    # --- Readability ---
    features["flesch_reading_ease"] = round(textstat.flesch_reading_ease(text), 2)
    features["flesch_kincaid_grade"] = round(textstat.flesch_kincaid_grade(text), 2)

    # --- Semantic / Emotional register (Empath) ---
    empath_scores = _empath.analyze(text, categories=EMPATH_CATEGORIES,
                                     normalize=True) or {}
    for cat in EMPATH_CATEGORIES[:10]:  # top 10
        features[f"empath_{cat}"] = round(empath_scores.get(cat, 0.0), 4)

    return features


# --- Narration person (deterministic POV signal —) ------------------
# First- vs third-person narration from personal-pronoun frequency: a $0
# deterministic signal that GROUNDS the LLM voice analysis (the debate loop
# mislabeled Jane Eyre, a first-person novel, as "third-limited", 9-voice
# cross-support). Subject/object personal pronouns only — possessives ("my"/"his")
# are weaker and "her" doubles as a possessive, so they're excluded to keep the
# ratio crisp. Tunable thresholds (§8); the tests pin the mechanism, not the cutoffs.
_FIRST_PERSON_PRONOUNS = {"i", "me", "we", "us"}
_THIRD_PERSON_PRONOUNS = {"he", "him", "she", "her", "they", "them"}
_PRONOUN_WORD_RE = re.compile(r"[a-z]+")


def detect_narrator_person(text: str) -> dict:
    """Deterministic narration-person signal:
    {"narrator_person": "first"|"third"|"mixed"|"unknown", "first_person_ratio",
     "fp", "tp"}.

    Nothing is dialogue-stripped — first-person DIALOGUE ("I said") appears inside
    third-person narration too — so this is a GROUNDING HINT for the LLM, not an
    authoritative label: "first" when first-person subject/object pronouns clearly
    dominate, "third" when they are clearly sparse, "mixed" in between. A
    dialogue-HEAVY third-person work (an I-laden speaker, e.g. Lord Henry in Dorian
    Gray) can legitimately read "mixed"/"first" — acceptable for a hint that the LLM
    and the narrative-structure seam corroborate. Below a floor of pronoun evidence
    -> "unknown"."""
    if not text or not text.strip():
        return {"narrator_person": "unknown", "first_person_ratio": 0.0, "fp": 0, "tp": 0}
    fp = tp = 0
    for w in _PRONOUN_WORD_RE.findall(text.lower()):
        if w in _FIRST_PERSON_PRONOUNS:
            fp += 1
        elif w in _THIRD_PERSON_PRONOUNS:
            tp += 1
    total = fp + tp
    if total < 10:  # too little pronoun evidence to call
        return {"narrator_person": "unknown", "first_person_ratio": 0.0, "fp": fp, "tp": tp}
    ratio = fp / total
    if ratio >= 0.5:
        person = "first"
    elif ratio <= 0.25:
        person = "third"
    else:
        person = "mixed"
    return {"narrator_person": person, "first_person_ratio": round(ratio, 3),
            "fp": fp, "tp": tp}


def aggregate_narration(feature_vectors: list[dict]) -> dict:
    """Work-level narration from the per-chapter ``narrator_person`` signals: the
    dominant person, the per-chapter distribution, and a ``shifts`` flag when
    chapters disagree on a DECIDED pole (first vs third) — which grounds the POV
    reading and corroborates the narrative-structure seam (multiple narrators /
    a framed structure)."""
    decided = [fv.get("narrator_person", "unknown") for fv in feature_vectors
               if fv.get("narrator_person", "unknown") in ("first", "third", "mixed")]
    if not decided:
        return {"dominant": "unknown", "distribution": {}, "chapters": 0, "shifts": False}
    dist = {p: decided.count(p) for p in set(decided)}
    dominant = max(dist, key=dist.get)
    poles = {p for p in dist if p in ("first", "third")}
    return {"dominant": dominant, "distribution": dist, "chapters": len(decided),
            "shifts": len(poles) > 1}


def compute_baseline(feature_vectors: list[dict]) -> dict:
    """Compute mean and std for each feature across chapters.

    Returns {feature_name: {"mean": float, "std": float}}.
    """
    if not feature_vectors:
        return {}

    # Collect all feature keys.
    all_keys: set[str] = set()
    for fv in feature_vectors:
        all_keys.update(fv.keys())

    baseline: dict = {}
    for key in sorted(all_keys):
        values = [fv[key] for fv in feature_vectors if key in fv
                  and isinstance(fv[key], (int, float))]
        if not values:
            continue
        mean = sum(values) / len(values)
        if len(values) > 1:
            variance = sum((v - mean) ** 2 for v in values) / len(values)
            std = variance ** 0.5
        else:
            std = 0.0
        baseline[key] = {"mean": round(mean, 4), "std": round(std, 4)}

    return baseline


def detect_outliers(feature_vector: dict, baseline: dict,
                    threshold: float = 2.0) -> list[dict]:
    """Flag features that deviate more than threshold σ from baseline.

    Returns list of {feature, value, mean, std, z_score}.
    """
    outliers = []
    for key, stats in baseline.items():
        if key not in feature_vector:
            continue
        val = feature_vector[key]
        if not isinstance(val, (int, float)):
            continue
        mean = stats["mean"]
        std = stats["std"]
        if std < 0.0001:
            continue  # no variance �� can't be an outlier
        z = abs(val - mean) / std
        if z > threshold:
            outliers.append({
                "feature": key,
                "value": round(val, 4),
                "mean": mean,
                "std": std,
                "z_score": round(z, 2),
            })
    outliers.sort(key=lambda o: o["z_score"], reverse=True)
    return outliers
