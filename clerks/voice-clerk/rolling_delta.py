#!/usr/bin/env python3
"""Rolling stylometry for the Voice Clerk.

Implements a simplified version of Eder (2016) rolling.classify:
sliding window of chapters, Burrows' Delta distance from the
manuscript baseline at each position.

Independent reimplementation — no dependency on the R stylo package.
"""
from __future__ import annotations

from collections import Counter


def _word_freqs(text: str, vocab: list[str]) -> dict[str, float]:
    """Compute relative frequencies for vocab words in text."""
    words = text.lower().split()
    total = max(len(words), 1)
    counts = Counter(w for w in words if w in set(vocab))
    return {w: counts.get(w, 0) / total for w in vocab}


def _burrows_delta(freq_a: dict[str, float],
                   freq_b: dict[str, float],
                   means: dict[str, float],
                   stds: dict[str, float]) -> float:
    """Compute Burrows' Delta between two frequency profiles.

    Delta = (1/n) * Σ |z_a - z_b| where z = (f - mean) / std.
    """
    features = [k for k in means if stds.get(k, 0) > 0.00001]
    if not features:
        return 0.0
    total = 0.0
    for k in features:
        std = stds[k]
        z_a = (freq_a.get(k, 0) - means[k]) / std
        z_b = (freq_b.get(k, 0) - means[k]) / std
        total += abs(z_a - z_b)
    return total / len(features)


# Top 50 most frequent English words — Burrows' Delta features.
_MFW_50 = [
    "the", "and", "to", "of", "a", "in", "that", "it", "was", "is",
    "he", "she", "for", "on", "with", "as", "his", "her", "at", "but",
    "not", "had", "have", "from", "they", "been", "has", "this", "which",
    "or", "an", "were", "we", "their", "would", "be", "there", "if",
    "all", "when", "what", "them", "so", "no", "could", "my", "than",
    "will", "just",
]


def rolling_delta(chapter_texts: list[str],
                  chapter_ids: list[str],
                  window: int = 3) -> list[dict]:
    """Compute rolling Burrows' Delta across chapters.

    Uses a sliding window of *window* chapters. At each position,
    computes Delta between the window and the full-corpus baseline.

    Returns list of {chapter_id, delta, window_start, window_end}.
    """
    if len(chapter_texts) < window:
        return []

    vocab = _MFW_50

    # Full-corpus frequencies (the baseline).
    all_text = " ".join(chapter_texts)
    corpus_freq = _word_freqs(all_text, vocab)

    # Per-chapter frequencies.
    ch_freqs = [_word_freqs(t, vocab) for t in chapter_texts]

    # Compute corpus-level mean and std per feature.
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    for w in vocab:
        vals = [f.get(w, 0.0) for f in ch_freqs]
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        means[w] = mean
        stds[w] = var ** 0.5

    # Sliding window.
    results = []
    for i in range(len(chapter_texts) - window + 1):
        window_text = " ".join(chapter_texts[i:i + window])
        window_freq = _word_freqs(window_text, vocab)
        delta = _burrows_delta(window_freq, corpus_freq, means, stds)
        # Attribute to the center chapter of the window.
        center = i + window // 2
        results.append({
            "chapter_id": chapter_ids[center],
            "delta": round(delta, 4),
            "window_start": chapter_ids[i],
            "window_end": chapter_ids[i + window - 1],
        })

    return results
