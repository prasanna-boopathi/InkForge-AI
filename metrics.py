"""
InkForge AI - Evaluation Metrics (CER / WER)
Pure-Python implementation of Character Error Rate (CER) and Word Error Rate (WER)
with Levenshtein alignment, string normalization, and detailed edit breakdown.
Zero external C-library dependencies.
"""

import re
from typing import Any, Dict, List, Optional, Tuple


def normalize_text(text: str, case_sensitive: bool = False, preserve_illegible: bool = True) -> str:
    """
    Standardize text for fair OCR/HTR evaluation:
    - Normalizes unicode whitespace and newlines
    - Removes multiple spaces
    - Optionally lowercases
    """
    if not text:
        return ""

    normalized = text.strip()

    # Normalize newlines and carriage returns
    normalized = normalized.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")

    # Normalize multiple whitespace characters
    normalized = re.sub(r"\s+", " ", normalized)

    if not case_sensitive:
        normalized = normalized.lower()

    return normalized.strip()


def levenshtein_align(ref_tokens: List[str], hyp_tokens: List[str]) -> Tuple[int, int, int, int]:
    """
    Computes Levenshtein distance and breaks down operations (S, D, I).
    Returns: (substitutions, deletions, insertions, total_distance)
    """
    n = len(ref_tokens)
    m = len(hyp_tokens)

    # Fast path for empty sequences
    if n == 0 and m == 0:
        return 0, 0, 0, 0
    if n == 0:
        return 0, 0, m, m
    if m == 0:
        return 0, n, 0, n

    # Dynamic programming table
    dp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref_tokens[i - 1] == hyp_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j - 1],  # Substitution
                    dp[i - 1][j],      # Deletion
                    dp[i][j - 1]       # Insertion
                )

    total_dist = dp[n][m]

    # Backtrace to count individual operations
    i, j = n, m
    subs, dels, ins = 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref_tokens[i - 1] == hyp_tokens[j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            subs += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            dels += 1
            i -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            ins += 1
            j -= 1
        else:
            # Fallback if multiple paths tie
            if i > 0:
                i -= 1
            elif j > 0:
                j -= 1

    return subs, dels, ins, total_dist


def calculate_cer(reference: str, hypothesis: str, case_sensitive: bool = False) -> Dict[str, Any]:
    """
    Compute Character Error Rate (CER).
    CER = (Substitutions + Deletions + Insertions) / Total Reference Characters
    """
    ref_norm = normalize_text(reference, case_sensitive=case_sensitive)
    hyp_norm = normalize_text(hypothesis, case_sensitive=case_sensitive)

    ref_chars = list(ref_norm)
    hyp_chars = list(hyp_norm)

    n_ref = len(ref_chars)
    if n_ref == 0:
        score = 0.0 if len(hyp_chars) == 0 else 1.0
        return {
            "cer": score,
            "substitutions": 0,
            "deletions": 0,
            "insertions": len(hyp_chars),
            "ref_length": 0,
            "hyp_length": len(hyp_chars),
        }

    subs, dels, ins, dist = levenshtein_align(ref_chars, hyp_chars)
    cer = round(dist / n_ref, 4)

    return {
        "cer": cer,
        "cer_percent": round(cer * 100, 2),
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "ref_length": n_ref,
        "hyp_length": len(hyp_chars),
    }


def calculate_wer(reference: str, hypothesis: str, case_sensitive: bool = False) -> Dict[str, Any]:
    """
    Compute Word Error Rate (WER).
    WER = (Substitutions + Deletions + Insertions) / Total Reference Words
    """
    ref_norm = normalize_text(reference, case_sensitive=case_sensitive)
    hyp_norm = normalize_text(hypothesis, case_sensitive=case_sensitive)

    ref_words = ref_norm.split() if ref_norm else []
    hyp_words = hyp_norm.split() if hyp_norm else []

    n_ref = len(ref_words)
    if n_ref == 0:
        score = 0.0 if len(hyp_words) == 0 else 1.0
        return {
            "wer": score,
            "substitutions": 0,
            "deletions": 0,
            "insertions": len(hyp_words),
            "ref_length": 0,
            "hyp_length": len(hyp_words),
        }

    subs, dels, ins, dist = levenshtein_align(ref_words, hyp_words)
    wer = round(dist / n_ref, 4)

    return {
        "wer": wer,
        "wer_percent": round(wer * 100, 2),
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "ref_length": n_ref,
        "hyp_length": len(hyp_words),
    }


def compute_evaluation(
    hypothesis: str,
    reference: str,
    raw_hypothesis: Optional[str] = None,
    case_sensitive: bool = False,
) -> Dict[str, Any]:
    """
    Comprehensive evaluation returning both CER and WER for the corrected hypothesis,
    and optionally comparing against raw hypothesis to show improvement.
    """
    corrected_cer = calculate_cer(reference, hypothesis, case_sensitive=case_sensitive)
    corrected_wer = calculate_wer(reference, hypothesis, case_sensitive=case_sensitive)

    results = {
        "corrected_cer": corrected_cer,
        "corrected_wer": corrected_wer,
        "cer_display": f"{corrected_cer['cer_percent']}%",
        "wer_display": f"{corrected_wer['wer_percent']}%",
    }

    if raw_hypothesis:
        raw_cer = calculate_cer(reference, raw_hypothesis, case_sensitive=case_sensitive)
        raw_wer = calculate_wer(reference, raw_hypothesis, case_sensitive=case_sensitive)
        results["raw_cer"] = raw_cer
        results["raw_wer"] = raw_wer
        results["cer_delta"] = round(raw_cer["cer_percent"] - corrected_cer["cer_percent"], 2)
        results["wer_delta"] = round(raw_wer["wer_percent"] - corrected_wer["wer_percent"], 2)

    return results
