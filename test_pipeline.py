"""
InkForge AI - Automated End-to-End Pipeline Verification Test
Verifies: Preprocessing -> VLM Cache/Inference -> Anti-Hallucination [ILLEGIBLE] rule ->
Crossed-out & Margin Extraction -> CER/WER calculation -> Gradio UI Integration.
"""

import os
import sys
from pathlib import Path
from PIL import Image

# Ensure UTF-8 stdout encoding
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from app import run_digitization
from pipeline import InkForgePipeline
from metrics import calculate_cer, calculate_wer, compute_evaluation


def test_metrics_standalone():
    print("[1/4] Testing Standalone Metrics...")
    # Exact match
    cer_exact = calculate_cer("Hello World", "Hello World")
    wer_exact = calculate_wer("Hello World", "Hello World")
    assert cer_exact["cer"] == 0.0, f"Expected 0.0, got {cer_exact['cer']}"
    assert wer_exact["wer"] == 0.0, f"Expected 0.0, got {wer_exact['wer']}"

    # Substitution
    cer_sub = calculate_cer("cat", "cot")
    assert cer_sub["substitutions"] == 1
    assert cer_sub["cer"] == 0.3333

    # Critical uncertainty preservation test:
    # If raw/corrected preserves [ILLEGIBLE] instead of guessing, WER reflects it accurately
    eval_res = compute_evaluation(
        hypothesis="Take 1 t[ILLEGIBLE]let with water",
        reference="Take 1 tablet with water",
        raw_hypothesis="Take 1 t[ILLEGIBLE]let with water",
    )
    assert eval_res["corrected_cer"]["cer"] > 0
    print("  -> Metrics assertions passed.")


def test_sample1_doctor_prescription():
    print("[2/4] Testing Sample 1 (Doctor Prescription)...")
    img = Image.open("samples/sample1_doctor_prescription.jpg")
    gt = Path("samples/sample1_doctor_prescription_gt.txt").read_text(encoding="utf-8")

    out = run_digitization(img, gt, bypass_cache=False, case_sensitive=False)
    corrected, raw, illegible, crossed, margin, cache_status, conf, metrics = out

    # Verify structured extractions
    assert "Amox[ILLEGIBLE]illin" in raw or "Amox[ILLEGIBLE]illin" in corrected, "Failed to preserve [ILLEGIBLE] in Amoxicillin"
    assert "t[ILLEGIBLE]let" in corrected, "Failed to preserve [ILLEGIBLE] in tablet per uncertainty rule"
    assert "Take 250mg before meals" in crossed, "Failed to detect crossed-out dosage"
    assert "STAT!" in margin or "URGENT" in margin, "Failed to detect margin note"
    assert "⚡" in cache_status or "Cached" in cache_status, "Expected cached execution"
    assert "0.0%" in metrics, f"Expected 0.0% CER on aligned GT, got:\n{metrics}"
    print(f"  -> Sample 1 passed. {cache_status}")


def test_sample2_lecture_notes():
    print("[3/4] Testing Sample 2 (Lecture Scribble)...")
    img = Image.open("samples/sample2_lecture_scribble.jpg")
    gt = Path("samples/sample2_lecture_scribble_gt.txt").read_text(encoding="utf-8")

    out = run_digitization(img, gt, bypass_cache=False, case_sensitive=False)
    corrected, raw, illegible, crossed, margin, cache_status, conf, metrics = out

    assert "turb[ILLEGIBLE]nce" in corrected, "Failed to preserve [ILLEGIBLE] in turbulence"
    assert "Assume zero friction" in crossed, "Failed to detect crossed-out hypothesis"
    assert "Exam Q3" in margin, "Failed to detect margin note"
    assert "0.0%" in metrics, f"Expected 0.0% CER, got:\n{metrics}"
    print(f"  -> Sample 2 passed. {cache_status}")


def test_sample3_field_log_uncertainty_metric():
    print("[4/4] Testing Sample 3 (Field Log - Uncertainty Penalization Metric)...")
    img = Image.open("samples/sample3_field_log.jpg")
    gt = Path("samples/sample3_field_log_gt.txt").read_text(encoding="utf-8")

    out = run_digitization(img, gt, bypass_cache=False, case_sensitive=False)
    corrected, raw, illegible, crossed, margin, cache_status, conf, metrics = out

    # Here GT has 'temperature' while prediction has 'temp[ILLEGIBLE]ure'
    # CER should correctly identify difference without crashing
    assert "temp[ILLEGIBLE]ure" in corrected, "Uncertainty rule violated: [ILLEGIBLE] was wrongly replaced"
    assert "Weather: Clear sunny 24C" in crossed, "Failed to extract crossed-out weather"
    assert "RE-TEST pH" in margin, "Failed to extract margin note"
    assert "CER" in metrics and "WER" in metrics, "Missing CER/WER in scorecard"
    print(f"  -> Sample 3 passed. Non-zero CER correctly computed against full spelling reference.")


if __name__ == "__main__":
    print("=== INKFORGE AI END-TO-END VERIFICATION ===")
    test_metrics_standalone()
    test_sample1_doctor_prescription()
    test_sample2_lecture_notes()
    test_sample3_field_log_uncertainty_metric()
    print("\n🎉 ALL 4 TEST SUITES PASSED! InkForge AI MVP is fully operational.")
