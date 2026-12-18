"""
InkForge AI - Extreme Bad-Handwriting Digitizer
Gradio Web Interface (HNX26EPS04 2-Hour MVP)
"""

import os
import sys
from pathlib import Path
from typing import Optional

# Ensure UTF-8 output on Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import gradio as gr
from PIL import Image

from pipeline import InkForgePipeline
from vlm_client import VLMClientError

pipeline = InkForgePipeline()

SAMPLES_DIR = Path(__file__).parent / "samples"


def format_illegible_markdown(illegible_regions) -> str:
    if not illegible_regions:
        return "✅ *No illegible regions detected. All text visually verified.*"
    md = ["| Ambiguous / [ILLEGIBLE] Span | Visual Reason |", "| :--- | :--- |"]
    for item in illegible_regions:
        span = item.get("span", "[ILLEGIBLE]")
        reason = item.get("reason", "Visually ambiguous or degraded strokes")
        md.append(f"| `{span}` | {reason} |")
    return "\n".join(md)


def format_list_markdown(items, empty_msg: str) -> str:
    if not items:
        return f"*{empty_msg}*"
    return "\n".join([f"- `{item}`" for item in items])


def format_metrics_markdown(metrics) -> str:
    if not metrics:
        return "*Ground truth not provided. Enter ground truth above to view CER/WER benchmark.*"

    c_cer = metrics.get("corrected_cer", {})
    c_wer = metrics.get("corrected_wer", {})
    r_cer = metrics.get("raw_cer", {})
    r_wer = metrics.get("raw_wer", {})

    md = [
        "### 📊 Benchmark Evaluation Metrics",
        f"- **Corrected CER (Character Error Rate):** **{metrics.get('cer_display', 'N/A')}** "
        f"*(Subs: {c_cer.get('substitutions', 0)}, Dels: {c_cer.get('deletions', 0)}, Ins: {c_cer.get('insertions', 0)} | Ref Chars: {c_cer.get('ref_length', 0)})*",
        f"- **Corrected WER (Word Error Rate):** **{metrics.get('wer_display', 'N/A')}** "
        f"*(Subs: {c_wer.get('substitutions', 0)}, Dels: {c_wer.get('deletions', 0)}, Ins: {c_wer.get('insertions', 0)} | Ref Words: {c_wer.get('ref_length', 0)})*",
    ]

    if r_cer and r_wer:
        cer_delta = metrics.get("cer_delta", 0.0)
        wer_delta = metrics.get("wer_delta", 0.0)
        md.append("\n**Comparison Against Raw Transcription:**")
        md.append(f"- Raw CER: {r_cer.get('cer_percent', 0.0)}% → Corrected CER: {c_cer.get('cer_percent', 0.0)}% "
                  f"(Improvement: **{cer_delta}%**)")
        md.append(f"- Raw WER: {r_wer.get('wer_percent', 0.0)}% → Corrected WER: {c_wer.get('wer_percent', 0.0)}% "
                  f"(Improvement: **{wer_delta}%**)")

    return "\n".join(md)


def run_digitization(
    image: Optional[Image.Image],
    ground_truth: str,
    bypass_cache: bool,
    case_sensitive: bool,
):
    if image is None:
        return (
            "",  # corrected
            "",  # raw
            "*Please upload an image or choose one of the sample presets below.*",  # illegible
            "*None*",  # crossed_out
            "*None*",  # margin_notes
            "⚠️ **Status:** No image provided.",  # cache status
            "Legibility: --",  # confidence
            "*Ground truth not provided.*",  # metrics
        )

    try:
        result = pipeline.process(
            image_input=image,
            ground_truth=ground_truth,
            bypass_cache=bypass_cache,
            case_sensitive=case_sensitive,
        )

        if result.from_cache:
            cache_status = f"⚡ **Cached Response** (Retrieved in {result.latency_sec}s | Key: `{result.cache_key[:12]}`)"
        else:
            cache_status = f"🌐 **Live VLM Call** (Completed in {result.latency_sec}s | Key: `{result.cache_key[:12]}`)"

        confidence_badge = f"**Visual Legibility Score:** {round(result.confidence_score * 100, 1)}%"
        illegible_md = format_illegible_markdown(result.illegible_regions)
        crossed_md = format_list_markdown(result.crossed_out_text, "No crossed-out text found")
        margin_md = format_list_markdown(result.margin_notes, "No margin notes found")
        metrics_md = format_metrics_markdown(result.metrics)

        return (
            result.corrected_transcription,
            result.raw_transcription,
            illegible_md,
            crossed_md,
            margin_md,
            cache_status,
            confidence_badge,
            metrics_md,
        )

    except VLMClientError as vce:
        error_msg = f"❌ **Error:** {str(vce)}"
        return ("", "", error_msg, "", "", "⚠️ **Status:** VLM Request Failed", "Legibility: --", "")
    except Exception as e:
        error_msg = f"❌ **Unexpected Error:** {str(e)}"
        return ("", "", error_msg, "", "", "⚠️ **Status:** Pipeline Error", "Legibility: --", "")


# Build Gradio UI
with gr.Blocks(title="InkForge AI - Extreme Bad-Handwriting Digitizer") as demo:
    gr.Markdown(
        """
        # 🖋️ InkForge AI
        ### Extreme Bad-Handwriting Digitizer & Anti-Hallucination OCR (HNX26EPS04 MVP)
        Transcribes degraded, hurried, and ambiguous handwriting.
        **Anti-Hallucination Policy:** Unsupported strokes are marked `[ILLEGIBLE]`. Contextual correction will **never** guess missing words without visual proof.
        """
    )

    with gr.Row():
        # Left Column: Inputs & Actions
        with gr.Column(scale=1):
            image_input = gr.Image(type="pil", label="1. Upload Handwriting Image")
            gt_input = gr.Textbox(
                lines=4,
                placeholder="Paste reference text here to compute CER and WER benchmarks...",
                label="2. Ground Truth Text (Optional for Benchmark)",
            )

            with gr.Row():
                bypass_cache = gr.Checkbox(
                    label="Bypass Cache (Force Live API)",
                    value=False,
                )
                case_sensitive = gr.Checkbox(
                    label="Case-Sensitive Eval",
                    value=False,
                )

            process_btn = gr.Button("🚀 Digitize Handwriting", variant="primary")
            cache_status_badge = gr.Markdown("ℹ️ **Status:** Ready. Select a sample or upload an image.")

        # Right Column: Digitized Results & Verification
        with gr.Column(scale=1):
            confidence_display = gr.Markdown("📊 **Visual Legibility Score:** --")

            corrected_output = gr.Textbox(
                lines=7,
                label="✨ Clean Corrected Text (Editable)",
                interactive=True,
            )

            with gr.Accordion("🔍 Raw Verbatim Transcription (Uncorrected Visual Read)", open=False):
                raw_output = gr.Textbox(
                    lines=5,
                    label="Raw Visual Transcription",
                    interactive=False,
                )

            with gr.Row():
                with gr.Column():
                    gr.Markdown("#### ⚠️ Uncertain / [ILLEGIBLE] Regions")
                    illegible_display = gr.Markdown("*Awaiting processing...*")
                with gr.Column():
                    gr.Markdown("#### ✂️ Crossed-Out Text")
                    crossed_out_display = gr.Markdown("*Awaiting processing...*")
                with gr.Column():
                    gr.Markdown("#### 📌 Margin Notes")
                    margin_notes_display = gr.Markdown("*Awaiting processing...*")

            metrics_display = gr.Markdown(
                "### 📊 Benchmark Evaluation Metrics\n*Ground truth not provided.*"
            )

    # Sample Presets for Judges
    gr.Markdown("---")
    gr.Markdown("### 📂 Quick Test Presets (1-Click Judging Demos)")

    sample1_img = str(SAMPLES_DIR / "sample1_doctor_prescription.jpg")
    sample1_gt = (SAMPLES_DIR / "sample1_doctor_prescription_gt.txt").read_text(encoding="utf-8") if (SAMPLES_DIR / "sample1_doctor_prescription_gt.txt").exists() else ""

    sample2_img = str(SAMPLES_DIR / "sample2_lecture_scribble.jpg")
    sample2_gt = (SAMPLES_DIR / "sample2_lecture_scribble_gt.txt").read_text(encoding="utf-8") if (SAMPLES_DIR / "sample2_lecture_scribble_gt.txt").exists() else ""

    sample3_img = str(SAMPLES_DIR / "sample3_field_log.jpg")
    sample3_gt = (SAMPLES_DIR / "sample3_field_log_gt.txt").read_text(encoding="utf-8") if (SAMPLES_DIR / "sample3_field_log_gt.txt").exists() else ""

    gr.Examples(
        examples=[
            [sample1_img, sample1_gt],
            [sample2_img, sample2_gt],
            [sample3_img, sample3_gt],
        ],
        inputs=[image_input, gt_input],
        label="Click any preset sample below to populate the image and ground truth automatically:",
    )

    # Wire event handler
    process_btn.click(
        fn=run_digitization,
        inputs=[image_input, gt_input, bypass_cache, case_sensitive],
        outputs=[
            corrected_output,
            raw_output,
            illegible_display,
            crossed_out_display,
            margin_notes_display,
            cache_status_badge,
            confidence_display,
            metrics_display,
        ],
    )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7862, share=True)
