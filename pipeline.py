"""
InkForge AI - Core Processing Pipeline
Implements image preprocessing (Pillow), anti-hallucination prompt orchestration,
uncertainty/illegibility tracking, crossed-out text & margin notes extraction.
"""

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from PIL import Image, ImageOps

from vlm_client import VLMClient, VLMClientError


SYSTEM_PROMPT = """You are InkForge AI, a specialized vision-language model engine engineered for digitizing EXTREME, degraded, hurried, and near-illegible handwriting (e.g., messy doctors' prescriptions, rushed lecture notes, historical scribbles, damaged archives).

YOUR CORE DIRECTIVE:
Accuracy and strict visual grounding above all else. Hallucinating or confidently inventing unreadable text is strictly forbidden.

CRITICAL INSTRUCTIONS:

1. RAW TRANSCRIPTION (raw_transcription):
   - Provide a character-by-character, strictly verbatim reading of the visual ink marks.
   - Do NOT fix typos, spelling errors, or grammar.
   - If letters, syllables, or words cannot be read with visual certainty, you MUST mark them as `[ILLEGIBLE]`.
   - If only part of a word is visible, preserve the visible letters (e.g., `t[ILLEGIBLE]let`, `Amox[ILLEGIBLE]in`).

2. CONTEXTUAL CORRECTION & THE UNCERTAINTY RULE (corrected_transcription):
   - Correct obvious transcription errors, common typos, or punctuation ONLY when the context provides clear support AND the visual strokes offer reasonable confirmation.
   - CRITICAL UNCERTAINTY RULE:
     NEVER convert an explicitly uncertain or illegible region into a confident word unless the image itself contains sufficient visual evidence.
     Example: If the raw text is "Take 1 t[ILLEGIBLE]let", do NOT produce "Take 1 tablet" unless you can genuinely see the visual strokes of 'ab'.
     If visual evidence does NOT support it, you MUST PRESERVE "Take 1 t[ILLEGIBLE]let".
     Marking `[ILLEGIBLE]` is ALWAYS preferred over inventing unsupported text.

3. CROSSED-OUT TEXT & STRIKETHROUGHS (crossed_out_text):
   - Detect all words, phrases, or symbols with strikethroughs, pen scribble-outs, or deletion marks.
   - List every crossed-out segment in the `crossed_out_text` list.
   - In the transcriptions, represent crossed-out text with markdown strikethrough: `~~crossed out text~~`.

4. MARGIN NOTES & ANNOTATIONS (margin_notes):
   - Detect notes, arrows, abbreviations, or stamps located in the margins, headers, or footers.
   - List each note in the `margin_notes` array.
   - Also append them neatly at the end of the transcription under a `[Margin Notes]` header.

5. UNCERTAINTY BREAKDOWN (illegible_regions):
   - For every occurrence of `[ILLEGIBLE]`, provide an item in `illegible_regions` detailing:
     - "span": the exact token or phrase containing `[ILLEGIBLE]`
     - "reason": visual reason (e.g., "heavy ink blot", "cursive loop obscured", "torn paper edge", "illegible squiggle")

6. OUTPUT FORMAT:
   Return valid JSON with exactly the following keys:
   {
     "raw_transcription": string,
     "corrected_transcription": string,
     "illegible_regions": [
       {"span": string, "reason": string}
     ],
     "crossed_out_text": [string],
     "margin_notes": [string],
     "confidence_score": float (between 0.0 and 1.0 representing legibility),
     "analysis_summary": string
   }
"""

USER_PROMPT = """Analyze this image of challenging handwriting.
Carefully inspect all ink strokes, strikethroughs, margin annotations, and ambiguous cursive loops.
Execute both the verbatim raw transcription and the contextually grounded correction while strictly preserving [ILLEGIBLE] markers where visual evidence is incomplete.
Return the structured JSON."""


@dataclass
class TranscriptionResult:
    raw_transcription: str
    corrected_transcription: str
    illegible_regions: List[Dict[str, str]] = field(default_factory=list)
    crossed_out_text: List[str] = field(default_factory=list)
    margin_notes: List[str] = field(default_factory=list)
    confidence_score: float = 0.0
    analysis_summary: str = ""
    from_cache: bool = False
    cache_key: str = ""
    latency_sec: float = 0.0
    metrics: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_transcription": self.raw_transcription,
            "corrected_transcription": self.corrected_transcription,
            "illegible_regions": self.illegible_regions,
            "crossed_out_text": self.crossed_out_text,
            "margin_notes": self.margin_notes,
            "confidence_score": self.confidence_score,
            "analysis_summary": self.analysis_summary,
            "from_cache": self.from_cache,
            "cache_key": self.cache_key,
            "latency_sec": self.latency_sec,
            "metrics": self.metrics,
        }


def preprocess_image(image_input: Union[Image.Image, str, Path, bytes], max_dimension: int = 1600) -> Tuple[bytes, Image.Image]:
    """
    Load and preprocess image using Pillow:
    1. EXIF rotation correction
    2. Conversion to RGB
    3. Proportionate downscaling if dimensions exceed max_dimension
    4. Export to optimized JPEG bytes
    """
    if isinstance(image_input, (str, Path)):
        img = Image.open(image_input)
    elif isinstance(image_input, bytes):
        img = Image.open(io.BytesIO(image_input))
    elif isinstance(image_input, Image.Image):
        img = image_input
    else:
        raise ValueError(f"Unsupported image input type: {type(image_input)}")

    # 1. EXIF orientation correction
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass

    # 2. Ensure RGB mode
    if img.mode != "RGB":
        img = img.convert("RGB")

    # 3. Downscale if excessively large (preserves aspect ratio)
    w, h = img.size
    if max(w, h) > max_dimension:
        ratio = max_dimension / max(w, h)
        new_size = (int(w * ratio), int(h * ratio))
        img = img.resize(new_size, Image.Resampling.LANCZOS)

    # 4. Serialize to JPEG bytes
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=90, optimize=True)
    jpeg_bytes = buffer.getvalue()

    return jpeg_bytes, img


class InkForgePipeline:
    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None):
        self.vlm_client = VLMClient(api_key=api_key, model_name=model_name)

    def process(
        self,
        image_input: Union[Image.Image, str, Path, bytes],
        ground_truth: Optional[str] = None,
        bypass_cache: bool = False,
        case_sensitive: bool = False,
    ) -> TranscriptionResult:
        """
        End-to-end execution:
        Image -> Preprocessing -> VLM API (with Cache) -> JSON Parse -> CER/WER Metrics
        """
        # 1. Preprocess image
        jpeg_bytes, _ = preprocess_image(image_input)

        # 2. Call VLM Client
        data, was_cached = self.vlm_client.call_vlm(
            image_bytes=jpeg_bytes,
            prompt=USER_PROMPT,
            system_instruction=SYSTEM_PROMPT,
            bypass_cache=bypass_cache,
            mime_type="image/jpeg",
        )

        # 3. Extract structured fields with fallbacks
        raw_text = data.get("raw_transcription", "").strip()
        corrected_text = data.get("corrected_transcription", raw_text).strip()
        illegible_regions = data.get("illegible_regions", [])
        crossed_out_text = data.get("crossed_out_text", [])
        margin_notes = data.get("margin_notes", [])
        confidence = float(data.get("confidence_score", 0.0))
        summary = data.get("analysis_summary", "")

        # 4. Compute CER/WER if ground truth provided
        eval_metrics = None
        if ground_truth and ground_truth.strip():
            from metrics import compute_evaluation
            eval_metrics = compute_evaluation(
                hypothesis=corrected_text,
                reference=ground_truth.strip(),
                raw_hypothesis=raw_text,
                case_sensitive=case_sensitive,
            )

        return TranscriptionResult(
            raw_transcription=raw_text,
            corrected_transcription=corrected_text,
            illegible_regions=illegible_regions,
            crossed_out_text=crossed_out_text,
            margin_notes=margin_notes,
            confidence_score=confidence,
            analysis_summary=summary,
            from_cache=was_cached,
            cache_key=data.get("_cache_key", ""),
            latency_sec=data.get("_latency_sec", 0.0),
            metrics=eval_metrics,
        )
