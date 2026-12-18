# 🖋️ InkForge AI

> **Extreme Bad-Handwriting Digitizer & Anti-Hallucination OCR**  
> *Developed for the HNX26EPS04 Extreme Bad-Handwriting Digitizing Challenge (2-Hour Hackathon MVP)*

---

## ⚡ Quick Start

### 1. Requirements & Setup
All dependencies are standard and pure-Python:
```bash
pip install -r requirements.txt
```

### 2. Configure API Key (Optional for cached presets)
Add your Gemini API key to `.env`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
VLM_MODEL=gemini-2.5-flash
```
*(Preloaded samples run instantly in offline mode using the disk cache without an API key!)*

### 3. Run the Gradio App
```bash
python app.py
```
Open your browser at `http://127.0.0.1:7860`.

### 4. Run Automated End-to-End Tests
```bash
python test_pipeline.py
```

---

## 🔬 Core Differentiators & Judging Alignment

### 1. The Critical Uncertainty Rule (Hallucination Suppression)
Conventional OCR/LLM systems hallucinate plausible words when handwriting is degraded. InkForge AI enforces a strict multi-tier rule:
- **Raw Layer:** Character-level verbatim reading. Any ambiguous or degraded stroke is tagged as `[ILLEGIBLE]`.
- **Correction Layer:** Contextual grammar/spelling corrections are allowed **only** when visual stroke evidence is preserved. If raw is `Take 1 t[ILLEGIBLE]let`, the system **never** guesses `tablet` unless visual strokes support it.

### 2. Specialized Handwriting Extraction
- **✂️ Crossed-Out Text:** Automatically identifies pen strikethroughs, scribbled deletions, and obsolete notes.
- **📌 Margin Notes:** Extracts perimeter scribbles, stamps, arrows, and header/footer annotations.

### 3. Objective Benchmarking (CER / WER)
- Pure-Python Levenshtein algorithm measuring **Character Error Rate (CER)** and **Word Error Rate (WER)**.
- Compares corrected vs. raw transcription against reference ground truth to show quantifiable improvement deltas.

### 4. Deterministic SHA-256 JSON Caching
- Key computed via `SHA256(image_bytes + prompt_version + model_name)`.
- Eliminates latency and API quota exhaustion during live judging presentations (50ms response time on cached samples).
