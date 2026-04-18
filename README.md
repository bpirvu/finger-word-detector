# finger-word-detector

Detect which word a finger is pointing to in a photo of text.

**How it works:** MediaPipe Tasks Hand Landmarker detects the index fingertip coordinates → EasyOCR extracts word-level bounding boxes → nearest-word lookup by point-to-bbox distance. No LLM involved — fully deterministic spatial matching.

## Setup

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.10+.

```bash
cd finger-word-detector
uv sync
```

The repo bundles the official MediaPipe hand-landmarker model. First run still downloads EasyOCR language models (~100 MB for English). This is a one-time cost.

## Usage

```bash
# Basic — prints the detected word
uv run detect-word photo.jpg

# With debug image — saves annotated overlay showing fingertip + all word boxes
uv run detect-word photo.jpg --debug

# Custom debug output path
uv run detect-word photo.jpg --debug --output result.png

# Multiple OCR languages
uv run detect-word photo.jpg --languages en de

# Show top 5 candidates instead of default 3
uv run detect-word photo.jpg --top-n 5
```

### Example output

```
Image: photo.jpg (3024x4032)
Detecting hand... fingertip at (1482, 2105)
Running OCR (languages: en)... found 47 word(s)

  >>> Pointed word: "algorithm"  (distance: 12.3px)

  Runner-up candidates:
    - "the" (45.1px)
    - "uses" (62.8px)
```

## Tips for best results

- **Shoot straight-on.** Perspective-skewed pages hurt OCR accuracy. If you can't reshoot, consider adding a preprocessing step with `cv2.getPerspectiveTransform`.
- **Good lighting.** Shadows and uneven lighting degrade OCR. Flash is fine.
- **Point clearly.** Extend your index finger; keep other fingers curled. MediaPipe needs to see the full hand to locate the fingertip.
- **Don't cover the word.** Point *next to* or *just above* the target word rather than directly on top of it — your finger occludes the text and OCR can't read what it can't see.

## Supported languages

EasyOCR supports 80+ languages. Pass language codes via `--languages`:

```bash
# German
uv run detect-word photo.jpg -l de

# Chinese simplified + English
uv run detect-word photo.jpg -l ch_sim en

# Japanese
uv run detect-word photo.jpg -l ja
```

Full list: https://www.jaided.ai/easyocr/

## How it works (detail)

1. **MediaPipe Tasks Hand Landmarker** → 21 hand landmarks → landmark #8 = index fingertip → pixel (x, y)
2. **EasyOCR** → text regions with 4-corner bounding boxes; multi-word regions are split proportionally by character count
3. **Point-to-AABB distance** → for each word box, compute Euclidean distance from fingertip to nearest box edge (0 if inside) → pick minimum
4. **Debug overlay** (optional) → annotated image with all boxes, fingertip marker, and highlighted selection
