# finger-word-detector

Detect which word a finger is pointing to in a photo of text.

**How it works:** MediaPipe Tasks Hand Landmarker detects the index fingertip coordinates, with a skin-contour fallback for partial pointing fingers → EasyOCR extracts word-level bounding boxes → a north-biased matcher prefers words in a narrow column just above the fingertip, then falls back to nearest-box distance when no such candidate exists. No LLM involved — fully deterministic spatial matching.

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

# Write a JSON array of candidate words to photo.json, best match first
uv run detect-word photo.jpg --json
```

### Example output

```
Image: photo.jpg (3024x4032)
Detecting hand... fingertip at (1482, 2105)
Running OCR (languages: en)... found 47 word(s)

  >>> Pointed word: "algorithm"  (box distance: 12.3px)

  Runner-up candidates:
    - "the" (box distance: 45.1px)
    - "uses" (box distance: 62.8px)
```

### JSON output

```json
["algorithm", "the", "uses"]
```

With `photo.jpg`, the JSON output is written to `photo.json` in the same directory.

## Tips for best results

- **Shoot straight-on.** Perspective-skewed pages hurt OCR accuracy. If you can't reshoot, consider adding a preprocessing step with `cv2.getPerspectiveTransform`.
- **Good lighting.** Shadows and uneven lighting degrade OCR. Flash is fine.
- **Point clearly.** Extend your index finger; keep other fingers curled. MediaPipe needs to see the full hand to locate the fingertip.
- **Don't cover the word.** Point *next to* or *just below* the target word rather than directly on top of it — the matcher prefers text north of the fingertip, and OCR can't read text your finger fully occludes.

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
2. **Contour fallback** → if MediaPipe misses a partial hand, isolate the largest skin-colored contour and pick the hull point farthest from the frame-edge anchor
3. **EasyOCR** → text regions with 4-corner bounding boxes; multi-word regions are split proportionally by character count
4. **North-biased word matching** → prefer words in a narrow corridor above the fingertip; if no plausible candidate exists there, fall back to Euclidean point-to-box distance
5. **Debug overlay** (optional) → annotated image with all boxes, fingertip marker, and highlighted selection
