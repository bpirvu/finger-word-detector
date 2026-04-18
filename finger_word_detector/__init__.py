"""Detect which word a finger is pointing to in an image of text."""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Word:
    text: str
    bbox: list[list[float]]  # 4 corner points [[x,y], ...]
    confidence: float

    @property
    def center(self) -> tuple[float, float]:
        cx = sum(p[0] for p in self.bbox) / len(self.bbox)
        cy = sum(p[1] for p in self.bbox) / len(self.bbox)
        return (cx, cy)


def detect_fingertip(image: np.ndarray) -> tuple[int, int] | None:
    """Detect index fingertip using MediaPipe Tasks Hand Landmarker.

    Returns (x, y) pixel coordinates or None if no hand found.
    """
    import mediapipe as mp
    from mediapipe.tasks.python.core.base_options import BaseOptions
    from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
    from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
    from mediapipe.tasks.python.vision.hand_landmarker import HandLandmark

    model_asset = resources.files("finger_word_detector").joinpath("models/hand_landmarker.task")
    if not model_asset.is_file():
        raise FileNotFoundError(f"Bundled MediaPipe model is missing: {model_asset}")

    # MediaPipe 0.10.33 treats Delegate.CPU as falsy because its enum value is 0,
    # so an explicit CPU choice is ignored unless we provide a truthy wrapper.
    class _CPUDelegate:
        value = BaseOptions.Delegate.CPU.value

        def __bool__(self) -> bool:
            return True

    with resources.as_file(model_asset) as model_path, HandLandmarker.create_from_options(
        HandLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(model_path),
                delegate=_CPUDelegate(),
            ),
            running_mode=VisionTaskRunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    ) as hands:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        results = hands.detect(mp_image)

        if not results.hand_landmarks:
            return None

        h, w = image.shape[:2]
        # Keep the existing behavior: use the first detected hand.
        hand = results.hand_landmarks[0]
        tip = hand[HandLandmark.INDEX_FINGER_TIP]

        return (int(tip.x * w), int(tip.y * h))


def detect_words(image: np.ndarray, languages: list[str]) -> list[Word]:
    """Detect words with bounding boxes using EasyOCR.

    Multi-word results are split into individual words with
    proportionally subdivided bounding boxes.
    """
    import easyocr

    reader = easyocr.Reader(languages, verbose=False)
    # width_ths controls how aggressively text regions are merged.
    # Lower = more granular (closer to word-level).
    results = reader.readtext(image, width_ths=0.3, paragraph=False)

    words: list[Word] = []
    for bbox, text, conf in results:
        text = text.strip()
        if not text:
            continue

        parts = text.split()
        if len(parts) <= 1:
            words.append(Word(text=text, bbox=bbox, confidence=conf))
        else:
            # Subdivide the bbox proportionally by character count.
            # Add 1 char per inter-word gap so words don't touch.
            char_counts = [len(w) for w in parts]
            total = sum(char_counts) + len(parts) - 1  # spaces between words

            tl = np.array(bbox[0], dtype=float)
            tr = np.array(bbox[1], dtype=float)
            br = np.array(bbox[2], dtype=float)
            bl = np.array(bbox[3], dtype=float)

            offset = 0
            for i, word in enumerate(parts):
                frac_start = offset / total
                frac_end = (offset + len(word)) / total

                wtl = tl + (tr - tl) * frac_start
                wtr = tl + (tr - tl) * frac_end
                wbl = bl + (br - bl) * frac_start
                wbr = bl + (br - bl) * frac_end

                sub_bbox = [wtl.tolist(), wtr.tolist(), wbr.tolist(), wbl.tolist()]
                words.append(Word(text=word, bbox=sub_bbox, confidence=conf))
                offset += len(word) + 1  # +1 for space

    return words


def point_to_bbox_distance(point: tuple[float, float], bbox: list[list[float]]) -> float:
    """Euclidean distance from a point to the nearest edge of an AABB.

    Returns 0 if the point is inside the bounding box.
    """
    x, y = point
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    dx = max(x_min - x, 0.0, x - x_max)
    dy = max(y_min - y, 0.0, y - y_max)
    return math.hypot(dx, dy)


def find_nearest_words(
    fingertip: tuple[int, int], words: list[Word], top_n: int = 3
) -> list[tuple[Word, float]]:
    """Return the top_n nearest words sorted by distance (ascending)."""
    scored = [(w, point_to_bbox_distance(fingertip, w.bbox)) for w in words]
    scored.sort(key=lambda x: x[1])
    return scored[:top_n]


def annotate_image(
    image: np.ndarray,
    fingertip: tuple[int, int],
    words: list[Word],
    selected: Word | None,
) -> np.ndarray:
    """Draw debug overlay: all word boxes, fingertip marker, and selection."""
    vis = image.copy()

    # Draw all word bounding boxes
    for word in words:
        pts = np.array(word.bbox, dtype=np.int32)
        is_selected = word is selected
        color = (0, 220, 0) if is_selected else (180, 180, 180)
        thickness = 2 if is_selected else 1
        cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=thickness)

    # Highlight selected word with filled semi-transparent overlay
    if selected:
        overlay = vis.copy()
        pts = np.array(selected.bbox, dtype=np.int32)
        cv2.fillPoly(overlay, [pts], (0, 220, 0))
        cv2.addWeighted(overlay, 0.25, vis, 0.75, 0, vis)

    # Draw fingertip crosshair
    cv2.circle(vis, fingertip, 14, (0, 0, 255), -1)
    cv2.circle(vis, fingertip, 16, (255, 255, 255), 2)
    cv2.line(vis, (fingertip[0] - 22, fingertip[1]), (fingertip[0] + 22, fingertip[1]), (255, 255, 255), 1)
    cv2.line(vis, (fingertip[0], fingertip[1] - 22), (fingertip[0], fingertip[1] + 22), (255, 255, 255), 1)

    # Label at top
    if selected:
        label = f"Detected: \"{selected.text}\""
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        cv2.rectangle(vis, (5, 5), (tw + 15, th + 20), (0, 0, 0), -1)
        cv2.putText(vis, label, (10, th + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

    return vis


def run(
    image_path: str,
    languages: list[str],
    debug: bool = False,
    debug_output: str | None = None,
    top_n: int = 3,
) -> int:
    """Core pipeline. Returns 0 on success, 1 on failure."""
    path = Path(image_path)
    if not path.is_file():
        print(f"Error: file not found: {path}", file=sys.stderr)
        return 1

    image = cv2.imread(str(path))
    if image is None:
        print(f"Error: could not read image: {path}", file=sys.stderr)
        return 1

    print(f"Image: {path.name} ({image.shape[1]}x{image.shape[0]})")

    # --- Step 1: Fingertip detection ---
    print("Detecting hand...", end=" ", flush=True)
    try:
        fingertip = detect_fingertip(image)
    except Exception as exc:
        print("FAILED")
        print(f"Error: hand detection failed: {exc}", file=sys.stderr)
        return 1
    if fingertip is None:
        print("FAILED")
        print("Error: no hand/finger detected in image.", file=sys.stderr)
        return 1
    print(f"fingertip at ({fingertip[0]}, {fingertip[1]})")

    # --- Step 2: OCR ---
    print(f"Running OCR (languages: {', '.join(languages)})...", end=" ", flush=True)
    words = detect_words(image, languages)
    print(f"found {len(words)} word(s)")

    if not words:
        print("Error: no text detected in image.", file=sys.stderr)
        return 1

    # --- Step 3: Find nearest word ---
    ranked = find_nearest_words(fingertip, words, top_n=top_n)
    selected, dist = ranked[0]

    print()
    print(f"  >>> Pointed word: \"{selected.text}\"  (distance: {dist:.1f}px)")
    if len(ranked) > 1:
        print()
        print("  Runner-up candidates:")
        for word, d in ranked[1:]:
            print(f"    - \"{word.text}\" ({d:.1f}px)")

    # --- Step 4: Debug image ---
    if debug:
        out_path = debug_output or str(path.with_stem(path.stem + "_debug"))
        vis = annotate_image(image, fingertip, words, selected)
        cv2.imwrite(out_path, vis)
        print(f"\n  Debug image saved: {out_path}")

    return 0


def main():
    parser = argparse.ArgumentParser(
        prog="detect-word",
        description="Detect which word a finger is pointing to in an image.",
    )
    parser.add_argument("image", help="Path to a JPG or PNG image file")
    parser.add_argument(
        "-l", "--languages",
        nargs="+",
        default=["en"],
        help="OCR languages (default: en). Examples: en de fr zh_sim",
    )
    parser.add_argument(
        "-d", "--debug",
        action="store_true",
        help="Save an annotated debug image showing detections",
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Path for the debug image (default: <input>_debug.<ext>)",
    )
    parser.add_argument(
        "-n", "--top-n",
        type=int,
        default=3,
        help="Number of nearest-word candidates to show (default: 3)",
    )
    args = parser.parse_args()

    sys.exit(run(
        image_path=args.image,
        languages=args.languages,
        debug=args.debug,
        debug_output=args.output,
        top_n=args.top_n,
    ))


if __name__ == "__main__":
    main()
