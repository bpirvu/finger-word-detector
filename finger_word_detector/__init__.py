"""Detect which word a finger is pointing to in an image of text."""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import cv2
import json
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


def bbox_bounds(bbox: list[list[float]]) -> tuple[float, float, float, float]:
    """Return (x_min, y_min, x_max, y_max) for a word bbox."""
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    return min(xs), min(ys), max(xs), max(ys)


def point_to_interval_distance(value: float, low: float, high: float) -> float:
    """Distance from a scalar point to a closed interval."""
    return max(low - value, 0.0, value - high)


def detect_fingertip(image: np.ndarray) -> tuple[int, int] | None:
    """Detect index fingertip using MediaPipe first, then a contour fallback.

    Returns (x, y) pixel coordinates or None if no hand found.
    """
    fingertip, _ = detect_fingertip_with_method(image)
    return fingertip


def detect_fingertip_with_method(image: np.ndarray) -> tuple[tuple[int, int] | None, str]:
    """Detect a fingertip and report which detector succeeded."""
    fingertip = _detect_fingertip_with_mediapipe(image)
    if fingertip is not None:
        return fingertip, "mediapipe"

    fingertip = _detect_fingertip_with_skin_contour(image)
    if fingertip is not None:
        return fingertip, "skin-contour"

    return None, "none"


def _detect_fingertip_with_mediapipe(image: np.ndarray) -> tuple[int, int] | None:
    """Detect index fingertip using MediaPipe Tasks Hand Landmarker."""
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


def _detect_fingertip_with_skin_contour(image: np.ndarray) -> tuple[int, int] | None:
    """Fallback fingertip detector for partial hands entering from the frame edge.

    This is intentionally simple: isolate the largest skin-colored contour,
    estimate where it enters the frame, and pick the hull point farthest from
    that anchor as the fingertip candidate.
    """
    height, width = image.shape[:2]
    if height == 0 or width == 0:
        return None

    max_dim = 1024
    scale = min(1.0, max_dim / max(height, width))
    if scale < 1.0:
        small = cv2.resize(image, (int(width * scale), int(height * scale)))
    else:
        small = image.copy()

    ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(
        ycrcb,
        np.array([0, 135, 85], dtype=np.uint8),
        np.array([255, 180, 135], dtype=np.uint8),
    )
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), dtype=np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), dtype=np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = small.shape[0] * small.shape[1] * 0.01
    contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not contours:
        return None

    margin = max(10, int(round(0.05 * max(small.shape[:2]))))

    def edge_points(points: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "left": points[points[:, 0] <= margin],
            "right": points[points[:, 0] >= small.shape[1] - 1 - margin],
            "top": points[points[:, 1] <= margin],
            "bottom": points[points[:, 1] >= small.shape[0] - 1 - margin],
        }

    best_contour: np.ndarray | None = None
    best_anchor_points: np.ndarray | None = None
    best_score = -1.0

    for contour in contours:
        points = contour[:, 0, :].astype(np.float32)
        by_edge = edge_points(points)
        edge_name, anchor_points = max(by_edge.items(), key=lambda item: len(item[1]))
        area = cv2.contourArea(contour)

        # Prefer large contours that plausibly enter from the frame boundary.
        score = float(area)
        if len(anchor_points) >= 8:
            score *= 1.5
        elif edge_name == "bottom":
            score *= 1.1

        if score > best_score:
            best_score = score
            best_contour = contour
            best_anchor_points = anchor_points

    if best_contour is None:
        return None

    points = best_contour[:, 0, :].astype(np.float32)
    anchor_points = best_anchor_points if best_anchor_points is not None else np.empty((0, 2), dtype=np.float32)
    if len(anchor_points) < 8:
        anchor_points = points[points[:, 1] >= small.shape[0] * 0.75]
    if len(anchor_points) == 0:
        anchor_points = points

    anchor = anchor_points.mean(axis=0)
    hull = cv2.convexHull(best_contour)[:, 0, :].astype(np.float32)
    distances = np.linalg.norm(hull - anchor, axis=1)
    tip = hull[np.argmax(distances)]

    return (int(tip[0] / scale), int(tip[1] / scale))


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
    x_min, y_min, x_max, y_max = bbox_bounds(bbox)
    dx = point_to_interval_distance(x, x_min, x_max)
    dy = point_to_interval_distance(y, y_min, y_max)
    return math.hypot(dx, dy)


def _selection_window(words: list[Word]) -> tuple[float, float, float]:
    """Estimate a local text window for north-of-fingertip matching."""
    heights = []
    for word in words:
        _, y_min, _, y_max = bbox_bounds(word.bbox)
        heights.append(max(1.0, y_max - y_min))

    median_height = float(np.median(heights)) if heights else 24.0
    corridor = max(40.0, 2.5 * median_height)
    north_band = max(30.0, 3.0 * median_height)
    touch_tolerance = max(2.0, 0.12 * median_height)
    return corridor, north_band, touch_tolerance


def find_pointed_words(
    fingertip: tuple[int, int], words: list[Word], top_n: int = 3
) -> list[tuple[Word, float]]:
    """Return the top_n candidate words, preferring text just north of the finger.

    The primary match window is a narrow vertical corridor above the fingertip.
    If no plausible word falls in that window, fall back to pure nearest-box
    distance so off-angle photos still return something sensible.
    """
    x, y = fingertip
    corridor, north_band, touch_tolerance = _selection_window(words)

    scored: list[tuple[tuple[float, ...], Word, float]] = []

    for word in words:
        x_min, y_min, x_max, y_max = bbox_bounds(word.bbox)
        dx = point_to_interval_distance(x, x_min, x_max)
        distance = point_to_bbox_distance(fingertip, word.bbox)
        north_gap = max(y - y_max, 0.0)
        vertical_overlap = y_min - touch_tolerance <= y <= y_max + touch_tolerance

        if dx <= corridor and y_max <= y + touch_tolerance and north_gap <= north_band:
            key = (0.0, dx, north_gap, distance, -word.confidence)
        elif dx <= corridor and vertical_overlap:
            key = (1.0, dx, distance, north_gap, -word.confidence)
        else:
            key = (2.0, distance, dx, north_gap, -word.confidence)

        scored.append((key, word, distance))

    scored.sort(key=lambda item: item[0])
    return [(word, distance) for _, word, distance in scored[:top_n]]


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


def write_json_file(path: Path, payload: object) -> None:
    """Write a single JSON document to a local file."""
    path.write_text(json.dumps(payload, ensure_ascii=True) + "\n", encoding="utf-8")


def run(
    image_path: str,
    languages: list[str],
    debug: bool = False,
    debug_output: str | None = None,
    top_n: int = 3,
    json_output: bool = False,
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

    if not json_output:
        print(f"Image: {path.name} ({image.shape[1]}x{image.shape[0]})")

    # --- Step 1: Fingertip detection ---
    if not json_output:
        print("Detecting hand...", end=" ", flush=True)
    try:
        fingertip, fingertip_method = detect_fingertip_with_method(image)
    except Exception as exc:
        if not json_output:
            print("FAILED")
        print(f"Error: hand detection failed: {exc}", file=sys.stderr)
        return 1
    if fingertip is None:
        if not json_output:
            print("FAILED")
        print("Error: no hand/finger detected in image.", file=sys.stderr)
        return 1
    if not json_output:
        if fingertip_method == "mediapipe":
            print(f"fingertip at ({fingertip[0]}, {fingertip[1]})")
        else:
            print(f"fingertip at ({fingertip[0]}, {fingertip[1]}) via {fingertip_method} fallback")

    # --- Step 2: OCR ---
    if not json_output:
        print(f"Running OCR (languages: {', '.join(languages)})...", end=" ", flush=True)
    words = detect_words(image, languages)
    if not json_output:
        print(f"found {len(words)} word(s)")

    if not words:
        print("Error: no text detected in image.", file=sys.stderr)
        return 1

    # --- Step 3: Find pointed word ---
    ranked = find_pointed_words(fingertip, words, top_n=top_n)
    selected, dist = ranked[0]

    if not json_output:
        print()
        print(f"  >>> Pointed word: \"{selected.text}\"  (box distance: {dist:.1f}px)")
        if len(ranked) > 1:
            print()
            print("  Runner-up candidates:")
            for word, d in ranked[1:]:
                print(f"    - \"{word.text}\" (box distance: {d:.1f}px)")

    # --- Step 4: Debug image ---
    if debug:
        out_path = debug_output or str(path.with_stem(path.stem + "_debug"))
        vis = annotate_image(image, fingertip, words, selected)
        if not cv2.imwrite(out_path, vis):
            print(f"Error: could not write debug image: {out_path}", file=sys.stderr)
            return 1
        if not json_output:
            print(f"\n  Debug image saved: {out_path}")

    if json_output:
        json_path = path.with_suffix(".json")
        try:
            write_json_file(json_path, [word.text for word, _ in ranked])
        except OSError as exc:
            print(f"Error: could not write json output: {json_path} ({exc})", file=sys.stderr)
            return 1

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
    parser.add_argument(
        "--json",
        action="store_true",
        help="Write a JSON array of candidate words to <image>.json, best match first",
    )
    args = parser.parse_args()

    sys.exit(run(
        image_path=args.image,
        languages=args.languages,
        debug=args.debug,
        debug_output=args.output,
        top_n=args.top_n,
        json_output=args.json,
    ))


if __name__ == "__main__":
    main()
