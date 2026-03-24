"""
image_processor.py
──────────────────
Simulates a machine vision module for steel surface inspection.

Pipeline:
  1. Load (or generate) a steel surface image
  2. Grayscale + Gaussian blur
  3. Canny edge detection
  4. Contour analysis → defect region extraction
  5. Severity scoring
  6. Annotated output image

Usage:
    python image_processor.py                          # generate synthetic image
    python image_processor.py --image path/to/img.png
"""

import argparse
import numpy as np
import cv2
import os


# ── Synthetic steel surface image ─────────────────────────────────────────────
def generate_steel_surface(width: int = 512, height: int = 256) -> np.ndarray:
    """
    Generate a plausible grayscale steel surface with:
      - Brushed-metal texture (Gaussian noise + horizontal motion blur)
      - 2–4 injected defects (scratches / pits)
    """
    rng = np.random.default_rng(7)

    # Base: mid-gray with noise
    img = rng.integers(110, 160, (height, width), dtype=np.uint8)

    # Horizontal brushed texture
    kernel = np.ones((1, 15), np.float32) / 15
    img    = cv2.filter2D(img, -1, kernel)

    # Inject scratch defect 1 – diagonal line
    cv2.line(img, (80, 40), (200, 90), 40, 3)

    # Inject pit defect 2 – dark ellipse
    cv2.ellipse(img, (320, 130), (22, 10), 30, 0, 360, 30, -1)

    # Inject scratch defect 3 – thin horizontal
    cv2.line(img, (380, 60), (480, 65), 45, 2)

    # Light Gaussian blur to smooth edges
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return img


# ── Core inspection pipeline ───────────────────────────────────────────────────
def inspect(image: np.ndarray, low_thresh: int = 40, high_thresh: int = 120,
            min_defect_area: int = 30) -> dict:
    """
    Run full defect inspection pipeline.
    Returns dict with: edges, contours, defect_regions, severity_score, annotated_bgr
    """
    # 1. Ensure grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # 2. Denoise
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.2)

    # 3. Canny edge detection
    edges = cv2.Canny(blurred, low_thresh, high_thresh)

    # 4. Dilate edges to connect nearby fragments
    kernel   = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilated  = cv2.dilate(edges, kernel, iterations=2)

    # 5. Find contours
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    # 6. Filter by minimum area → defect candidates
    defects = [c for c in contours if cv2.contourArea(c) >= min_defect_area]

    # 7. Severity score: ratio of defect-covered pixels to total image area
    total_px    = gray.shape[0] * gray.shape[1]
    defect_px   = sum(cv2.contourArea(c) for c in defects)
    severity    = min(1.0, defect_px / total_px * 50)  # scale to 0–1

    # 8. Annotated BGR image
    if len(image.shape) == 2:
        annotated = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        annotated = image.copy()

    for i, c in enumerate(defects):
        x, y, w, h = cv2.boundingRect(c)
        color = (0, 0, 220) if severity > 0.5 else (0, 165, 255)  # red / orange
        cv2.rectangle(annotated, (x, y), (x+w, y+h), color, 2)
        cv2.putText(annotated, f"D{i+1}", (x, y-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    # Severity label overlay
    level = "HIGH" if severity > 0.6 else "MEDIUM" if severity > 0.3 else "LOW"
    bar_color = (0,0,200) if level=="HIGH" else (0,140,255) if level=="MEDIUM" else (0,200,60)
    cv2.rectangle(annotated, (8, 8), (220, 32), (20,20,20), -1)
    cv2.putText(annotated,
                f"Defects: {len(defects)}  Severity: {severity:.2f} [{level}]",
                (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, bar_color, 1)

    return {
        "edges":         edges,
        "contours":      contours,
        "defect_regions": defects,
        "severity_score": round(severity, 4),
        "severity_level": level,
        "annotated_bgr":  annotated,
    }


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image",    default=None, help="Path to input image")
    parser.add_argument("--low",      type=int, default=40,  help="Canny low threshold")
    parser.add_argument("--high",     type=int, default=120, help="Canny high threshold")
    parser.add_argument("--min-area", type=int, default=30,  help="Min defect area (px²)")
    args = parser.parse_args()

    os.makedirs("../../data", exist_ok=True)

    # Load or generate image
    if args.image and os.path.exists(args.image):
        img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
        print(f"[VISION] Loaded image: {args.image}  ({img.shape[1]}×{img.shape[0]})")
    else:
        print("[VISION] Generating synthetic steel surface image...")
        img = generate_steel_surface()
        cv2.imwrite("../../data/sample_defect_image.png", img)
        print("[VISION] Saved → data/sample_defect_image.png")

    print(f"[VISION] Image size: {img.shape[1]}×{img.shape[0]}")
    print(f"[VISION] Running Canny edge detection (low={args.low}, high={args.high})...")

    result = inspect(img, args.low, args.high, args.min_area)

    print(f"[VISION] Contours found:  {len(result['contours'])}")
    print(f"[VISION] Defect regions:  {len(result['defect_regions'])}")
    print(f"[VISION] Severity score:  {result['severity_score']}  [{result['severity_level']}]")

    out_path = "../../data/output_annotated.png"
    cv2.imwrite(out_path, result["annotated_bgr"])
    print(f"[VISION] Annotated image saved → {out_path}")

    edge_path = "../../data/output_edges.png"
    cv2.imwrite(edge_path, result["edges"])
    print(f"[VISION] Edge map saved       → {edge_path}")


if __name__ == "__main__":
    main()
