"""
test_image_processor.py
────────────────────────
Unit tests for the machine vision inspection pipeline.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "python"))

import numpy as np
import cv2
import pytest
from image_processor import generate_steel_surface, inspect


def test_generated_image_shape():
    img = generate_steel_surface(512, 256)
    assert img.shape == (256, 512)
    assert img.dtype == np.uint8


def test_generated_image_has_content():
    img = generate_steel_surface()
    # Should not be all one color
    assert img.std() > 5.0


def test_inspect_returns_required_keys():
    img    = generate_steel_surface()
    result = inspect(img)
    for key in ("edges", "contours", "defect_regions", "severity_score",
                "severity_level", "annotated_bgr"):
        assert key in result


def test_inspect_detects_defects():
    """Synthetic image has injected defects — must find at least one."""
    img    = generate_steel_surface()
    result = inspect(img, min_defect_area=20)
    assert len(result["defect_regions"]) >= 1


def test_severity_range():
    img    = generate_steel_surface()
    result = inspect(img)
    assert 0.0 <= result["severity_score"] <= 1.0


def test_severity_level_valid():
    img    = generate_steel_surface()
    result = inspect(img)
    assert result["severity_level"] in ("LOW", "MEDIUM", "HIGH")


def test_blank_image_no_defects():
    """A uniform gray image should yield no defects."""
    img    = np.full((256, 512), 128, dtype=np.uint8)
    result = inspect(img, low_thresh=50, high_thresh=150, min_defect_area=50)
    assert len(result["defect_regions"]) == 0
    assert result["severity_score"] == 0.0


def test_annotated_image_is_bgr():
    img    = generate_steel_surface()
    result = inspect(img)
    assert len(result["annotated_bgr"].shape) == 3
    assert result["annotated_bgr"].shape[2] == 3


def test_edges_are_binary():
    img    = generate_steel_surface()
    result = inspect(img)
    unique = np.unique(result["edges"])
    assert all(v in (0, 255) for v in unique)
