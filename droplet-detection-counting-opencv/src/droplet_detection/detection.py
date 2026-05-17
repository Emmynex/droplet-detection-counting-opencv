"""Droplet contour detection and inner/outer droplet matching."""

from __future__ import annotations

import math
from typing import Any

import cv2 as cv
import numpy as np

from .config import DropletConfig
from .segmentation import preprocess_and_segment


def calculate_circularity(contour: np.ndarray) -> float:
    """Calculate contour circularity using 4πA/P²."""
    area = cv.contourArea(contour)
    perimeter = cv.arcLength(contour, True)
    if perimeter == 0:
        return 0.0
    return float((4 * math.pi * area) / (perimeter ** 2))


def detect_outer_wrap_contours(frame: np.ndarray, config: DropletConfig) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Detect outer droplet/wrap contours using grayscale + Otsu segmentation.

    This detects an actual outer contour instead of drawing an enlarged circle around
    the inner droplet, which gives a more faithful outline when the wrap is irregular.
    """
    roi = frame[config.roi_y1:config.roi_y2, config.roi_x1:config.roi_x2].copy()

    gray = cv.cvtColor(roi, cv.COLOR_BGR2GRAY)
    blurred = cv.GaussianBlur(gray, (7, 7), 0)
    _, binary = cv.threshold(blurred, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)

    kernel = cv.getStructuringElement(
        cv.MORPH_ELLIPSE,
        (config.outer_morph_kernel_size, config.outer_morph_kernel_size),
    )
    opened = cv.morphologyEx(binary, cv.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv.morphologyEx(opened, cv.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv.findContours(cleaned, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    outer_candidates: list[dict[str, Any]] = []

    for contour in contours:
        area = cv.contourArea(contour)
        if area < config.outer_min_contour_area or area > config.outer_max_contour_area:
            continue

        x, y, w, h = cv.boundingRect(contour)
        if h == 0:
            continue

        aspect_ratio = w / h
        circularity = calculate_circularity(contour)

        if aspect_ratio > config.outer_max_aspect_ratio:
            continue
        if circularity < config.outer_min_circularity:
            continue

        contour_full = contour + np.array([[[config.roi_x1, config.roi_y1]]])
        x_full = x + config.roi_x1
        y_full = y + config.roi_y1

        moments = cv.moments(contour_full)
        if moments["m00"] != 0:
            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])
        else:
            cx = x_full + w // 2
            cy = y_full + h // 2

        outer_candidates.append(
            {
                "outer_contour": contour_full,
                "outer_bbox": (x_full, y_full, w, h),
                "outer_centroid": (cx, cy),
                "outer_area": float(area),
                "outer_circularity": float(circularity),
                "outer_aspect_ratio": float(aspect_ratio),
            }
        )

    return outer_candidates, cleaned


def match_outer_wrap_to_inner(inner_centroid: tuple[int, int], outer_candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Match an inner droplet centroid to its most likely outer contour."""
    if not outer_candidates:
        return None

    containing_candidates = []
    for outer in outer_candidates:
        inside = cv.pointPolygonTest(
            outer["outer_contour"],
            (float(inner_centroid[0]), float(inner_centroid[1])),
            False,
        )
        if inside >= 0:
            containing_candidates.append(outer)

    if containing_candidates:
        return min(containing_candidates, key=lambda item: item["outer_area"])

    return min(
        outer_candidates,
        key=lambda item: (item["outer_centroid"][0] - inner_centroid[0]) ** 2
        + (item["outer_centroid"][1] - inner_centroid[1]) ** 2,
    )


def detect_droplets(frame: np.ndarray, config: DropletConfig) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Detect inner droplets, match outer wraps, and return detections plus mask."""
    _, cleaned_mask = preprocess_and_segment(frame, config)
    outer_candidates, _ = detect_outer_wrap_contours(frame, config)

    contours, _ = cv.findContours(cleaned_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    detections: list[dict[str, Any]] = []

    for contour in contours:
        area = cv.contourArea(contour)
        if area < config.min_contour_area or area > config.max_contour_area:
            continue

        x, y, w, h = cv.boundingRect(contour)
        if h == 0:
            continue

        aspect_ratio = w / h
        circularity = calculate_circularity(contour)

        if aspect_ratio > config.max_aspect_ratio:
            continue
        if circularity < config.min_circularity:
            continue

        moments = cv.moments(contour)
        if moments["m00"] == 0:
            continue

        cx = int(moments["m10"] / moments["m00"])
        cy = int(moments["m01"] / moments["m00"])

        (inner_x, inner_y), inner_radius = cv.minEnclosingCircle(contour)
        inner_circle = (int(inner_x), int(inner_y), max(2, int(inner_radius)))
        matched_outer = match_outer_wrap_to_inner((cx, cy), outer_candidates)

        detections.append(
            {
                "contour": contour,
                "bbox": (x, y, w, h),
                "centroid": (cx, cy),
                "inner_circle": inner_circle,
                "outer_match": matched_outer,
                "area": float(area),
                "circularity": float(circularity),
                "aspect_ratio": float(aspect_ratio),
            }
        )

    detections = sorted(detections, key=lambda item: item["centroid"][0])
    return detections, cleaned_mask
