"""Preprocessing and colour segmentation for inner droplet detection."""

from __future__ import annotations

import cv2 as cv
import numpy as np

from .config import DropletConfig


def preprocess_and_segment(frame: np.ndarray, config: DropletConfig) -> tuple[np.ndarray, np.ndarray]:
    """Create raw and cleaned binary masks for reddish/brown inner droplets.

    The source video has a greenish background/fluid and darker red-brown droplets.
    Segmentation therefore uses BGR channel relationships and then restricts the
    result to the configured droplet-channel region of interest.
    """
    b, g, r = cv.split(frame)

    red_condition = r.astype(np.int16) > (g.astype(np.int16) + config.red_greater_than_green_margin)
    intensity_condition = (
        (r > config.min_red_value)
        & (g < config.max_green_value)
        & (b < config.max_blue_value)
    )

    raw_mask = (red_condition & intensity_condition).astype(np.uint8) * 255

    roi_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    roi_mask[config.roi_y1:config.roi_y2, config.roi_x1:config.roi_x2] = 255
    raw_mask = cv.bitwise_and(raw_mask, roi_mask)

    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    opened = cv.morphologyEx(raw_mask, cv.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv.morphologyEx(opened, cv.MORPH_CLOSE, kernel, iterations=2)

    return raw_mask, cleaned
