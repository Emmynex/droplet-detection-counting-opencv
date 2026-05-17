"""Drawing utilities for detection and tracking outputs."""

from __future__ import annotations

import cv2 as cv
import numpy as np

from .config import DropletConfig


def draw_detections(
    frame: np.ndarray,
    detections: list[dict],
    config: DropletConfig,
    droplet_count: int | None = None,
    frame_index: int | None = None,
    tracks: dict | None = None,
) -> np.ndarray:
    """Draw ROI, counting gate, contours, centroids, track IDs and count."""
    annotated = frame.copy()

    cv.rectangle(
        annotated,
        (config.roi_x1, config.roi_y1),
        (config.roi_x2, config.roi_y2),
        config.roi_colour,
        1,
    )
    cv.line(
        annotated,
        (config.count_line_x, config.roi_y1),
        (config.count_line_x, config.roi_y2),
        config.count_line_colour,
        2,
    )

    for det in detections:
        contour = det["contour"]
        x, y, w, h = det["bbox"]
        cx, cy = det["centroid"]
        ix, iy, ir = det["inner_circle"]
        outer_match = det.get("outer_match")

        cv.drawContours(annotated, [contour], -1, config.inner_colour, 2)
        cv.circle(annotated, (ix, iy), ir, config.inner_colour, 1)

        if outer_match is not None:
            cv.drawContours(
                annotated,
                [outer_match["outer_contour"]],
                -1,
                config.outer_colour,
                config.outer_contour_thickness,
            )

        cv.rectangle(annotated, (x, y), (x + w, y + h), config.outer_colour, 1)
        cv.circle(annotated, (cx, cy), 4, config.centroid_colour, -1)

    if tracks:
        for track_id, track in tracks.items():
            tx, ty = track.centroid
            cv.putText(
                annotated,
                f"ID{track_id}",
                (tx + 5, ty + 15),
                cv.FONT_HERSHEY_SIMPLEX,
                0.35,
                (255, 255, 255),
                1,
            )

    if droplet_count is not None:
        cv.putText(
            annotated,
            f"Count: {droplet_count}",
            (20, 30),
            cv.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
        )

    if frame_index is not None:
        cv.putText(
            annotated,
            f"Frame: {frame_index}",
            (20, 58),
            cv.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )

    cv.putText(
        annotated,
        "Inner=yellow  Outer=blue  Centroid=red",
        (20, 145),
        cv.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
    )

    return annotated
