"""Video I/O helpers for droplet detection projects."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2 as cv


def inspect_video(video_path: str | Path) -> dict[str, Any]:
    """Return basic metadata for a video file."""
    video_path = Path(video_path)
    cap = cv.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv.CAP_PROP_FPS)
    width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps if fps > 0 else 0

    cap.release()

    return {
        "path": str(video_path),
        "fps": fps,
        "width": width,
        "height": height,
        "frame_count": frame_count,
        "duration_seconds": duration,
    }


def open_video_or_raise(video_path: str | Path) -> cv.VideoCapture:
    """Open a video and raise a readable error if it cannot be loaded."""
    video_path = Path(video_path)
    cap = cv.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    return cap
