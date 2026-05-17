"""End-to-end processing pipeline for droplet detection and counting."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import cv2 as cv
import pandas as pd

from .config import DropletConfig
from .detection import detect_droplets
from .tracking import CentroidTracker, crossed_counting_line
from .video_utils import inspect_video, open_video_or_raise
from .visualization import draw_detections


def process_video(
    video_path: str | Path,
    output_video_path: str | Path,
    output_csv_path: str | Path,
    config: DropletConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Process a full video and save annotated video plus detection/count CSV files."""
    config = config or DropletConfig()
    config.validate()

    video_path = Path(video_path)
    output_video_path = Path(output_video_path)
    output_csv_path = Path(output_csv_path)
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)

    cap = open_video_or_raise(video_path)
    fps = cap.get(cv.CAP_PROP_FPS)
    width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))

    writer = cv.VideoWriter(
        str(output_video_path),
        cv.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    tracker = CentroidTracker(
        max_distance=config.max_track_distance,
        max_missed=config.max_missed_frames,
    )

    frame_index = 0
    droplet_count = 0
    results: list[dict] = []
    count_events: list[dict] = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections, _ = detect_droplets(frame, config)
        tracks = tracker.update(detections)

        for track_id, track in tracks.items():
            prev_x, _ = track.previous_centroid
            curr_x, _ = track.centroid

            if not track.counted and track.age > 1 and crossed_counting_line(prev_x, curr_x, config):
                droplet_count += 1
                track.counted = True
                count_events.append(
                    {
                        "frame": frame_index,
                        "track_id": track_id,
                        "previous_x": prev_x,
                        "current_x": curr_x,
                        "count": droplet_count,
                    }
                )

        annotated = draw_detections(
            frame,
            detections,
            config,
            droplet_count=droplet_count,
            frame_index=frame_index,
            tracks=tracks,
        )
        writer.write(annotated)

        for det in detections:
            cx, cy = det["centroid"]
            ix, iy, ir = det["inner_circle"]
            x, y, w, h = det["bbox"]
            outer_match = det.get("outer_match")

            if outer_match is not None:
                ox, oy = outer_match["outer_centroid"]
                outer_area = outer_match["outer_area"]
                outer_circularity = outer_match["outer_circularity"]
                outer_aspect_ratio = outer_match["outer_aspect_ratio"]
            else:
                ox, oy = None, None
                outer_area = None
                outer_circularity = None
                outer_aspect_ratio = None

            results.append(
                {
                    "frame": frame_index,
                    "centroid_x": cx,
                    "centroid_y": cy,
                    "inner_x": ix,
                    "inner_y": iy,
                    "inner_radius": ir,
                    "outer_centroid_x": ox,
                    "outer_centroid_y": oy,
                    "outer_area": outer_area,
                    "outer_circularity": outer_circularity,
                    "outer_aspect_ratio": outer_aspect_ratio,
                    "bbox_x": x,
                    "bbox_y": y,
                    "bbox_w": w,
                    "bbox_h": h,
                    "area": det["area"],
                    "circularity": det["circularity"],
                    "aspect_ratio": det["aspect_ratio"],
                    "current_count": droplet_count,
                }
            )

        frame_index += 1

    cap.release()
    writer.release()

    results_df = pd.DataFrame(results)
    events_df = pd.DataFrame(count_events)

    results_df.to_csv(output_csv_path, index=False)
    events_csv_path = output_csv_path.with_name("count_events.csv")
    events_df.to_csv(events_csv_path, index=False)

    repro_path = output_csv_path.with_name("reproducibility_record.json")
    reproducibility_info = {
        **asdict(config),
        "video_info": inspect_video(video_path),
        "final_count": droplet_count,
        "total_detection_records": len(results_df),
        "frames_with_detections": int(results_df["frame"].nunique()) if not results_df.empty else 0,
    }
    reproducibility_info["output_dir"] = str(reproducibility_info["output_dir"])
    repro_path.write_text(json.dumps(reproducibility_info, indent=2), encoding="utf-8")

    return results_df, events_df, droplet_count
