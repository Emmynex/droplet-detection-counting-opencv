"""Centroid-based tracking and virtual gate counting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import DropletConfig


@dataclass
class Track:
    """State for a single tracked droplet."""

    track_id: int
    centroid: tuple[int, int]
    previous_centroid: tuple[int, int]
    missed_frames: int = 0
    counted: bool = False
    age: int = 0


class CentroidTracker:
    """Nearest-neighbour centroid tracker for droplets across video frames."""

    def __init__(self, max_distance: int, max_missed: int):
        self.max_distance = max_distance
        self.max_missed = max_missed
        self.tracks: dict[int, Track] = {}
        self.next_id = 1

    def update(self, detections: list[dict]) -> dict[int, Track]:
        """Update tracks using current-frame detections."""
        current_centroids = [det["centroid"] for det in detections]

        for track in self.tracks.values():
            track.missed_frames += 1
            track.age += 1

        assigned_tracks: set[int] = set()
        assigned_detections: set[int] = set()

        for det_idx, centroid in enumerate(current_centroids):
            best_track_id = None
            best_distance = float("inf")

            for track_id, track in self.tracks.items():
                if track_id in assigned_tracks:
                    continue
                distance = np.linalg.norm(np.array(centroid) - np.array(track.centroid))
                if distance < best_distance:
                    best_distance = distance
                    best_track_id = track_id

            if best_track_id is not None and best_distance <= self.max_distance:
                track = self.tracks[best_track_id]
                track.previous_centroid = track.centroid
                track.centroid = centroid
                track.missed_frames = 0
                assigned_tracks.add(best_track_id)
                assigned_detections.add(det_idx)

        for det_idx, centroid in enumerate(current_centroids):
            if det_idx not in assigned_detections:
                self.tracks[self.next_id] = Track(
                    track_id=self.next_id,
                    centroid=centroid,
                    previous_centroid=centroid,
                )
                self.next_id += 1

        old_track_ids = [
            track_id for track_id, track in self.tracks.items() if track.missed_frames > self.max_missed
        ]
        for track_id in old_track_ids:
            del self.tracks[track_id]

        return self.tracks


def crossed_counting_line(previous_x: int, current_x: int, config: DropletConfig) -> bool:
    """Return True when a droplet crosses the configured virtual counting gate."""
    if config.count_direction == "right_to_left":
        return previous_x > config.count_line_x >= current_x
    if config.count_direction == "left_to_right":
        return previous_x < config.count_line_x <= current_x
    return (previous_x > config.count_line_x >= current_x) or (
        previous_x < config.count_line_x <= current_x
    )
