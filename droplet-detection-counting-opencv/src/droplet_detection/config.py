"""Configuration for the water droplet detection and counting pipeline."""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class DropletConfig:
    """Tunable parameters for droplet detection, tracking and counting.

    The default values are tuned for `Video1 for Vision CW.mp4` from the original
    coursework notebook. For a different video, adjust the ROI, colour thresholds,
    counting line and contour filters.
    """

    # Region of interest containing the horizontal droplet channel.
    roi_x1: int = 280
    roi_x2: int = 1000
    roi_y1: int = 45
    roi_y2: int = 110

    # Counting line and droplet movement direction.
    count_line_x: int = 790
    count_direction: str = "right_to_left"  # right_to_left, left_to_right, any

    # Colour segmentation parameters for reddish/brown inner droplets.
    red_greater_than_green_margin: int = 8
    min_red_value: int = 35
    max_green_value: int = 145
    max_blue_value: int = 130

    # Inner droplet contour filtering.
    min_contour_area: int = 35
    max_contour_area: int = 1500
    min_circularity: float = 0.35
    max_aspect_ratio: float = 4.0

    # Outer droplet/wrap detection parameters.
    outer_min_contour_area: int = 80
    outer_max_contour_area: int = 6000
    outer_min_circularity: float = 0.20
    outer_max_aspect_ratio: float = 5.0
    outer_morph_kernel_size: int = 5
    outer_contour_thickness: int = 2

    # OpenCV BGR display colours.
    inner_colour: tuple[int, int, int] = (0, 255, 255)      # yellow
    outer_colour: tuple[int, int, int] = (255, 0, 0)        # blue
    centroid_colour: tuple[int, int, int] = (0, 0, 255)     # red
    count_line_colour: tuple[int, int, int] = (0, 0, 255)   # red
    roi_colour: tuple[int, int, int] = (255, 255, 0)        # cyan/yellow

    # Tracking parameters.
    max_track_distance: int = 35
    max_missed_frames: int = 15

    # Output defaults.
    output_dir: Path = Path("outputs")

    def validate(self) -> None:
        """Raise clear errors for invalid configuration values."""
        if self.roi_x1 >= self.roi_x2 or self.roi_y1 >= self.roi_y2:
            raise ValueError("Invalid ROI: expected x1 < x2 and y1 < y2.")
        if self.count_direction not in {"right_to_left", "left_to_right", "any"}:
            raise ValueError("count_direction must be 'right_to_left', 'left_to_right' or 'any'.")
        if self.outer_morph_kernel_size <= 0:
            raise ValueError("outer_morph_kernel_size must be positive.")
