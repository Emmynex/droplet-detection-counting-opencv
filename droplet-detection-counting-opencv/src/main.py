"""Command-line entry point for the droplet detection pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from droplet_detection import DropletConfig, process_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect, track and count water droplets in a video using OpenCV."
    )
    parser.add_argument("--video", required=True, help="Path to the input video file.")
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory where annotated video and CSV files will be saved.",
    )
    parser.add_argument(
        "--count-direction",
        default="right_to_left",
        choices=["right_to_left", "left_to_right", "any"],
        help="Direction used by the virtual counting gate.",
    )
    parser.add_argument(
        "--count-line-x",
        type=int,
        default=790,
        help="X-position of the vertical virtual counting line.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = DropletConfig(
        count_direction=args.count_direction,
        count_line_x=args.count_line_x,
        output_dir=output_dir,
    )

    output_video_path = output_dir / "annotated_droplet_output.mp4"
    output_csv_path = output_dir / "detections.csv"

    results_df, events_df, final_count = process_video(
        video_path=args.video,
        output_video_path=output_video_path,
        output_csv_path=output_csv_path,
        config=config,
    )

    print("Processing complete.")
    print(f"Annotated video: {output_video_path}")
    print(f"Detection CSV: {output_csv_path}")
    print(f"Count events: {output_csv_path.with_name('count_events.csv')}")
    print(f"Final droplet count: {final_count}")
    print(f"Total detection records: {len(results_df)}")
    print(f"Total count events: {len(events_df)}")


if __name__ == "__main__":
    main()
