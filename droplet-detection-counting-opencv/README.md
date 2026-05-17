# Water Droplet Detection, Tracking and Gate-Based Counting using OpenCV

This project implements a classical computer vision pipeline for detecting, localising, tracking and counting water droplets in video frames. It was converted from the original coursework notebook into a cleaner GitHub-ready Python project structure.

The pipeline is designed for videos where droplets move through a visible channel. It detects reddish/brown inner droplets, estimates the surrounding outer droplet/wrap contour, tracks droplet centroids across frames, and counts droplets when they cross a configured virtual gate.

## Project Highlights

- Detects inner droplets using colour segmentation and morphology.
- Detects outer droplet/wrap boundaries using grayscale conversion, Gaussian blur, Otsu thresholding and contour extraction.
- Filters detections using area, circularity and aspect-ratio constraints.
- Tracks droplets using nearest-neighbour centroid matching.
- Counts droplets using a virtual counting line/gate.
- Saves an annotated output video, detection CSV, count-event CSV and reproducibility record.

## Technical Workflow

1. Load the input video.
2. Restrict processing to the droplet-channel region of interest.
3. Segment reddish/brown inner droplets using BGR channel relationships.
4. Clean the binary mask using morphological opening and closing.
5. Extract contours and filter invalid candidates.
6. Detect outer droplet/wrap contours using Otsu thresholding.
7. Match each inner droplet to the most relevant outer contour.
8. Track centroids across frames using nearest-neighbour matching.
9. Count droplets when tracked centroids cross the virtual gate.
10. Export annotated video and CSV results.

## Repository Structure

```text
droplet-detection-counting-opencv/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── notebooks/
│   └── Roco_Final_DropletDect.ipynb
├── src/
│   ├── main.py
│   └── droplet_detection/
│       ├── __init__.py
│       ├── config.py
│       ├── video_utils.py
│       ├── segmentation.py
│       ├── detection.py
│       ├── tracking.py
│       ├── visualization.py
│       └── pipeline.py
├── docs/
│   └── methodology.md
├── data/
│   └── .gitkeep
└── outputs/
    └── sample_frames/
```

## Setup

Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to Run

Place your input video inside the `data/` folder, for example:

```text
data/Video1 for Vision CW.mp4
```

Then run:

```bash
python src/main.py --video "data/Video1 for Vision CW.mp4" --output-dir outputs
```

For the original sample video, the default gate assumes droplets mainly move from right to left:

```bash
python src/main.py --video "data/Video1 for Vision CW.mp4" --count-direction right_to_left --count-line-x 790
```

## Outputs

The pipeline produces:

```text
outputs/annotated_droplet_output.mp4
outputs/detections.csv
outputs/count_events.csv
outputs/reproducibility_record.json
```

`detections.csv` contains frame-level droplet detections, centroid positions, bounding boxes, contour measurements and current count values.

`count_events.csv` contains only the events where a tracked droplet crosses the counting gate.

## Key Implementation Details

### Inner Droplet Detection

The inner droplet detector uses colour segmentation because the droplets appear darker/red-brown against a greenish background. The mask is cleaned using morphological opening and closing before contours are extracted.

### Outer Droplet/Wrap Detection

The outer boundary is detected separately using grayscale conversion, Gaussian blur, Otsu thresholding and morphological cleaning. This is stronger than simply drawing an enlarged circle around each droplet because it follows the image structure more closely.

### Tracking and Counting

The tracker links droplet centroids between frames using nearest-neighbour matching. A droplet is counted only when its centroid crosses the configured virtual counting line in the expected direction. This reduces duplicate counting compared with counting every detection independently.

## Current Limitations

- The default thresholds are tuned for the original coursework video.
- Different lighting or droplet colours may require threshold adjustment.
- Severe occlusion or merging droplets may still affect tracking accuracy.
- The method is classical computer vision, not a learned detector.

## Future Improvements

- Add command-line arguments for all ROI and threshold parameters.
- Add unit tests for contour filtering and crossing logic.
- Add sample annotated frames to the README.
- Add support for multiple videos and automatic threshold calibration.
- Compare the classical pipeline with a small learned object detector.

## Author

Agbenin Emmanuel
