# Methodology

## Problem

The aim of this project is to detect and count water droplets moving across a video frame. A simple frame-by-frame detection count is not sufficient because the same droplet may appear in many frames. The system therefore combines detection, tracking and gate-based counting.

## Detection Strategy

The method uses two complementary detection stages:

1. **Inner droplet segmentation** based on colour relationships in BGR space.
2. **Outer droplet/wrap detection** based on grayscale structure, Gaussian blur, Otsu thresholding and contour extraction.

## Preprocessing

The processing is restricted to a region of interest around the droplet channel. This reduces false detections from irrelevant background areas. Morphological opening removes small noise, while morphological closing smooths and reconnects fragmented droplet regions.

## Contour Filtering

Detected contours are filtered using:

- minimum and maximum area,
- circularity,
- aspect ratio,
- valid image moments.

This helps separate droplet-like objects from noise, elongated artefacts and unstable partial detections.

## Tracking

The tracker uses nearest-neighbour centroid matching. Each active droplet has a track ID, current centroid, previous centroid, age and missed-frame count. Tracks are removed after they disappear for too many frames.

## Gate-Based Counting

A virtual vertical counting line is defined at a fixed x-coordinate. A droplet is counted only when its tracked centroid crosses the line in the configured direction. For the original video, the direction is mainly right-to-left, so the counting condition is:

```text
previous_x > count_line_x >= current_x
```

This prevents the same droplet from being counted repeatedly across consecutive frames.

## Validation Outputs

The system saves:

- annotated output video,
- detection-level CSV records,
- count-event CSV records,
- reproducibility JSON file containing key parameter values.
