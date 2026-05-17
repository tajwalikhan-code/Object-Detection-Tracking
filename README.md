# Object Detection & Tracking System

A real-time Object Detection & Tracking project built using YOLOv8, ByteTrack, OpenCV, and Gradio.

## Features
- Real-time object detection using YOLOv8
- Multi-object tracking with ByteTrack
- Unique tracking IDs for detected objects
- Image and video processing support
- Confidence threshold adjustment
- Class filtering option
- Live statistics overlay
- Interactive Gradio web interface

## Tech Stack
- Python
- YOLOv8 (Ultralytics)
- ByteTrack
- OpenCV
- Gradio
- NumPy

## How It Works
1. YOLOv8 detects objects in each frame
2. ByteTrack tracks object movement across frames
3. OpenCV draws bounding boxes and tracking IDs
4. Gradio provides an interactive user interface

## Installation
```bash
pip install ultralytics opencv-python gradio supervision numpy
