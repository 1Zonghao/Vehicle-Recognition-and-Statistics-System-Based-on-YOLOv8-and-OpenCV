# Vehicle Recognition and Statistics System Based on YOLOv8 and OpenCV

基于 YOLOv8 与 OpenCV 的车辆识别与统计系统

**中文** | [English](README-EN.md)

## Overview

A hybrid vehicle detection and classification system that combines **YOLOv8 deep learning** for vehicle localization with **OpenCV image processing** for license plate color recognition and body color classification. Designed for the *Machine Vision and Digital Image Processing* course project.

## Features

- **Vehicle Detection** — YOLOv8n (nano) pre-trained model detects cars, buses, trucks, and motorcycles with confidence threshold ≥ 0.35
- **License Plate Color Recognition** — Edge-density + HSV color mask fusion identifies three Chinese plate types:
  - Blue plate → Fuel passenger car
  - Green plate → New energy vehicle
  - Yellow plate → Fuel truck
- **Body Color Classification** — HSV dominant-hue analysis classifies vehicles into 10 color categories
- **Collision-Free Labeling** — Overlapping-aware tag placement with semi-transparent rounded rectangles
- **Structured Report** — Side-by-side output with annotated image + academic three-line table

## Result

![Detection Result](result.png)

### Detection Summary

| ID | Plate | Vehicle Type | Body Color | Confidence |
|----|-------|-------------|------------|------------|
| #1 Car-B | Blue | Fuel Passenger Car | Gray | 91.8% |
| #2 Car-G | Green | New Energy Vehicle | Green | 89.8% |
| #3 Car-G | Green | New Energy Vehicle | Blue | 89.3% |
| #4 Car-G | Green | New Energy Vehicle | Cyan | 84.5% |
| #5 Car-B | Blue | Fuel Passenger Car | Blue | 80.1% |
| #6 Car-B | Blue | Fuel Passenger Car | Cyan | 76.3% |
| #7 Car-G | Green | New Energy Vehicle | Blue | 72.9% |
| #8 Car-G | Green | New Energy Vehicle | Green | 72.1% |
| #9 Car-? | None | Unrecognized | Gray | 71.4% |
| #10 Car-B | Blue | Fuel Passenger Car | Cyan | 69.1% |
| #11 Car-G | Green | New Energy Vehicle | Blue | 58.3% |
| #12 Car-Y | Yellow | Fuel Truck | Gray | 51.2% |

| Category | Count | Percentage |
|----------|-------|------------|
| Blue Plate (Fuel Passenger) | 4 | 33.3% |
| Green Plate (New Energy) | 6 | 50.0% |
| Yellow Plate (Fuel Truck) | 1 | 8.3% |
| Unrecognized | 1 | 8.3% |
| **Total** | **12** | **100%** |

## Pipeline

```
Input Image → YOLOv8 Vehicle Detection → Per-vehicle ROI Extraction
                           ↓
               ┌───────────┴───────────┐
               ↓                       ↓
        Body Color               License Plate
       Classification           Detection & Color
     (HSV Hue Analysis)     (Color Mask + Edge Density)
               └───────────┬───────────┘
                           ↓
                 Visualization & Report
              (PIL Chinese Rendering + Table)
```

### License Plate Detection

The system uses **edge-color fusion detection** with two stages:

1. **Primary**: Intersection of Canny edges (thresholds 80/200) and HSV color masks, followed by morphological dilation-erosion, contour extraction, and scoring by area × aspect ratio × edge density
2. **Fallback**: Pure color mask with stricter texture validation (grayscale std ≥ 15) to exclude uniform surfaces like window reflections

False-positive prevention includes saturation standard deviation check (≥ 8) on detected plate regions.

## Requirements

| Dependency | Version |
|-----------|---------|
| Python | ≥ 3.10 |
| PyTorch + CUDA | 2.5.1 |
| ultralytics | ≥ 8.0 |
| opencv-python | ≥ 4.8 |
| numpy | ≥ 1.24 |
| Pillow | ≥ 10.0 |

## Usage

### 1. Clone the repository

```bash
git clone https://github.com/1Zonghao/Vehicle-Recognition-and-Statistics-System-Based-on-YOLOv8-and-OpenCV.git
cd Vehicle-Recognition-and-Statistics-System-Based-on-YOLOv8-and-OpenCV
```

### 2. Install dependencies

```bash
pip install ultralytics opencv-python numpy pillow
```

### 3. Download YOLOv8 model

```bash
# Download yolov8n.pt from Ultralytics
# https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt
# Or let ultralytics auto-download it on first run
```

### 4. Prepare input image

Place your traffic scene image at `word/media/image1.png`, or modify `IMG_PATH` in `vehicle_detect.py`.

### 5. Run detection

```bash
python vehicle_detect.py
```

The output `result.png` contains the annotated image with the detection report table.

### 6. Font setup

The script uses SimHei (黑体) for Chinese text rendering. Update `FONT_PATH` in `vehicle_detect.py` to match your system:
- **Windows**: `C:/Windows/Fonts/simhei.ttf`
- **Linux**: `/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc`
- **macOS**: `/System/Library/Fonts/PingFang.ttc`

## File Structure

```
.
├── vehicle_detect.py     # Main detection and visualization script
├── export_docx.py        # Export results as formatted .docx report
├── result.png            # Output image with annotations and report table
├── report.md             # Full project report (Chinese)
├── debug_boxes.png       # YOLO detection box debugging
├── debug_canny_light.png # Canny edge detection output
├── debug_nonroad.png     # Non-road mask visualization
└── word/media/image1.png # Input traffic scene image (embedded in .docx)
```

## Methodology

| Component | Approach | Details |
|-----------|----------|---------|
| Vehicle Detection | YOLOv8n | COCO-pretrained, COCO classes 2/3/5/7 |
| Plate Localization | Edge + Color Fusion | Canny (80/200) ∩ HSV mask → morphological ops → contour analysis |
| Plate Classification | HSV Range Matching | Blue: H[100-130] S[80-255], Green: H[60-135] S[15-100], Yellow: H[16-36] S[80-255] |
| Body Color | HSV Mean Analysis | Achromatic (S<40): white/black/gray; Chromatic: 7 hue bins |
| Visualization | PIL ImageDraw | Semi-transparent overlays, collision-free labels, academic three-line table |

## References

1. G. Jocher, A. Chaurasia, J. Qiu. "Ultralytics YOLOv8", 2023. [GitHub](https://github.com/ultralytics/ultralytics)
2. G. Bradski. "The OpenCV Library", *Dr. Dobb's Journal of Software Tools*, 2000.
3. 中华人民共和国公安部. "GA 36—2018 中华人民共和国机动车号牌", 2018.
4. J. Redmon, A. Farhadi. "YOLOv3: An Incremental Improvement", *arXiv:1804.02767*, 2018.

## License

This project is for educational purposes as part of the *Machine Vision and Digital Image Processing* course.
