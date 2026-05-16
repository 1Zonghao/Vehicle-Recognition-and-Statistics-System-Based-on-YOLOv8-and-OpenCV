# Vehicle Recognition and Statistics System Based on YOLOv8 and OpenCV

[中文](README.md) | **English**

## Overview

A hybrid vehicle detection and classification system that combines **YOLOv8 deep learning** for vehicle localization with **OpenCV image processing** for license plate color recognition and body color classification. Designed for the *Machine Vision and Digital Image Processing* course project.

Given a traffic scene image (663×518), the system detected **12 vehicles** with a license plate recognition rate of **91.7%** (11/12), classifying them into fuel passenger cars, new energy vehicles, and fuel trucks.

## Features

- **Vehicle Detection** — YOLOv8n (nano) pre-trained model detects cars, buses, trucks, and motorcycles with confidence threshold ≥ 0.35
- **License Plate Color Recognition** — Edge-density + HSV color mask fusion identifies three Chinese plate types:
  - Blue plate → Fuel passenger car
  - Green plate → New energy vehicle
  - Yellow plate → Fuel truck
- **Body Color Classification** — HSV dominant-hue analysis classifies vehicles into 10 color categories (white, black, gray, red, orange, yellow, green, cyan, blue, purple)
- **Collision-Free Labeling** — Overlapping-aware tag placement with semi-transparent rounded rectangles and color-coded left accent bars
- **Structured Report** — Side-by-side layout: annotated image on the left, academic-style three-line table on the right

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
| Blue Plate · Fuel Passenger Car | 4 | 33.3% |
| Green Plate · New Energy Vehicle | 6 | 50.0% |
| Yellow Plate · Fuel Truck | 1 | 8.3% |
| Unrecognized | 1 | 8.3% |
| **Total** | **12** | **100%** |

**Average confidence: 74.5%** (9 out of 12 above 70%)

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

## How It Works

### 1. Vehicle Detection (YOLOv8n)

Traditional CV approaches (Canny + morphological closing + contour search) perform poorly on real traffic scenes — road markings, crosswalks, and shadows generate excessive false positives. Instead, this system uses **YOLOv8n**, a lightweight one-stage deep detector pre-trained on COCO, filtering for vehicle classes only:

- `car` (class 2), `motorcycle` (class 3), `bus` (class 5), `truck` (class 7)
- Confidence threshold: ≥ 0.35

### 2. License Plate Detection & Color Recognition

A two-stage **edge-color fusion** method operates within each vehicle ROI:

**Primary stage** — Intersection of Canny edges (80/200) and HSV color masks:
1. Generate per-color binary masks via `cv2.inRange` in HSV space
2. Detect edges via Canny
3. Compute `combined = color_mask AND edges` (pixel-wise)
4. Apply morphological dilation → erosion to connect nearby regions
5. Extract contours and filter by: area ≥ 20 px², aspect ratio 2.0–6.5, absolute size 15–200 × 5–80 px, edge density ≥ 0.06
6. Score candidates: `score = area × (1 + aspect/10) × (1 + edge_density × 50)`

**Fallback stage** — If no candidate found, degrade to pure color masking with stricter texture validation (grayscale std ≥ 15).

**False-positive prevention**: saturation standard deviation check (≥ 8) on detected plate regions to exclude uniform surfaces like window reflections.

#### HSV Color Ranges (per China GA 36-2018 standard)

| Plate Type | H Range | S Range | V Range | Vehicle Type |
|-----------|---------|---------|---------|-------------|
| Blue | 100–130 | 80–255 | 70–255 | Fuel Passenger Car |
| Green | 60–135 | 15–100 | 45–240 | New Energy Vehicle |
| Yellow | 16–36 | 80–255 | 70–255 | Fuel Truck |

Blue and green plates overlap in H (100–130); differentiation relies on saturation — blue plates have high saturation (>80), green plates have lower saturation (15–100).

### 3. Body Color Classification

Based on HSV dominant-hue analysis within each vehicle ROI:

- Pixels with S ≥ 10 and V ≥ 20 are analyzed
- **Achromatic** (mean S < 40): V > 200 → White, V < 70 → Black, otherwise → Gray
- **Chromatic** (mean S ≥ 40): classified by mean hue into 7 bins — Red, Orange, Yellow, Green, Cyan, Blue, Purple

### 4. Visualization

Uses **Pillow (PIL)** for rendering (OpenCV's `putText` cannot handle Chinese characters):

- Semi-transparent green fill (15% opacity) with 1 px border on each vehicle
- Short labels (e.g., `#1 Car-B`) on dark rounded-rectangle tags with left color accent
- **Collision detection**: tags automatically offset vertically if they overlap existing labels
- Right panel: white-background academic three-line table with ID, plate type, vehicle type, body color, confidence, and color legend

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
# The model file is not included in the repository due to size.
# Download yolov8n.pt from Ultralytics:
# https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt
# Or run the script once — ultralytics will auto-download it.
```

### 4. Prepare input image

Place your traffic scene image at `word/media/image1.png`, or modify `IMG_PATH` in `vehicle_detect.py`.

### 5. Run detection

```bash
python vehicle_detect.py
```

Output: `result.png` — a 1326×518 image with annotated vehicles (left) and a structured detection report table (right).

### 6. Export to DOCX (optional)

```bash
python export_docx.py
```

Generates `report.docx` — a formatted academic report with tables.

### 7. Font configuration

The script uses SimHei for Chinese text rendering. Update `FONT_PATH` in `vehicle_detect.py` for your OS:

| OS | Font Path |
|----|-----------|
| Windows | `C:/Windows/Fonts/simhei.ttf` |
| Linux | `/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc` |
| macOS | `/System/Library/Fonts/PingFang.ttc` |

## File Structure

```
.
├── vehicle_detect.py       # Main detection & visualization script (430 lines)
├── export_docx.py          # DOCX report exporter
├── result.png              # Output: annotated image + report table (1326×518)
├── report.md               # Full project report (Chinese)
├── README.md               # Project README (Chinese)
├── README-EN.md            # Project README (English)
├── debug_boxes.png         # YOLO detection box debugging
├── debug_canny_light.png   # Canny edge detection debugging
├── debug_nonroad.png       # Non-road region mask debugging
└── word/media/image1.png   # Input: traffic scene image
```

## Methodology Summary

| Component | Approach | Key Details |
|-----------|----------|-------------|
| Vehicle Detection | YOLOv8n | COCO pre-trained, classes 2/3/5/7, confidence ≥ 0.35 |
| Plate Localization | Edge + Color Fusion | Canny(80,200) ∩ HSV mask → morphology → contour scoring |
| Plate Classification | HSV Range Matching | Blue H[100-130] S[80-255], Green H[60-135] S[15-100], Yellow H[16-36] S[80-255] |
| Body Color | HSV Mean Analysis | Achromatic (S<40): 3 bins; Chromatic: 7 hue bins |
| Anti-aliasing & Labeling | PIL ImageDraw | Collision-free tag placement, rounded rects, color accents |
| Report Format | Three-line Table | Academic publication standard with color legend |

## References

1. G. Jocher, A. Chaurasia, J. Qiu. "Ultralytics YOLOv8", 2023. [GitHub](https://github.com/ultralytics/ultralytics)
2. G. Bradski. "The OpenCV Library", *Dr. Dobb's Journal of Software Tools*, 2000.
3. Ministry of Public Security, P.R.C. "GA 36—2018 License Plates of Motor Vehicles of the People's Republic of China", 2018.
4. J. Redmon, A. Farhadi. "YOLOv3: An Incremental Improvement", *arXiv:1804.02767*, 2018.

## License

This project is for educational purposes as part of the *Machine Vision and Digital Image Processing* course.
