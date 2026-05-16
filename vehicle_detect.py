import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont

# ============================================================
# 1. 中文字体加载 (PIL)
# ============================================================
FONT_PATH = "C:/Windows/Fonts/simhei.ttf"
FONT_TAG = ImageFont.truetype(FONT_PATH, 13)
FONT_PANEL = ImageFont.truetype(FONT_PATH, 17)
FONT_PANEL_SM = ImageFont.truetype(FONT_PATH, 14)
FONT_MONO = ImageFont.truetype(FONT_PATH, 13)


def pil_to_cv2(pil_img):
    """PIL Image → OpenCV BGR array"""
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def cv2_to_pil(img_bgr):
    """OpenCV BGR array → PIL Image"""
    return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))


def draw_rounded_rect(draw, xy, radius, fill):
    """PIL 圆角矩形 (兼容旧版 PIL)"""
    x1, y1, x2, y2 = xy
    draw.rectangle([x1 + radius, y1, x2 - radius, y2], fill=fill)
    draw.rectangle([x1, y1 + radius, x2, y2 - radius], fill=fill)
    draw.pieslice([x1, y1, x1 + radius * 2, y1 + radius * 2], 180, 270, fill=fill)
    draw.pieslice([x2 - radius * 2, y1, x2, y1 + radius * 2], 270, 360, fill=fill)
    draw.pieslice([x1, y2 - radius * 2, x1 + radius * 2, y2], 90, 180, fill=fill)
    draw.pieslice([x2 - radius * 2, y2 - radius * 2, x2, y2], 0, 90, fill=fill)


# ============================================================
# 2. 加载图像与 YOLO 模型
# ============================================================
IMG_PATH = "word/media/image1.png"
img = cv2.imread(IMG_PATH)
if img is None:
    raise FileNotFoundError(f"无法读取图像: {IMG_PATH}")

h, w = img.shape[:2]
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
result = img.copy()

# 加载 YOLOv8 nano 预训练模型
model = YOLO("yolov8n.pt")

# COCO 车辆相关类别: car=2, motorcycle=3, bus=5, truck=7
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# ============================================================
# 3. YOLO 车辆检测
# ============================================================
detections = model(img, verbose=False)[0]
vehicle_boxes = []

for box in detections.boxes:
    cls_id = int(box.cls)
    if cls_id not in VEHICLE_CLASSES:
        continue
    conf = float(box.conf)
    if conf < 0.35:
        continue
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w, x2)
    y2 = min(h, y2)
    vehicle_boxes.append({
        "box": (x1, y1, x2, y2),
        "cls": VEHICLE_CLASSES[cls_id],
        "conf": conf,
    })

# ============================================================
# 4. 车身颜色识别
# ============================================================
def classify_vehicle_color(hsv_roi):
    mask = cv2.inRange(hsv_roi, np.array([0, 10, 20]), np.array([180, 255, 255]))
    pixels = hsv_roi[mask > 0]
    if len(pixels) < 50:
        return "未知"

    h_vals, s_vals, v_vals = pixels[:, 0], pixels[:, 1], pixels[:, 2]
    mean_s, mean_v = np.mean(s_vals), np.mean(v_vals)

    if mean_s < 40:
        if mean_v > 200:
            return "白色"
        elif mean_v < 70:
            return "黑色"
        else:
            return "灰色"

    mean_h = np.mean(h_vals)
    if mean_h < 10 or mean_h > 170:
        return "红色"
    elif 10 <= mean_h < 25:
        return "橙色"
    elif 25 <= mean_h < 40:
        return "黄色"
    elif 40 <= mean_h < 80:
        return "绿色"
    elif 80 <= mean_h < 100:
        return "青色"
    elif 100 <= mean_h < 130:
        return "蓝色"
    else:
        return "紫色"


# ============================================================
# 5. 车牌检测 (边缘密度 + 颜色验证 + 宽高比)
# ============================================================
PLATE_COLORS = {
    "blue":  {"lower": np.array([100, 80, 70]),  "upper": np.array([130, 255, 255]),
              "label": "燃油小客车", "type_cn": "蓝牌"},
    "gray":  {"lower": np.array([60, 15, 45]),   "upper": np.array([135, 100, 240]),
              "label": "新能源车辆", "type_cn": "绿牌"},
    "yellow":{"lower": np.array([16, 80, 70]),    "upper": np.array([36, 255, 255]),
              "label": "燃油货车",   "type_cn": "黄牌"},
}

PLATE_BOX_COLORS = {
    "blue":  (255, 0, 0),
    "gray":  (100, 180, 100),
    "yellow":(0, 220, 255),
}


def detect_license_plate(roi_bgr, roi_hsv):
    """在车辆 ROI 中检测车牌位置与颜色"""
    rh, rw = roi_hsv.shape[:2]
    roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    candidates = []

    for color_name, cfg in PLATE_COLORS.items():
        # 颜色掩码
        color_mask = cv2.inRange(roi_hsv, cfg["lower"], cfg["upper"])
        # 边缘检测
        edges = cv2.Canny(roi_gray, 80, 200)
        # 融合颜色和边缘
        combined = cv2.bitwise_and(color_mask, edges)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3))
        combined = cv2.dilate(combined, kernel, iterations=2)
        combined = cv2.erode(combined, kernel, iterations=1)

        cnts, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            area = cv2.contourArea(c)
            if area < 20:
                continue
            px, py, pw, ph = cv2.boundingRect(c)
            pasp = pw / ph if ph > 0 else 0
            if not (2.0 < pasp < 6.5):
                continue
            # 绝对尺寸约束，替代相对约束以支持小 ROI
            if pw < 15 or ph < 5:
                continue
            if pw > 200 or ph > 80:
                continue

            roi_edge_patch = edges[py:py+ph, px:px+pw]
            edge_density = cv2.countNonZero(roi_edge_patch) / max(pw * ph, 1)
            # 边缘密度过低则跳过
            if edge_density < 0.06:
                continue

            score = area * (1 + pasp / 10) * (1 + edge_density * 50)
            candidates.append((score, color_name, (px, py, pw, ph)))

    if not candidates:
        for color_name, cfg in PLATE_COLORS.items():
            color_mask = cv2.inRange(roi_hsv, cfg["lower"], cfg["upper"])
            kernel = np.ones((3, 3), np.uint8)
            color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            cnts, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                area = cv2.contourArea(c)
                if area < 25:
                    continue
                px, py, pw, ph = cv2.boundingRect(c)
                pasp = pw / ph if ph > 0 else 0
                if not (2.2 < pasp < 6.0):
                    continue
                if pw < 15 or ph < 5:
                    continue
                if pw > 200 or ph > 80:
                    continue
                # 回退方法需要更高的形态学验证
                roi_fb = roi_gray[py:py+ph, px:px+pw]
                if roi_fb.size > 0 and np.std(roi_fb) < 15:
                    continue
                candidates.append((area, color_name, (px, py, pw, ph)))

    if not candidates:
        return None, None

    candidates.sort(key=lambda x: -x[0])
    best_score, best_color, best_bbox = candidates[0]

    # 排除均匀色块（后窗反光等）
    px, py, pw, ph = best_bbox
    plate_region = roi_hsv[py:py+ph, px:px+pw]
    if plate_region.size > 0:
        plate_std = np.std(plate_region[:, :, 1])
        if plate_std < 8:
            return None, None

    return best_color, best_bbox


# ============================================================
# 6. 逐车分析
# ============================================================
vehicle_info = []

for v in vehicle_boxes:
    x1, y1, x2, y2 = v["box"]
    roi_bgr = img[y1:y2, x1:x2]
    roi_hsv = hsv[y1:y2, x1:x2]

    body_color = classify_vehicle_color(roi_hsv)
    plate_color, plate_bbox = detect_license_plate(roi_bgr, roi_hsv)

    vehicle_info.append({
        "box": (x1, y1, x2, y2),
        "body_color": body_color,
        "plate_color": plate_color,
        "plate_bbox": plate_bbox,
        "yolo_cls": v["cls"],
        "conf": v["conf"],
    })

# ============================================================
# 7. 可视化 —— 左图右表双栏布局 (1326×518)
# ============================================================

vehicle_count = len(vehicle_info)

# 颜色定义 (BGR)
PLATE_TAG_COLORS = {
    "blue":  (255, 140, 40),
    "gray":  (100, 200, 100),
    "yellow": (40, 210, 240),
}
TAG_BG = (45, 45, 50)
PANEL_BG = (30, 30, 35)
TEXT_WHITE = (235, 235, 240)
TEXT_SUB = (170, 170, 175)
TEXT_DIM = (120, 120, 125)
HEADER_BG = (38, 38, 44)
ROW_EVEN = (42, 42, 48)
TITLE_COLOR = (100, 220, 100)

tag_map = {"blue": "B", "gray": "G", "yellow": "Y"}
vehicle_tags = []
for i, vi in enumerate(vehicle_info):
    pc = vi["plate_color"]
    short = tag_map.get(pc, "?") if pc else "?"
    vehicle_tags.append(f"#{i+1} Car-{short}")

# ---- 左图：标注车辆框 + 标签 ----
pil_left = cv2_to_pil(result)
draw_left = ImageDraw.Draw(pil_left)
used_tag_rects = []


def tag_collides(new_rect):
    nx1, ny1, nx2, ny2 = new_rect
    for rx1, ry1, rx2, ry2 in used_tag_rects:
        if nx1 < rx2 and nx2 > rx1 and ny1 < ry2 and ny2 > ry1:
            return True
    return False


for vi in vehicle_info:
    x1, y1, x2, y2 = vi["box"]
    # 半透明绿色填充 + 1px 边界
    fill_mask = Image.new("RGBA", (x2 - x1, y2 - y1), (60, 180, 60, 35))
    pil_left.paste(fill_mask, (x1, y1), fill_mask)
    draw_left.rectangle([x1, y1, x2 - 1, y2 - 1], outline=(0, 220, 0), width=1)

# 标签
for idx, vi in enumerate(vehicle_info):
    x1, y1, x2, y2 = vi["box"]
    tag_text = vehicle_tags[idx]
    pc = vi["plate_color"]
    tag_color = PLATE_TAG_COLORS.get(pc, (160, 160, 160))

    bbox = draw_left.textbbox((0, 0), tag_text, font=FONT_TAG)
    tw, th = bbox[2] - bbox[0] + 14, bbox[3] - bbox[1] + 8

    tx = x1
    ty = y1 - th - 2
    if ty < 0:
        ty = y1 + 2

    trial_rect = (tx, ty, tx + tw, ty + th)
    offset_y = 0
    while tag_collides(trial_rect) and offset_y < 80:
        offset_y += th + 2
        ty = y1 - th - 2 - offset_y
        if ty < 0:
            ty = y1 + 2 + offset_y
        trial_rect = (tx, ty, tx + tw, ty + th)
    used_tag_rects.append(trial_rect)

    tag_overlay = Image.new("RGBA", pil_left.size, (0, 0, 0, 0))
    tag_draw = ImageDraw.Draw(tag_overlay)
    tag_draw.rectangle([tx, ty, tx + tw, ty + th], fill=(*TAG_BG, 190))
    tag_draw.rectangle([tx, ty, tx + 4, ty + th], fill=(*tag_color, 255))
    pil_left = Image.alpha_composite(pil_left.convert("RGBA"), tag_overlay)
    draw_left = ImageDraw.Draw(pil_left)
    draw_left.text((tx + 10, ty + 3), tag_text, font=FONT_TAG, fill=TEXT_WHITE)

left_img = pil_to_cv2(pil_left.convert("RGB"))

# ---- 右表：白底三线表 (663×518) ----
panel_w, panel_h = w, h
WHITE = (255, 255, 255)
BLACK = (25, 25, 30)
GRAY_TEXT = (100, 100, 108)
GRAY_LIGHT = (210, 210, 215)
ACCENT_BLUE = (45, 90, 170)

right_panel = np.full((panel_h, panel_w, 3), WHITE[::-1], dtype=np.uint8)
pil_right = cv2_to_pil(right_panel)
draw_right = ImageDraw.Draw(pil_right)

# ---- 标题区 ----
title = "Vehicle Detection Report"
title_bbox = draw_right.textbbox((0, 0), title, font=FONT_PANEL)
tw_title = title_bbox[2] - title_bbox[0]
draw_right.text(((panel_w - tw_title) // 2, 28), title, font=FONT_PANEL, fill=BLACK)

subtitle = f"Total: {vehicle_count} vehicles detected  |  Method: YOLOv8n + OpenCV  |  Image: {w}×{h}"
sub_bbox = draw_right.textbbox((0, 0), subtitle, font=FONT_PANEL_SM)
tw_sub = sub_bbox[2] - sub_bbox[0]
draw_right.text(((panel_w - tw_sub) // 2, 60), subtitle, font=FONT_PANEL_SM, fill=GRAY_TEXT)

# ---- 三线表 ----
table_left = 36
table_right = panel_w - 36
table_top = 96
col_x = [table_left, 150, 240, 380, 510]
headers = ["ID", "Plate", "Vehicle Type", "Body Color", "Conf."]
row_h = 30
max_rows = 12

plate_color_map = {"blue": "蓝牌 Blue", "gray": "绿牌 Green", "yellow": "黄牌 Yellow"}
DOT_COLORS = {
    "blue":  (45, 90, 170),
    "gray":  (40, 160, 80),
    "yellow": (220, 160, 30),
}

# 顶线 (粗)
draw_right.line([table_left, table_top, table_right, table_top], fill=BLACK, width=3)
header_y = table_top + 10

# 表头文字
for j, (hdr, cx) in enumerate(zip(headers, col_x)):
    draw_right.text((cx, header_y), hdr, font=FONT_PANEL_SM, fill=BLACK)

# 表头下线 (细)
hline2_y = header_y + 26
draw_right.line([table_left, hline2_y, table_right, hline2_y], fill=BLACK, width=1)

# 数据行
n_rows = min(vehicle_count, max_rows)
data_start_y = hline2_y + 8

for i in range(n_rows):
    vi = vehicle_info[i]
    row_y = data_start_y + i * row_h
    pc = vi["plate_color"]

    # 色点
    dot_c = DOT_COLORS.get(pc, (120, 120, 120)) if pc else (120, 120, 120)
    draw_right.ellipse([col_x[0] + 2, row_y + 7, col_x[0] + 14, row_y + 19], fill=(*dot_c, 255))

    # 数据列
    vals = [
        vehicle_tags[i],
        plate_color_map.get(pc, "-") if pc else "-",
        PLATE_COLORS[pc]["label"] if pc else "Unrecognized",
        vi["body_color"],
        f"{vi['conf']:.0%}",
    ]
    for j, (val, cx) in enumerate(zip(vals, col_x)):
        if j == 0:
            cx += 22
        clr = BLACK
        draw_right.text((cx, row_y + 5), val, font=FONT_PANEL_SM, fill=clr)

# 底线 (粗)
bottom_y = data_start_y + n_rows * row_h + 4
draw_right.line([table_left, bottom_y, table_right, bottom_y], fill=BLACK, width=3)

# ---- 底部说明 ----
note_y = bottom_y + 20
note_items = [
    ("Blue plate", DOT_COLORS["blue"], "Fuel passenger car"),
    ("Green plate", DOT_COLORS["gray"], "New energy vehicle"),
    ("Yellow plate", DOT_COLORS["yellow"], "Fuel truck"),
]
nx = table_left
for label, clr, desc in note_items:
    draw_right.ellipse([nx, note_y + 3, nx + 9, note_y + 12], fill=(*clr, 255))
    draw_right.text((nx + 14, note_y - 1), f"{label}  {desc}", font=FONT_MONO, fill=GRAY_TEXT)
    nx += 210

right_img = pil_to_cv2(pil_right.convert("RGB"))

# ---- 拼接 ----
output = np.hstack([left_img, right_img])

OUT_PATH = "result.png"
cv2.imwrite(OUT_PATH, output)
print(f"识别完成！共检测到 {vehicle_count} 辆车")
print(f"结果已保存至: {OUT_PATH}")
for i, vi in enumerate(vehicle_info, 1):
    pc = vi["plate_color"]
    print(f"  {vehicle_tags[i-1]}: 车身={vi['body_color']}, "
          f"车牌={PLATE_COLORS[pc]['type_cn'] if pc else '无牌'}, "
          f"conf={vi['conf']:.2f}")
