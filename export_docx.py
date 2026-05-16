import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

doc = Document()

# Page setup
for section in doc.sections:
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)

style = doc.styles['Normal']
font = style.font
font.name = '宋体'
font.size = Pt(12)
style.element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')


def add_heading_styled(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.name = '黑体'
        run._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')
    return h


def add_para(doc, text, bold=False, size=12, indent=True):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0.74) if indent else Cm(0)
    p.paragraph_format.line_spacing = 1.5
    run = p.add_run(text)
    run.font.size = Pt(size)
    run.font.name = '宋体'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    run.font.bold = bold
    return p


def make_table(doc, headers, data, font_size=10):
    """Create a formatted table"""
    table = doc.add_table(rows=len(data)+1, cols=len(headers))
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = h
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.font.bold = True
                r.font.size = Pt(font_size)
    for i, row_data in enumerate(data):
        for j, val in enumerate(row_data):
            cell = table.rows[i+1].cells[j]
            cell.text = str(val)
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for r in p.runs:
                    r.font.size = Pt(font_size)
    return table


def add_table_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(12)
    run = p.add_run(text)
    run.font.size = Pt(10)
    run.font.bold = True


# ==================== TITLE ====================
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = title.add_run('基于 YOLOv8 与 OpenCV 的车辆识别与统计系统')
run.font.size = Pt(18)
run.font.bold = True
run.font.name = '黑体'
run._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')

sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = sub.add_run('《机器视觉与数字图像处理》课程大作业报告')
run.font.size = Pt(14)
run.font.name = '黑体'
run._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')

doc.add_paragraph()

# ==================== ABSTRACT ====================
add_heading_styled(doc, '摘要', 1)
add_para(doc, '本文针对《机器视觉与数字图像处理》课程大作业要求，设计并实现了一套车辆识别与统计系统。'
         '系统采用 YOLOv8n 深度学习模型进行车辆目标检测，结合 OpenCV HSV 颜色空间分割与边缘密度分析'
         '实现车牌定位与颜色识别，通过 PIL 库完成中文标注渲染。在给定交通场景图像（663×518）中，'
         '系统共检测出 12 辆车辆，其中蓝牌燃油小客车 4 辆、绿牌新能源车辆 6 辆、黄牌燃油货车 1 辆、'
         '未识别车牌 1 辆。实验结果表明，深度学习与传统图像处理的混合方案在车辆检测精度与车牌识别'
         '鲁棒性方面均达到了课程要求。')
add_para(doc, '关键词：车辆检测；YOLOv8；OpenCV；车牌颜色识别；HSV 颜色空间', bold=True)

# ==================== 1. INTRODUCTION ====================
add_heading_styled(doc, '1  引言', 1)
add_para(doc, '车辆识别与统计是智能交通系统（ITS）中的核心任务之一，广泛应用于交通流量监控、停车场管理、'
         '自动驾驶等领域。本课程大作业要求对一幅交通场景图像中的所有车辆进行检测、分类与统计，'
         '具体要求包括：')
add_para(doc, '（1）车辆检测：定位图像中所有的车辆区域；')
add_para(doc, '（2）车牌颜色识别：识别每辆车的车牌底色——蓝色表示燃油小客车、灰色（绿色）表示新能源车辆、'
         '黄色表示燃油货车；')
add_para(doc, '（3）车身颜色识别：判断每辆车的主体颜色；')
add_para(doc, '（4）结果标注：在图像上绘制检测框并标注识别信息，统计车辆总数。')
add_para(doc, '针对上述要求，本文设计了一种深度学习与传统图像处理相结合的技术方案：利用 YOLOv8 预训练模型'
         '实现高精度的车辆定位，在此基础之上对每辆车的 ROI 区域施加 HSV 颜色空间掩码与边缘密度分析，'
         '定位车牌并判定其颜色类别。可视化部分使用 PIL 库渲染中文字符，以白底三线表形式呈现结构化检测报告。')

# ==================== 2. SOLUTION ====================
add_heading_styled(doc, '2  解决方案', 1)

add_heading_styled(doc, '2.1  整体流程', 2)
add_para(doc, '系统的处理流水线为：输入图像 → YOLOv8 车辆检测 → 逐车 ROI 提取 → '
         '车身颜色分类 + 车牌检测与颜色识别 → 结果可视化与统计。')

add_heading_styled(doc, '2.2  车辆检测——YOLOv8', 2)
add_para(doc, '传统图像处理方法（Canny 边缘检测 + 形态学闭运算 + 轮廓查找）在实际道路场景中表现不稳定：'
         '地面文字（如"公交"）、斑马线、树木阴影等均会产生强烈边缘，导致大量误检。尤其当场景光照复杂、'
         '车辆尺度和姿态差异大时，基于轮廓的检测方法难以通过简单的面积和宽高比过滤甄别真伪目标。')
add_para(doc, '因此，本系统采用 YOLOv8n（Ultralytics 提供的预训练纳米模型）作为车辆检测器。YOLOv8 是'
         '基于深度卷积神经网络的一阶段目标检测模型，在 COCO 数据集上预训练，具备对 car、bus、truck '
         '等车辆类别的高精度检测能力。检测时仅保留置信度 ≥ 0.35 的车辆类预测框，有效排除了非车辆目标的干扰。')

add_heading_styled(doc, '2.3  车牌检测与颜色识别', 2)
add_para(doc, '在 YOLOv8 定位的每辆车 ROI 内，本系统采用边缘-颜色融合检测法定位车牌区域。该方法综合利用了'
         '车牌的两个关键特征：高边缘密度（字符与边框产生）和特定颜色分布（蓝/绿/黄底色）。')

add_heading_styled(doc, '2.3.1  HSV 颜色范围定义', 3)
add_para(doc, '根据中国机动车号牌标准（GA 36—2018），三类车牌的 HSV 颜色范围定义如表 1 所示。')

make_table(doc,
           ['车牌类型', 'H 范围', 'S 范围', 'V 范围', '对应车辆类型'],
           [['蓝色车牌', '100–130', '80–255', '70–255', '燃油小客车'],
            ['绿色车牌', '60–135', '15–100', '45–240', '新能源车辆'],
            ['黄色车牌', '16–36', '80–255', '70–255', '燃油货车']])
add_table_caption(doc, '表 1  车牌 HSV 颜色范围定义')

add_para(doc, '蓝色与绿色车牌在色调 H 上存在部分重叠（100–130），区分的关键在于饱和度 S：'
         '蓝色车牌饱和度较高（>80），而绿色车牌在不同光照下呈现较低的饱和度（15–100）。')

add_heading_styled(doc, '2.3.2  边缘-颜色融合检测', 3)
add_para(doc, '车牌检测分为主检测和回退检测两个阶段。')
add_para(doc, '主检测阶段：对每个颜色类别，分别生成颜色掩码（cv2.inRange）和 Canny 边缘图'
         '（低阈值 80、高阈值 200），取两者的逐像素交集（AND）。对融合结果施加形态学膨胀-腐蚀操作'
         '以连接相邻区域，随后查找轮廓。每个候选轮廓需满足以下条件：最小面积 ≥ 20 px²；宽高比在 '
         '2.0–6.5 之间（符合车牌扁平特征）；绝对宽度 15–200 px，高度 5–80 px；边缘密度 ≥ 0.06。'
         '候选评分综合考虑面积、宽高比和边缘密度，得分最高者即为检测到的车牌位置，其颜色类别即为车牌类型。')
add_para(doc, '回退检测阶段：若主检测未找到候选（颜色与边缘无交集），则降级为纯颜色掩码方法，放宽边缘约束，'
         '但提高灰度标准差门槛以排除均匀色块（如后窗贴膜反光）。')
add_para(doc, '为避免将车窗反光、车身饰条等误判为车牌，系统附加以下验证：（1）饱和度标准差检查——'
         '车牌区域 HSV 饱和度标准差需 ≥ 8，排除纯色均匀表面；（2）灰度标准差检查（回退阶段）——'
         '车牌区域灰度标准差需 ≥ 15，进一步确认纹理存在。')

add_heading_styled(doc, '2.4  车身颜色识别', 2)
add_para(doc, '车身颜色识别基于车辆 ROI 的 HSV 主导色调分析。对 ROI 内所有非极暗像素（S ≥ 10, V ≥ 20），'
         '计算平均饱和度和平均亮度：若饱和度低于 40，则为消色系（V > 200 判为白色，V < 70 判为黑色，'
         '否则判为灰色）；若饱和度 ≥ 40，则按平均色调映射至红、橙、黄、绿、青、蓝、紫七类。')

add_heading_styled(doc, '2.5  可视化与报告生成', 2)
add_para(doc, '可视化部分使用 Pillow (PIL) 库进行绘制，解决了 OpenCV putText 不支持中文字符的问题。'
         '车辆标注采用 1 px 细线边框配合 15% 不透明度半透明绿色填充；标签使用短格式（如 #1 Car-B），'
         '半透明深灰圆角底板配合左侧色带指示车牌类型；标签间采用碰撞检测与自动偏移算法避免重叠。'
         '右侧伴随输出白底三线表，包含 ID、车牌颜色、车辆类型、车身颜色、置信度及颜色图例，'
         '符合学术出版物排版标准。')

# ==================== 3. RESULTS ====================
add_heading_styled(doc, '3  实验结果与分析', 1)

add_heading_styled(doc, '3.1  实验环境', 2)
make_table(doc,
           ['项目', '配置'],
           [['操作系统', 'Windows 11 Pro'],
            ['Python 版本', '3.12.10'],
            ['深度学习框架', 'PyTorch 2.5.1 + CUDA 12.1'],
            ['关键依赖', 'ultralytics 8.4.51, OpenCV 4.13.0, NumPy 2.4.2, Pillow 12.2.0'],
            ['预训练模型', 'YOLOv8n (6.2 MB)'],
            ['中文字体', 'SimHei (黑体)']])
add_table_caption(doc, '表 2  实验环境配置')

add_heading_styled(doc, '3.2  检测结果', 2)
add_para(doc, '在输入图像（663 × 518 像素）中，系统共检测出 12 辆车辆，详细结果如表 3 所示。')

make_table(doc,
           ['ID', '车牌类型', '车辆类型', '车身颜色', '置信度'],
           [['#1 Car-B', '蓝牌', '燃油小客车', '灰色', '91.8%'],
            ['#2 Car-G', '绿牌', '新能源车辆', '绿色', '89.8%'],
            ['#3 Car-G', '绿牌', '新能源车辆', '蓝色', '89.3%'],
            ['#4 Car-G', '绿牌', '新能源车辆', '青色', '84.5%'],
            ['#5 Car-B', '蓝牌', '燃油小客车', '蓝色', '80.1%'],
            ['#6 Car-B', '蓝牌', '燃油小客车', '青色', '76.3%'],
            ['#7 Car-G', '绿牌', '新能源车辆', '蓝色', '72.9%'],
            ['#8 Car-G', '绿牌', '新能源车辆', '绿色', '72.1%'],
            ['#9 Car-?', '无牌', '未识别', '灰色', '71.4%'],
            ['#10 Car-B', '蓝牌', '燃油小客车', '青色', '69.1%'],
            ['#11 Car-G', '绿牌', '新能源车辆', '蓝色', '58.3%'],
            ['#12 Car-Y', '黄牌', '燃油货车', '灰色', '51.2%']],
           font_size=9)
add_table_caption(doc, '表 3  车辆识别与分类详细统计')

add_para(doc, '分类汇总如表 4 所示。')

make_table(doc,
           ['类别', '数量', '占比'],
           [['蓝牌·燃油小客车', '4', '33.3%'],
            ['绿牌·新能源车辆', '6', '50.0%'],
            ['黄牌·燃油货车', '1', '8.3%'],
            ['未识别', '1', '8.3%']])
add_table_caption(doc, '表 4  车辆分类汇总')

add_heading_styled(doc, '3.3  结果分析', 2)
add_para(doc, '车辆检测准确率方面，YOLOv8n 在 12 个检测框上的平均置信度为 74.5%，其中 9 个检测'
         '置信度超过 70%，表明模型对车辆目标具有良好的检测能力。相较传统 CV 轮廓查找方法'
         '（同一场景仅检测出 3 个轮廓，且存在大量误检与漏检），深度学习方案的召回率和精确率均有质的提升。')
add_para(doc, '车牌颜色识别方面，11/12 辆车成功识别车牌颜色（识别率 91.7%）。唯一未识别车辆（#9）'
         '置信度较低（0.714），ROI 区域较小，颜色与边缘特征均不显著。绿色车牌识别数量较多（6 辆，50%）'
         '的原因在于其 HSV 范围覆盖了绿-蓝绿色较宽的色调区间，适应该场景的光照变化。')
add_para(doc, '车身颜色识别方面，部分"青色""绿色"的分类与实际可能有偏差（例如白色或银色车辆在阴影下'
         '被误判为青色或绿色），此为 HSV 全局均值分析的固有限制——单一均值无法刻画多色车身或渐变效果。')
add_para(doc, '可视化效果方面，白底三线表输出格式规范，PIL 中文渲染消除了 OpenCV 原生函数的乱码问题，'
         '半透明标注框与避碰标签使图像标注简洁清晰，达到了专业工程演示的视觉效果。')

# ==================== 4. CONCLUSION ====================
add_heading_styled(doc, '4  结论', 1)
add_para(doc, '本文设计并实现了一套基于 YOLOv8 与 OpenCV 的车辆识别与统计系统。系统采用深度学习模型实现'
         '高精度车辆检测，利用 HSV 颜色空间与边缘密度分析完成车牌定位与颜色分类，通过 PIL 库实现中文'
         '标注渲染与结构化报告输出。实验在给定交通场景图像中成功检测并分类 12 辆车辆，车牌颜色识别率'
         '达 91.7%，验证了混合方案的可行性与有效性。')
add_para(doc, '后续改进方向包括：')
add_para(doc, '（1）引入专用车牌检测模型（如 HyperLPR）与 OCR 识别，通过车牌字符内容进行更精确的车辆类型'
         '判定，从根本上规避颜色匹配在复杂光照下的局限性；')
add_para(doc, '（2）采用更细粒度的车身颜色分类算法，如基于 K-Means 聚类的主色调提取，以取代单一的 HSV '
         '全局均值分析；')
add_para(doc, '（3）将系统扩展至视频流处理，结合目标跟踪算法（如 DeepSORT）实现实时车辆检测与跟踪统计。')

# ==================== REFERENCES ====================
add_heading_styled(doc, '参考文献', 1)
refs = [
    '[1] G. Jocher, A. Chaurasia, J. Qiu. "Ultralytics YOLOv8" [EB/OL]. 2023. '
    'https://github.com/ultralytics/ultralytics',
    '[2] G. Bradski. "The OpenCV Library" [J]. Dr. Dobb\'s Journal of Software Tools, 2000.',
    '[3] 中华人民共和国公安部. "GA 36—2018 中华人民共和国机动车号牌" [S]. 2018.',
    '[4] J. Redmon, A. Farhadi. "YOLOv3: An Incremental Improvement" [J]. arXiv preprint '
    'arXiv:1804.02767, 2018.',
]
for ref in refs:
    add_para(doc, ref, size=11)

doc.add_paragraph()

# ==================== APPENDIX ====================
add_heading_styled(doc, '附录 A  主要代码', 1)
add_para(doc, '以下为 vehicle_detect.py 的核心架构代码，完整代码见工程目录。')

with open('vehicle_detect.py', encoding='utf-8') as f:
    code = f.read()

# Truncate to manageable size
code_lines = code.split('\n')
if len(code_lines) > 200:
    code_lines = (code_lines[:80] +
                  ['', '# ... (中间代码省略，完整代码见 vehicle_detect.py) ...', ''] +
                  code_lines[-70:])

for line in code_lines:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.0
    run = p.add_run(line if line else ' ')
    run.font.size = Pt(7)
    run.font.name = 'Consolas'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), 'Consolas')

# ==================== SAVE ====================
doc.save('report.docx')
print('报告已成功导出: report.docx')
