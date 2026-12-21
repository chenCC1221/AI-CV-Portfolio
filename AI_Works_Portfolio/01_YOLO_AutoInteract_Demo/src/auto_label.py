# -*- coding: utf-8 -*-
"""
自动标注脚本：根据目标的纯色特征自动生成 YOLO 格式标注。

原理：仿真环境里四类目标是固定纯色，与 PyCharm/桌面背景完全不同：
  circle   红圆   BGR(70, 70, 230)
  square   蓝方   BGR(236, 13q0 , 69)
  triangle 绿三角 BGR(121, 210, 70)
  hazard     干扰目标   BGR(55, 45, 45)（深灰，需特殊处理）

用法：
  python auto_label.py verify   # 验证模式：只在你手动标注的图上比对，不写文件
  python auto_label.py run      # 正式模式：为所有图片生成标注（跳过已有TXT的）

注意：默认"跳过已有 .txt 的图片"，不会覆盖你手动标注的成果。
"""
import glob
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 项目根（yolo交互）
IMG_DIR = os.path.join(ROOT, "data", "images")
LBL_DIR = os.path.join(ROOT, "data", "labels")

# 类别编号必须与 classes.txt / dataset.yaml 一致
# 0=circle 1=square 2=triangle 3=hazard
COLORS = {
    0: (70, 70, 230),     # circle 红（BGR）
    1: (236, 130, 69),    # square 蓝
    2: (121, 210, 70),    # triangle 绿
}
TOL = 28                  # 颜色容差（严格，只匹配目标纯色核心，避免误检PyCharm界面）
MIN_AREA = 300            # 最小连通域面积，过滤噪点
EXPAND = 1.5              # 检测框放大系数：纯色核心外还有抗锯齿边缘，放大后贴合人工框


def detect_shapes(img):
    """检测红圆/蓝方/绿三角，返回 [(cls, x_min,y_min,x_max,y_max), ...]"""
    h, w = img.shape[:2]
    found = []
    for cls, color in COLORS.items():
        c = np.array(color, dtype=np.int16)
        diff = np.abs(img.astype(np.int16) - c).max(axis=2)
        mask = (diff <= TOL).astype(np.uint8)
        # 形态学开运算去噪
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        n, labels, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area < MIN_AREA:
                continue
            # 以中心为基准放大检测框，覆盖抗锯齿边缘
            cx, cy = x + bw / 2, y + bh / 2
            nw, nh = bw * EXPAND, bh * EXPAND
            x1, y1 = max(0, int(cx - nw / 2)), max(0, int(cy - nh / 2))
            x2, y2 = min(w, int(cx + nw / 2)), min(h, int(cy + nh / 2))
            found.append((cls, x1, y1, x2, y2))
    return found, (w, h)


def detect_hazards(img, known_boxes):
    """干扰目标是深灰色，靠橙色引线定位：找橙色短线，其下方附近的深灰圆即干扰目标。"""
    h, w = img.shape[:2]
    # 橙色引线 BGR ≈ (40, 190, 255)
    orange = np.array((40, 190, 255), dtype=np.int16)
    diff = np.abs(img.astype(np.int16) - orange).max(axis=2)
    omask = (diff <= 45).astype(np.uint8)
    kernel = np.ones((5, 5), np.uint8)
    omask = cv2.morphologyEx(omask, cv2.MORPH_OPEN, kernel)
    n, labels, stats, cent = cv2.connectedComponentsWithStats(omask, 8)
    hazards = []
    # 深灰干扰目标掩膜
    dark = np.array((55, 45, 45), dtype=np.int16)
    ddiff = np.abs(img.astype(np.int16) - dark).max(axis=2)
    dmask = (ddiff <= 14).astype(np.uint8)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 30:
            continue
        ox, oy = cent[i]
        # 引线下方 5~70 像素范围找深灰连通域（裁剪到图像范围内）
        y0, y1 = max(0, int(oy + 2)), min(h, int(oy + 75))
        x0, x1 = max(0, int(ox - 60)), min(w, int(ox + 60))
        if y1 <= y0 or x1 <= x0:
            continue
        region = dmask[y0:y1, x0:x1]
        nr, lr, sr, cr = cv2.connectedComponentsWithStats(region, 8)
        best = None
        for j in range(1, nr):
            rx, ry, rw, rh, a = sr[j]
            # 真干扰目标本体约 300x300，面积数万；任务栏/图标深灰块远小于此
            if a < 3000:
                continue
            if best is None or a > best[4]:
                best = (rx + x0, ry + y0, rw, rh, a)
        if best:
            bx, by, bw2, bh2, a = best
            hazards.append((3, int(bx), int(by), int(bx + bw2), int(by + bh2)))
    return hazards


def to_yolo_line(box, w, h):
    cls, x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2 / w
    cy = (y1 + y2) / 2 / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def iou(a, b):
    ax1, ay1, ax2, ay2 = a[1:5]
    bx1, by1, bx2, by2 = b[1:5]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)


def verify():
    """用手动标注的图验证算法准确率"""
    txts = sorted(glob.glob(os.path.join(LBL_DIR, "shot_*.txt")))
    print(f"验证模式：共 {len(txts)} 张人工标注图")
    total_gt = total_pred = total_match = 0
    for tf in txts:
        name = os.path.basename(tf).replace(".txt", ".jpg")
        img = cv2.imread(os.path.join(IMG_DIR, name))
        if img is None:
            continue
        h, w = img.shape[:2]
        # 人工标注（绝对坐标）
        gt = []
        for line in open(tf, encoding="utf-8"):
            p = line.split()
            if len(p) < 5:
                continue
            cls = int(p[0])
            cx, cy = float(p[1]) * w, float(p[2]) * h
            bw, bh = float(p[3]) * w, float(p[4]) * h
            gt.append((cls, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
        pred, _ = detect_shapes(img)
        for b in detect_hazards(img, pred):
            pred.append(b)
        matched = set()
        for g in gt:
            for i, p in enumerate(pred):
                if i not in matched and g[0] == p[0] and iou(g, p) > 0.5:
                    matched.add(i)
                    break
        total_gt += len(gt)
        total_pred += len(pred)
        total_match += len(matched)
        if len(matched) != len(gt) or len(gt) != len(pred):
            print(f"  {name}: 人工{len(gt)}个 自动{len(pred)}个 匹配{len(matched)}个")
    prec = total_match / total_pred if total_pred else 0
    rec = total_match / total_gt if total_gt else 0
    print(f"\n汇总: 人工标注{total_gt}个, 自动检测{total_pred}个, 正确匹配{total_match}个")
    print(f"精确率 Precision={prec:.1%}  召回率 Recall={rec:.1%}")


def run():
    imgs = sorted(glob.glob(os.path.join(IMG_DIR, "shot_*.jpg")))
    os.makedirs(LBL_DIR, exist_ok=True)
    print(f"正式模式：共 {len(imgs)} 张图片")
    created = skipped = saved = 0
    for ip in imgs:
        name = os.path.basename(ip).replace(".jpg", ".txt")
        tp = os.path.join(LBL_DIR, name)
        if os.path.exists(tp):
            skipped += 1
            continue  # 不覆盖已有标注（含人工标注）
        img = cv2.imread(ip)
        if img is None:
            continue
        boxes, (w, h) = detect_shapes(img)
        hazards = detect_hazards(img, boxes)
        boxes.extend(hazards)
        # 一张图里同类目标可能重叠，做简单非极大抑制
        boxes.sort(key=lambda b: (b[1] + b[3]) * (b[2] + b[4]), reverse=True)
        keep = []
        for b in boxes:
            if all(not (b[0] == k[0] and iou(b, k) > 0.5) for k in keep):
                keep.append(b)
        if keep:
            with open(tp, "w", encoding="utf-8") as f:
                for b in keep:
                    f.write(to_yolo_line(b, w, h) + "\n")
            created += 1
        else:
            # 无目标的图：写空文件（负样本，对训练有用）
            open(tp, "w", encoding="utf-8").close()
            saved += 1
    print(f"完成：新建标注 {created} 张，空标注(无目标) {saved} 张，跳过已有 {skipped} 张")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "verify"
    if mode == "run":
        run()
    else:
        verify()
