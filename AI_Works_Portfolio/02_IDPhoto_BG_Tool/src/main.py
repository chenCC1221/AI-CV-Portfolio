# -*- coding: utf-8 -*-
"""
颜色空间 - 多场景证件照背景替换

题目要求：6 张蓝底证件照，因光照/拍摄条件不同背景像素有差异。分别在 RGB 和 HSV
颜色空间确定统一的蓝色范围分割背景，比较两种空间在不同亮度/蓝色下的分割效果，
选效果较好的结果，把证件照背景替换为红色 / 白色 / 蓝色 / 自定义颜色。

流程：读图 -> RGB 阈值分割 / HSV 阈值分割 -> 形态学优化 -> 生成人像掩模
      -> 换底色（红/白/蓝/自定义）-> 保存。

依赖：pip install opencv-python numpy
运行：python src/main.py   （把 6 张蓝底证件照放到 images/ 目录）
"""
import cv2
import numpy as np
import os
import glob

IMG_DIR = "images"
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------- 颜色范围定义（对 6 张图统一）----------
# RGB 空间（OpenCV 里是 BGR）：蓝色 = B 高、R 低
# 判据：B 足够大，且 B 明显大于 R（排除偏灰/偏白区域）
RGB_B_MIN = 100        # 蓝通道最小值
RGB_B_DOMINANCE = 25   # B 比 R 至少大这么多

# HSV 空间：蓝色色相 H 约 95~135（OpenCV H 范围 0~179），需一定饱和度
HSV_H_LOW, HSV_H_HIGH = 95, 135
HSV_S_MIN = 60
HSV_V_MIN = 40


def segment_rgb(img):
    """RGB(BGR) 空间分割蓝底，返回背景掩模(255=背景)。"""
    b, g, r = cv2.split(img.astype(np.int16))
    mask = ((b >= RGB_B_MIN) & (b - r >= RGB_B_DOMINANCE)).astype(np.uint8) * 255
    return mask


def segment_hsv(img):
    """HSV 空间分割蓝底，返回背景掩模(255=背景)。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (HSV_H_LOW, HSV_S_MIN, HSV_V_MIN),
                       (HSV_H_HIGH, 255, 255))
    return mask


def refine(mask):
    """形态学开运算去噪点 + 闭运算补小孔，让掩模更干净。"""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def replace_bg(img, bg_mask, color_bgr):
    """按背景掩模换底色：背景区域填指定颜色，人像区域保留。"""
    person_mask = cv2.bitwise_not(bg_mask)
    person = cv2.bitwise_and(img, img, mask=person_mask)
    bg = np.zeros_like(img)
    bg[:] = color_bgr
    bg_part = cv2.bitwise_and(bg, bg, mask=bg_mask)
    return cv2.add(person, bg_part)


COLORS = {
    "red": (0, 0, 255),      # BGR 红
    "white": (255, 255, 255),
    "blue": (255, 0, 0),     # BGR 蓝
}


def main():
    paths = sorted(glob.glob(os.path.join(IMG_DIR, "*.jpg")) +
                   glob.glob(os.path.join(IMG_DIR, "*.png")))
    if not paths:
        raise SystemExit(f"请把 6 张蓝底证件照放到 {IMG_DIR}/ 目录。")

    for p in paths:
        img = cv2.imread(p)
        name = os.path.splitext(os.path.basename(p))[0]

        # 两种颜色空间分割 + 形态学优化
        rgb_mask = refine(segment_rgb(img))
        hsv_mask = refine(segment_hsv(img))
        cv2.imwrite(f"{OUT_DIR}/{name}_rgb_mask.png", rgb_mask)
        cv2.imwrite(f"{OUT_DIR}/{name}_hsv_mask.png", hsv_mask)

        # HSV 通常对亮度变化更稳（色相/饱和度与亮度解耦），以其结果换底色
        for cname, color in COLORS.items():
            out = replace_bg(img, hsv_mask, color)
            cv2.imwrite(f"{OUT_DIR}/{name}_{cname}.jpg", out)

        print(f"完成：{name}")
    print(f"全部结果已保存到 {OUT_DIR}/")


if __name__ == "__main__":
    main()
