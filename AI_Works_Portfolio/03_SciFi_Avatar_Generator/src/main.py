# -*- coding: utf-8 -*-
"""
图像基本运算 - 科幻头像生成器

用图像算术运算、掩模与 ROI 提取、位运算、图像融合等技术，实现人物区域提取、
亮度与色彩调整、背景融合、光效叠加，把普通头像转换为有科技感的个性化头像。

流程：读图 -> 转灰度 -> 阈值分割白底 -> 掩模抠出人像 -> 对比度/亮度与通道微调
      -> 两种融合方法（掩模硬融合 / 加权透明融合）-> 科技光效叠加 -> 保存

依赖：pip install opencv-python numpy
运行：python src/main.py   （把头像原图放到同目录，例如 bear.png）
"""
import cv2
import numpy as np

# ===================== 1. 读取图片 =====================
# OpenCV 默认通道顺序是 BGR，不是 RGB
portrait = cv2.imread("bear.png")       # 白底头像原图（如卡通熊）
bg = cv2.imread("scifi_bg.jpg")         # 科技感背景图
if portrait is None or bg is None:
    raise SystemExit("找不到 bear.png 或 scifi_bg.jpg，请把两张图放到本目录。")

h, w = portrait.shape[:2]
bg = cv2.resize(bg, (w, h))             # 图像运算要求尺寸一致

# ===================== 2. 提取人像（掩模 / 位运算 / ROI）=====================
gray = cv2.cvtColor(portrait, cv2.COLOR_BGR2GRAY)
# 白底 -> 255，人像 -> 0
_, bg_mask = cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY)
person_mask = cv2.bitwise_not(bg_mask)  # 取反：人像区域为白(255)
person_only = cv2.bitwise_and(portrait, portrait, mask=person_mask)  # 抠出人像

# ===================== 3. 亮度与色彩调整（科技感调色）=====================
# 输出 = alpha * 像素 + beta：alpha 提对比度，beta 提亮度
person_adj = cv2.convertScaleAbs(person_only, alpha=1.2, beta=15)
# BGR 通道：B(0) G(1) R(2)。蓝通道 +20 增强蓝，红通道 -15 减弱红 -> 偏冷科技色
person_adj[:, :, 0] = cv2.add(person_adj[:, :, 0], 20)
person_adj[:, :, 2] = cv2.subtract(person_adj[:, :, 2], 15)

# ===================== 4. 两种融合方法对比 =====================
# 方法1：掩模硬融合 —— 背景挖空后加人像，边缘清晰
bg_cut = cv2.bitwise_and(bg, bg, mask=bg_mask)
result1 = cv2.add(bg_cut, person_adj)

# 方法2：加权透明融合 —— 人像带透明度，过渡自然
person_full = np.zeros_like(bg)
person_full[person_mask > 0] = person_adj[person_mask > 0]
result2 = cv2.addWeighted(bg, 0.35, person_full, 0.65, 0)

# ===================== 5. 光效叠加（科技感 glow）=====================
# 高斯模糊做柔光层，再与原图叠加，制造科技光晕
glow = cv2.GaussianBlur(result2, (0, 0), 15)
result3 = cv2.addWeighted(result2, 1.4, glow, -0.4, 0)

# ===================== 6. 展示与保存 =====================
cv2.imshow("method1 - hard mask", result1)
cv2.imshow("method2 - weighted blend", result2)
cv2.imshow("method3 - glow effect", result3)
cv2.waitKey(0)
cv2.destroyAllWindows()
cv2.imwrite("output_hard.jpg", result1)
cv2.imwrite("output_blend.jpg", result2)
cv2.imwrite("output_glow.jpg", result3)
print("已保存 output_hard.jpg / output_blend.jpg / output_glow.jpg")
