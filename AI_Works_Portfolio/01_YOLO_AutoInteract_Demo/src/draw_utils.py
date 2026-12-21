# -*- coding: utf-8 -*-
"""
目标绘制与标注框的共享模块。

仿真环境 sim_env.py 和数据集生成脚本 generate_dataset.py 都调用这里，
保证"训练图里的目标"和"实际仿真环境里的目标"像素级一致，
并且标注框由同一份几何定义算出，100% 准确。

类别编号（必须与 classes.txt / dataset.yaml / AI 程序一致）：
  0=circle 1=square 2=triangle 3=hazard
"""
import pygame

# 颜色 RGB（pygame 用 RGB）
COLORS = {
    "circle":   (230, 70, 70),     # 红圆
    "square":   (70, 130, 235),    # 蓝方
    "triangle": (70, 210, 120),    # 绿三角
    "hazard":     (45, 45, 55),      # 深灰干扰目标
}
CLASS_ID = {"circle": 0, "square": 1, "triangle": 2, "hazard": 3}
KINDS = list(CLASS_ID.keys())


def draw_target(surface, kind, x, y, r):
    """把一个目标画到 surface 上，(x,y) 是中心，r 是半径。"""
    color = COLORS[kind]
    if kind == "circle":
        pygame.draw.circle(surface, color, (x, y), r)
    elif kind == "square":
        pygame.draw.rect(surface, color, (x - r, y - r, 2 * r, 2 * r))
    elif kind == "triangle":
        pygame.draw.polygon(surface, color, [
            (x, y - r), (x - r, y + r), (x + r, y + r),
        ])
    else:  # hazard：黑色圆 + 橙色引线
        pygame.draw.circle(surface, color, (x, y), r)
        pygame.draw.line(surface, (255, 190, 40),
                         (x, y - r), (x + 12, y - r - 18), 4)


def target_box(kind, x, y, r):
    """返回目标的像素框 (xmin, ymin, xmax, ymax)，与 draw_target 严格对应。"""
    if kind == "hazard":
        # 干扰目标要把橙色引线一起框进去
        return (x - r - 2, y - r - 22, x + r + 4, y + r + 2)
    # 圆/方/三角的外接矩形
    return (x - r, y - r, x + r, y + r)


def to_yolo(box, w, h):
    """像素框 -> YOLO 归一化格式：cls cx cy bw bh"""
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2 / w
    cy = (y1 + y2) / 2 / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return f"{cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
