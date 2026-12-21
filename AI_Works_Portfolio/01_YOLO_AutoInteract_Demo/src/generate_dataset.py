# -*- coding: utf-8 -*-
"""
数据集生成器（推荐方式）：离屏渲染仿真环境画面 + 自动生成精确 YOLO 标注。

原理：目标由程序绘制，程序当然知道每个目标的精确位置和类别，
所以标注 100% 准确，且画面里没有任何 PyCharm/任务栏干扰。
画面用 draw_utils 里的同一套绘制代码，和 sim_env.py 像素级一致。

运行：python data/generate_dataset.py [张数]   默认 400 张

输出：
  data/images/shot_0000.jpg ...   （覆盖旧的采集图）
  data/labels/shot_0000.txt ...   （覆盖旧标注；人工标注已备份到 data/manual_backup）

多样性：随机位置、随机半径、随机类别、随机难度(1/2/3)、1~6 个目标，
        部分图故意留空（负样本），贴近真实仿真环境。
"""
import os
import random
import sys

import pygame

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from draw_utils import (KINDS, CLASS_ID, COLORS, draw_target,  # noqa: E402
                        target_box, to_yolo)

W, H = 1280, 720
IMG_DIR = os.path.join(ROOT, "data", "images")
LBL_DIR = os.path.join(ROOT, "data", "labels")
BG = (28, 32, 40)          # 与仿真环境背景一致
FONT = None


def rand_target(level):
    """按难度随机生成一个目标，返回 (kind, x, y, r)。"""
    kind = random.choice(KINDS)
    shrink = 1.0 - 0.18 * (level - 1)          # 与仿真环境完全一致的缩放
    r = int(random.randint(22, 46) * shrink)
    x = random.randint(r + 10, W - r - 10)
    y = random.randint(r + 70, H - r - 10)
    return kind, x, y, r


def generate_one(surface, idx):
    """生成一张图，返回标注行列表。"""
    surface.fill(BG)
    level = random.choice([1, 1, 2, 2, 3])       # 偏向简单，覆盖三档难度
    # 目标数量：多数 1~4 个，偶尔更多，偶尔空图（负样本）
    if random.random() < 0.08:
        n = 0
    else:
        n = random.randint(1, 6)
    lines = []
    placed = []
    for _ in range(n):
        kind, x, y, r = rand_target(level)
        # 简单去重：中心太近就重抽几次
        for _t in range(15):
            if all((x - px) ** 2 + (y - py) ** 2 > (r + pr + 8) ** 2
                   for px, py, pr in placed):
                break
            kind, x, y, r = rand_target(level)
        placed.append((x, y, r))
        draw_target(surface, kind, x, y, r)
        box = target_box(kind, x, y, r)
        lines.append(f"{CLASS_ID[kind]} " + to_yolo(box, W, H))
    return lines


def main(count):
    global FONT
    os.makedirs(IMG_DIR, exist_ok=True)
    os.makedirs(LBL_DIR, exist_ok=True)
    # 用离屏 surface，不需要显示窗口
    surface = pygame.Surface((W, H))
    print(f"生成 {count} 张 {W}x{H} 训练图 -> {IMG_DIR}")
    for i in range(count):
        lines = generate_one(surface, i)
        name = f"shot_{i:04d}"
        pygame.image.save(surface, os.path.join(IMG_DIR, name + ".jpg"))
        with open(os.path.join(LBL_DIR, name + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        if (i + 1) % 50 == 0 or i == 0:
            print(f"  已生成 {i + 1}/{count}")
    print("完成。图片与标注都在 data/images 与 data/labels。")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    main(n)
