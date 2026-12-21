# -*- coding: utf-8 -*-
"""
按 7:2:1 划分数据集，并生成 dataset.yaml。

前置条件：data/images/ 下有 JPG，data/labels/ 下有同名 TXT（LabelImg 标注完成）。

运行：python data/split_dataset.py

输出目录：
  data/dataset/images/{train,val,test}/
  data/dataset/labels/{train,val,test}/
  data/dataset/dataset.yaml    （内含绝对路径，避免路径解析出错）

注意：本脚本用随机打乱划分。若某些画面高度相似（连续截屏），
      建议先人工删掉重复图，再划分，避免训练集和测试集泄漏。
"""
import os
import random
import shutil

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 项目根（yolo交互）
IMG_DIR = os.path.join(BASE, "data", "images")
LBL_DIR = os.path.join(BASE, "data", "labels")
DST = os.path.join(BASE, "data", "dataset")

YAML = """path: .
train: images/train
val: images/val
test: images/test

nc: 4
names:
  0: circle
  1: square
  2: triangle
  3: hazard
"""


def main():
    names = [f[:-4] for f in os.listdir(IMG_DIR) if f.lower().endswith(".jpg")]
    missing = [n for n in names if not os.path.exists(os.path.join(LBL_DIR, n + ".txt"))]
    if missing:
        print(f"警告：有 {len(missing)} 张图片没有标注文件，已跳过。例如：{missing[:3]}")
        names = [n for n in names if n not in missing]
    if not names:
        raise SystemExit("没有找到可用的 图片+标注 配对，请先完成采集和标注。")

    random.shuffle(names)
    n = len(names)
    splits = {
        "train": names[:int(0.7 * n)],
        "val": names[int(0.7 * n):int(0.9 * n)],
        "test": names[int(0.9 * n):],
    }
    for part, items in splits.items():
        for sub in ("images", "labels"):
            os.makedirs(os.path.join(DST, sub, part), exist_ok=True)
        for name in items:
            shutil.copy(os.path.join(IMG_DIR, name + ".jpg"),
                        os.path.join(DST, "images", part, name + ".jpg"))
            shutil.copy(os.path.join(LBL_DIR, name + ".txt"),
                        os.path.join(DST, "labels", part, name + ".txt"))
        print(f"{part}: {len(items)} 张")

    with open(os.path.join(DST, "dataset.yaml"), "w", encoding="utf-8") as f:
        f.write(YAML)
    print("已生成", os.path.join(DST, "dataset.yaml"))


if __name__ == "__main__":
    main()
