# -*- coding: utf-8 -*-
"""
YOLOv8 微调训练 + 测试集评估。

前置条件：已运行 data/split_dataset.py 生成 data/dataset/dataset.yaml

运行：python train.py

输出：
  runs/detect/interacting/weights/best.pt     <- 最佳权重，后面 AI 要用
  runs/detect/interacting/results.png         <- 损失与 mAP 曲线，写报告用
  runs/detect/interacting/confusion_matrix.png
"""
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent       # 项目根（yolo交互）
HERE = Path(__file__).resolve().parent              # 本脚本所在文件夹（完整代码 + 训练权重）
DATA = ROOT / "data" / "dataset" / "dataset.yaml"


def main():
    if not DATA.exists():
        raise SystemExit("找不到 dataset.yaml，请先运行 python data/split_dataset.py")

    # yolov8n 是 nano 版：速度最快、显存占用最小，适合第一次接触
    # 首次运行会自动下载 yolov8n.pt 预训练权重（需要联网）
    model = YOLO(str(HERE / "yolov8n.pt"))

    model.train(
        data=str(DATA),
        epochs=80,        # 训练轮数；数据少可以先改成 50 试试
        imgsz=640,        # 输入分辨率
        batch=8,          # 显存不足改成 4 或 2
        lr0=0.001,        # 初始学习率
        patience=20,      # 20 轮没有提升就早停
        project=str(ROOT / "runs" / "detect"),
        name="interacting",
        exist_ok=True,
        plots=True,
    )

    # 在测试集上评估，输出 P / R / mAP50 / mAP50-95
    metrics = model.val(data=str(DATA), split="test")
    print(f"Precision={metrics.box.mp:.4f}  Recall={metrics.box.mr:.4f}")
    print(f"mAP50={metrics.box.map50:.4f}  mAP50-95={metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
