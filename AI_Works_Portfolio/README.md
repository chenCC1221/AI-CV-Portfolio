# AI / CV 工程实践作品集

> 姓名：陈谌　|　方向：AI 视觉小工具开发　|　更新时间：2026-12

本作品集汇总了本人在计算机视觉、图像处理方向上的课程实践与个人项目，重点体现**从数据到部署的完整工程闭环**以及**桌面端工具的工程化适配能力**。

---

## 项目一览

### 1. YOLO 实时视觉目标检测与自动交互仿真系统（个人项目 · 主推）
- 完整闭环：数据生成 → 标注 → YOLO 训练 → 评估 → 屏幕实时推理 → 交互仿真
- 工程优化：窗口定位、DPI 适配、防误点、防卡顿、结算自动停止
- 实测指标：mAP50 = 100%，Precision = 99.93%，Recall = 100%
- 目录：`01_YOLO_AutoInteract_Demo/`，演示 `demo.mp4`（约 75 秒）

### 2. 颜色空间 - 多场景证件照背景替换（课程作业）
- RGB / HSV 两种颜色空间分割蓝底并对比，换红 / 白 / 蓝 / 自定义底色
- 目录：`02_IDPhoto_BG_Tool/`

### 3. 图像基本运算 - 科幻头像生成器（课程作业）
- 掩模抠图 + 通道调色 + 两种融合对比 + 光效叠加，普通头像转科技感
- 目录：`03_SciFi_Avatar_Generator/`，效果图见其 `screenshots/`

## 技术栈

Python / OpenCV / YOLO (Ultralytics) / Pygame / NumPy / PyAutoGUI / mss / AI 辅助开发

---

## 目录说明

```
AI_Works_Portfolio/
├── README.md                          # 本文件：总目录说明
├── 01_YOLO_AutoInteract_Demo/         # 项目1：YOLO 主项目（重点）
├── 02_IDPhoto_BG_Tool/                # 项目2：证件照换底色（颜色空间）
├── 03_SciFi_Avatar_Generator/         # 项目3：科幻头像生成器

