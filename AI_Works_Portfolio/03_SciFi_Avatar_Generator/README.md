# 图像基本运算 - 科幻头像生成器

## 1. 项目简介

利用 Python 和 OpenCV，通过图像算术运算、掩模与 ROI 提取、位运算以及图像融合等技术，实现人物区域提取、亮度与色彩调整、背景融合、光效叠加等操作，把普通头像照片转换为具有科技感的个性化头像。

## 2. 技术流程

1. **人物区域提取**：转灰度 → 阈值分割白底 → `bitwise_not` 取反得人像掩模 → `bitwise_and` 抠出人像（ROI）。
2. **亮度与色彩调整**：`convertScaleAbs(alpha=1.2, beta=15)` 提对比度和亮度；按 BGR 通道对蓝通道 +20、红通道 -15，制造冷色科技感。
3. **背景融合（两种方法一对比）**：
   - 方法1 掩模硬融合：`bitwise_and` 挖空背景 + `cv2.add`，人像不透明、边缘清晰。
   - 方法2 加权透明融合：`addWeighted(背景, 0.35, 人像, 0.65, 0)`，过渡自然。
4. **光效叠加**：高斯模糊做柔光层，再 `addWeighted` 叠加，制造科技光晕。

## 3. 答辩高频考点

- 图像算术运算（`convertScaleAbs`、通道加减、`cv2.add` vs `+` 的溢出区别）
- 掩模与 ROI 提取、位运算（`bitwise_and` / `bitwise_not`）
- 两种融合方法对比（硬融合 vs 加权融合 `addWeighted`）
- 高斯模糊与光效叠加

> 完整的逐块讲解见根目录的 `答辩讲解_GitHub提交_速成.md`（给自己看，交付前删）。

## 4. 运行说明

```bash
pip install opencv-python numpy
# 把头像原图 bear.png 与科技背景 scifi_bg.jpg 放到 src/ 目录
python src/main.py
```

运行后弹出三个窗口（硬融合 / 加权融合 / 光效），按任意键关闭，保存三张结果图。

## 5. 成果展示

- 原图：`screenshots/source_bear.png`
- 科技感成品：`screenshots/result_tech_1.png`、`screenshots/result_tech_2.png`

## 6. 依赖

opencv-python / numpy。
