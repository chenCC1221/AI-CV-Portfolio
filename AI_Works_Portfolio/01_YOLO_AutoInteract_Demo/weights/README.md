# 权重文件说明

本项目权重已随作品集提供，放在 `src/` 目录下，与 `auto_interact.py` 同级，程序可直接加载：

- `src/best.pt`：本次微调训练得到的最佳权重（6.2MB），主程序使用。
- `src/yolov8n.pt`：YOLOv8n 官方预训练权重（6.3MB），`train.py` 微调的起点。

## 交付建议

- **zip 压缩包**：连同 `src/*.pt` 一起打包，面试现场可直接运行演示。
- **GitHub 仓库**：`.gitignore` 已忽略 `*.pt`，如需在仓库中保留，请在仓库设置里单独上传，或改为网盘链接：

  > 网盘链接：【可选填写，如 https://pan.baidu.com/s/xxxx 提取码 xxxx】

  下载后放到 `src/` 目录即可运行。
