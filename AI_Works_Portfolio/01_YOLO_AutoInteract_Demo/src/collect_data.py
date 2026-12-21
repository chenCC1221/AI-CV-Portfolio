# -*- coding: utf-8 -*-
"""
数据采集：自动截取"整个屏幕"，保存为 JPG。

步骤：
  1. 先运行 game/sim_env.py 打开仿真环境，窗口不要被遮挡
  2. 再运行：python data/collect_data.py 350   （参数是目标张数）
  3. 脚本每 0.35 秒截一屏，自动跳过与上一帧高度相似的画面
     （避免 300 张里全是同一个画面），也可按 Ctrl+C 提前结束。

输出：data/images/shot_0000.jpg ...

注意：
  - 截屏包含整个屏幕，所以请把浏览器/无关窗口最小化或移走
  - 采集时让目标出现在不同位置、大小，并切换 1/2/3 难度，保证多样性
  - 这 350 张就是后面用 LabelImg 人工标注的原始数据
"""
import os
import sys
import time

import cv2
import mss
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "images")
os.makedirs(OUT, exist_ok=True)


def main(target):
    saved = 0
    prev = None
    with mss.mss() as sct:
        monitor = sct.monitors[0]          # 0 = 整个虚拟屏幕
        print(f"开始采集，目标 {target} 张。按 Ctrl+C 提前结束。")
        try:
            while saved < target:
                img = np.array(sct.grab(monitor))[:, :, :3]   # BGRA -> BGR
                # 与上一帧差异太小就跳过，保证样本多样性
                if prev is not None and \
                   np.mean(np.abs(img.astype(np.float32) - prev.astype(np.float32))) < 0.05:
                    time.sleep(0.05)
                    continue
                prev = img.copy()
                name = f"shot_{saved:04d}.jpg"
                cv2.imwrite(os.path.join(OUT, name), img,
                            [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                saved += 1
                print(f"\r已保存 {saved}/{target}", end="", flush=True)
                time.sleep(0.35)
        except KeyboardInterrupt:
            pass
    print(f"\n采集完成，共 {saved} 张，目录：{OUT}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 350)
