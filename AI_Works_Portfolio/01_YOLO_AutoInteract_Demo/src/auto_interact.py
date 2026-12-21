# -*- coding: utf-8 -*-
"""
视觉自动交互控制：截屏 -> YOLO 检测 -> 选择目标 -> 自动控制鼠标交互。

重要：本程序只读取"屏幕像素"，不读取仿真环境内部任何坐标或状态，
      完全满足实验"AI 只能通过仿真环境画面获取目标信息"的要求。

运行流程（所有文件都在 src/ 同一目录）：
  1. 先启动仿真环境：python sim_env.py （停在开始菜单）
  2. 再启动本程序：python auto_interact.py
  3. 准备阶段摆好窗口，按【空格】开始交互
  4. 仿真环境中按 R 换局、结算后自动停止；本程序始终可用 q / ESC 退出

停止（任选其一）：
  1. 按 q 或 ESC —— 全局热键，不管焦点在哪个窗口都能停
  2. 把鼠标猛地甩到屏幕左上角 (0,0) —— pyautogui 失效保护
  3. 点 PyCharm 终端的红色方块「停止」按钮
  4. 达到上限 MAX_ACTIONS 次自动停止
"""
import ctypes
import time
from ctypes import wintypes
from pathlib import Path

# Windows 高 DPI 自动适配：让"截屏坐标"和"鼠标坐标"统一为物理像素。
try:
    ctypes.windll.user32.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDpiAware()
    except Exception:
        pass

import cv2
import mss
import numpy as np
import pyautogui
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "best.pt"   # 权重与本脚本在同一文件夹（提交包布局）

# 顺序必须与 dataset.yaml 的 names 完全一致
NAMES = ["circle", "square", "triangle", "hazard"]
SCORE = {"circle": 10, "square": 20, "triangle": 30, "hazard": -999}
CONF_TH = 0.5          # 置信度阈值：0.5 召回更高，难度2/3的小目标更容易被检出
CLICK_COOLDOWN = 0.14  # 两次交互最小间隔(秒)
MAX_ACTIONS = 220        # 达到上限这么多次自动停，避免鼠标一直被占用
DEDUP_RADIUS = 35      # 去重半径（像素）
DEDUP_TIME = 0.5       # 去重时间窗（秒）：需短于目标停留时间，否则新目标会被误跳过
INFER_IMGSZ = 640      # 用训练时的分辨率，精度最好（CPU 稍慢但更准，减少点空）

VK_Q = 0x51            # Q 键虚拟键码：全局退出
VK_ESC = 0x1B          # ESC 键虚拟键码：全局退出（与仿真环境一致，习惯按 ESC 也能停）
VK_SPACE = 0x20        # 空格键虚拟键码：准备就绪，开始交互

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0


def key_down(vk):
    """全局检测某键是否按下，不需要窗口焦点。"""
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)


def want_quit():
    """q 或 ESC 都算退出请求。"""
    return key_down(VK_Q) or key_down(VK_ESC)


BG = (28, 32, 40)          # 仿真环境战斗画面背景色 RGB
WIN_TITLE = "YOLO 自动交互仿真场景 · 多轮挑战"   # 仿真环境窗口标题（必须与 game 里一致）


class _RECT(ctypes.Structure):
    _fields_ = [("left", wintypes.LONG), ("top", wintypes.LONG),
                ("right", wintypes.LONG), ("bottom", wintypes.LONG)]


def get_game_window_rect():
    """
    用 Windows API 按标题精确定位仿真环境窗口，返回 (left, top, right, bottom)。
    这是最可靠的方式：不依赖颜色，只要仿真环境窗口开着立刻就能找到，
    彻底解决高 DPI / 多窗口下"仿真环境出来了却定位不到"的问题。
    找不到返回 None。
    """
    u = ctypes.windll.user32
    found = []

    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def callback(hwnd, lparam):
        if not u.IsWindowVisible(hwnd):
            return True
        length = u.GetWindowTextLengthW(hwnd)
        if length == 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        u.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value
        # 精确匹配仿真环境标题，排除"文件资源管理器"等无关窗口
        if title != WIN_TITLE:
            return True
        r = _RECT()
        if not u.GetClientRect(hwnd, ctypes.byref(r)):
            return True
        w, h = r.right - r.left, r.bottom - r.top
        if w < 400 or h < 300:       # 明显太小，不是仿真环境窗口
            return True
        # 客户区左上角 -> 屏幕坐标（进程已设 DPI aware，坐标即物理像素）
        pt = wintypes.POINT(0, 0)
        u.ClientToScreen(hwnd, ctypes.byref(pt))
        found.append((pt.x, pt.y, pt.x + w, pt.y + h))
        return False                 # 找到就停止枚举

    u.EnumWindows(WNDENUMPROC(callback), 0)
    return found[0] if found else None


def find_game_window(screen, screen_w, screen_h):
    """
    定位仿真环境窗口：首选 Windows API 按标题精确定位（瞬时、100% 准确）；
    仅当 API 失效时回退到旧的颜色识别作为兼容兜底。
    返回 (left, top, right, bottom)；找不到则返回 None。
    """
    win = get_game_window_rect()
    if win is not None:
        return win

    # ---- 兜底：颜色识别（API 找不到时的兼容方案）----
    rgb = screen[:, :, ::-1]                       # BGR -> RGB
    diff = np.abs(rgb.astype(np.int16) - np.array(BG, dtype=np.int16)).max(axis=2)
    mask = (diff <= 6).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 100000:
        return None
    x, y, w, h = cv2.boundingRect(c)
    if w > screen_w * 0.9 or h > screen_h * 0.9:
        return None
    ratio = w / h if h else 0
    if not (900 <= w <= 2800 and 480 <= h <= 1700 and 1.6 <= ratio <= 1.95):
        return None
    return x, y, x + w, y + h


def still_battle(img):
    """
    快速判断已定位的窗口里是否"仍是战斗画面"。
    只采样 4 个角的像素，几乎零开销；结算色 OVER_BG 与战斗色差异明显，
    因此仿真环境一结束就能立刻停止，不必等下一次全屏定位。
    """
    h, w = img.shape[:2]
    pts = [img[h - 15, 15], img[h - 15, w - 15],
           img[h // 2, 15], img[h // 2, w - 15]]
    arr = np.array(pts, dtype=np.int16)
    target = np.array(BG[::-1], dtype=np.int16)   # RGB -> BGR
    hit = int((np.abs(arr - target).max(axis=1) <= 10).sum())
    return hit >= 2


def wait_until_ready(sct, monitor):
    """
    准备阶段：持续找战斗窗口并提示用户摆好；按空格才开始，按 q/ESC 退出。
    """
    print("=" * 58)
    print("准备阶段：请先启动仿真环境（双击 双击开始仿真环境.bat），停在开始菜单或战斗画面")
    print("找到仿真环境窗口后，按【空格键】开始自动交互；按 q 或 ESC 退出")
    print("=" * 58)
    last_geom = None
    warned = False
    while True:
        if want_quit():
            print("已退出（准备阶段）。")
            return False
        # 用窗口 API 定位：不截屏、不受颜色/DPI 影响，瞬时找到仿真环境窗口
        win = get_game_window_rect()
        if win is None:
            if not warned:
                print("  还没找到仿真环境窗口——请先运行仿真环境，并确认窗口标题为「YOLO 自动交互仿真场景 · 多轮挑战」…")
                warned = True
            time.sleep(0.2)
            continue
        warned = False
        left, top, right, bottom = win
        geom = (left, top, right - left, bottom - top)
        if geom != last_geom:
            print(f"  ✓ 已定位仿真环境画面：位置({left},{top}) 尺寸 {right-left}x{bottom-top}")
            last_geom = geom
        if key_down(VK_SPACE):
            print("开始自动交互！随时按 q 或 ESC 停止。")
            time.sleep(0.4)   # 防止空格被重复触发
            return True
        time.sleep(0.12)


def main():
    if not WEIGHTS.exists():
        raise SystemExit(f"找不到权重 {WEIGHTS}，请先运行 train.py")
    model = YOLO(str(WEIGHTS))

    with mss.mss() as sct:
        monitor = sct.monitors[0]
        if not wait_until_ready(sct, monitor):
            return

        actions = 0
        latencies = 0.0
        last_click = 0.0
        recent_clicks = []     # 去重：最近点过的 (x, y, 时间)
        idle_notified = False  # 结算/菜单暂停提示只打印一次
        cached_win = None      # 缓存窗口位置：避免每帧全屏找窗口（主要卡顿来源）
        last_locate = 0.0      # 上次全屏定位时间
        try:
            while True:
                # 全局退出热键：优先级最高，每轮先检查
                if want_quit():
                    print("检测到退出键，停止自动交互。")
                    break

                t0 = time.time()
                now = time.time()

                # 窗口位置每 2 秒校验一次即可；其余帧直接复用缓存，
                # 省掉"整屏截图 + 形态学找窗口"的开销，帧率明显提升。
                if cached_win is None or now - last_locate > 2.0:
                    full = np.array(sct.grab(monitor))[:, :, :3]   # BGR 整屏
                    win = find_game_window(full, monitor["width"], monitor["height"])
                    if win is None:
                        # 找不到战斗画面 = 结算/菜单或被遮挡：清缓存、停止、释放鼠标
                        cached_win = None
                        if not idle_notified:
                            print("仿真环境已结束/暂停（结算或菜单画面），AI 已停止，鼠标已释放。")
                            print("  在仿真环境里按 R 可再来一局（AI 会自动恢复）；按 q 或 ESC 退出本程序。")
                            idle_notified = True
                        time.sleep(0.2)
                        continue
                    cached_win = win
                    last_locate = now
                idle_notified = False

                left, top, right, bottom = cached_win
                # 只截仿真环境窗口这一块，不再每帧抓整屏（高DPI全屏截图很慢）
                region = {"left": left, "top": top, "width": right - left, "height": bottom - top}
                img = np.array(sct.grab(region))[:, :, :3]

                # 结算/菜单即时停止：背景色已变，强制重新定位，避免误点
                if not still_battle(img):
                    cached_win = None
                    if not idle_notified:
                        print("仿真环境已结束/暂停（结算或菜单画面），AI 已停止，鼠标已释放。")
                        print("  在仿真环境里按 R 可再来一局（AI 会自动恢复）；按 q 或 ESC 退出本程序。")
                        idle_notified = True
                    time.sleep(0.2)
                    continue
                idle_notified = False

                # 把顶部 HUD 区域涂成背景色，避免把"计分/成功交互"等文字误认成目标
                img[:80, :] = BG[::-1]                     # OpenCV 用 BGR

                # 核心：把仿真环境窗口画面送进 YOLO，只拿检测结果
                results = model(img, imgsz=INFER_IMGSZ, conf=CONF_TH, verbose=False)
                boxes = results[0].boxes
                best = None
                if boxes is not None and len(boxes) > 0:
                    for b in boxes:
                        cls = int(b.cls[0].item())
                        conf = float(b.conf[0].item())
                        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                        name = NAMES[cls] if cls < len(NAMES) else str(cls)
                        if name == "hazard":
                            continue                     # 干扰目标绝不交互
                        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                        # 窗口内坐标 -> 整屏绝对坐标（交互要用绝对坐标）
                        sx, sy = left + cx, top + cy
                        # 二次校验：交互点必须落在仿真环境窗口内，杜绝点屏幕其他地方
                        if not (left <= sx < right and top <= sy < bottom):
                            continue
                        # 优先级：分值高、置信度高、靠近窗口中心
                        priority = SCORE.get(name, 0) * conf \
                            - 0.001 * abs(cx - img.shape[1] / 2)
                        if best is None or priority > best[0]:
                            best = (priority, sx, sy, name, conf)

                now = time.time()
                # 清理过期的去重记录
                recent_clicks[:] = [c for c in recent_clicks if now - c[2] < DEDUP_TIME]
                if best is not None and now - last_click > CLICK_COOLDOWN:
                    _, sx, sy, name, conf = best
                    # 去重：这个位置最近刚点过就跳过，避免对同一目标连点
                    if all((sx - px) ** 2 + (sy - py) ** 2 > DEDUP_RADIUS ** 2
                           for px, py, _ in recent_clicks):
                        pyautogui.click(sx, sy)          # 移动+交互一步完成
                        recent_clicks.append((sx, sy, now))
                        last_click = now
                        actions += 1
                        latencies += time.time() - t0
                        print(f"交互 {name} @({sx},{sy}) conf={conf:.2f}")
                        if actions >= MAX_ACTIONS:
                            print(f"已交互 {actions} 次，达到上限，自动停止。")
                            break
        except (KeyboardInterrupt, pyautogui.FailSafeException):
            print("\n已停止自动交互（失效保护/中断）。")

    if actions:
        print(f"共自动交互 {actions} 次，平均响应 {latencies / actions:.3f} 秒")


if __name__ == "__main__":
    main()
