# -*- coding: utf-8 -*-
"""
视觉目标交互仿真环境（纯本地离线）—— 多轮挑战版

重要：仿真环境不向外部提供任何目标坐标接口。
AI 只能通过"屏幕画面"获取信息，这与实验要求一致。

============================================================
【给 AI 看的部分：完全没变，模型不用重新训练】
  - 目标本体：仍然调用 draw_utils.draw_target 画纯色圆/方/三角/干扰目标
  - 背景主色：仍然是 (28,32,40)，AI 靠这个颜色定位仿真环境窗口
  - 窗口尺寸：仍然 1280x720
  - 目标位置/大小/停留时间/生成间隔：全部沿用原来的参数
  - 计分/成功交互/漏交互/误交互统计：照旧写入 stats_log.txt（写报告用）

【新增的"仿真环境外壳"：只加在目标之外，不影响 AI 检测】
  - 开始菜单、多轮挑战（5 波 × 8 个目标）、波间结算、最终评级
  - 连击 COMBO 计分、成功交互粒子、飘分动画、简易音效
  - 顶部 HUD、网格背景装饰（颜色极接近背景色，AI 视作背景）
============================================================

运行：
  python game/sim_env.py          # 默认难度 1，先进开始菜单
  python game/sim_env.py 2        # 指定难度 2
  菜单里按 1/2/3 选难度并开始；仿真环境中按 1/2/3 换难度重开；ESC 退出。

配合 AI：先开仿真环境（停在菜单）→ 再开 auto_interact.py → 按空格，
仿真环境进入战斗、AI 同时开始交互，两边同步。
"""
import os
import random
import sys
import math
from datetime import datetime

import pygame

# 让仿真环境脚本能 import 项目根目录的 draw_utils
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from draw_utils import draw_target, COLORS  # noqa: E402

pygame.init()

WIDTH, HEIGHT = 1280, 720
SCREEN = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("YOLO 自动交互仿真场景 · 多轮挑战")

# 让仿真环境窗口始终置顶：这样即使切到 PyCharm/终端，仿真环境也不会被盖住，
# AI 一直能看到完整画面，不会卡在"未定位到仿真环境窗口"。
try:
    import ctypes
    _hwnd = pygame.display.get_wm_info()["window"]
    ctypes.windll.user32.SetWindowPos(
        _hwnd, -1, 0, 0, 0, 0, 0x0001 | 0x0002  # HWND_TOPMOST, NOSIZE|NOMOVE
    )
except Exception:
    pass  # 非 Windows 或失败时忽略，不影响仿真环境本身
FONT = pygame.font.SysFont("Microsoft YaHei", 22)
FONT_BIG = pygame.font.SysFont("Microsoft YaHei", 56)
FONT_MID = pygame.font.SysFont("Microsoft YaHei", 34)
CLOCK = pygame.time.Clock()

# 背景主色不能改：AI 的 find_game_window 就是找这个颜色的连通区域
BG = (28, 32, 40)
GRID = (34, 38, 46)          # 与 BG 差值 ≤6，AI 阈值内会被当成背景，零干扰
# 结算画面专用背景：与 BG 明显不同。AI 找不到 BG 窗口时会判定"仿真环境已结束"并自动停止，
# 从而释放鼠标，让用户能正常按 R / ESC 操作仿真环境。
OVER_BG = (58, 30, 36)
OVER_GRID = (64, 36, 42)
WHITE = (235, 238, 245)
GRAY = (160, 168, 180)
GOLD = (255, 205, 90)

# 目标配置：类别名 -> (RGB颜色, 分值, 半径范围) —— 一个字都没改
TARGETS = {
    "circle":   ((230, 70, 70),   10, (22, 46)),
    "square":   ((70, 130, 235),  20, (22, 46)),
    "triangle": ((70, 210, 120),  30, (22, 46)),
    "hazard":     ((45, 45, 55),   -20, (22, 46)),
}
KINDS = list(TARGETS.keys())
LOG_PATH = os.path.join(os.path.dirname(__file__), "stats_log.txt")

WAVE_SIZE = 8          # 每波生成的目标数
TOTAL_WAVES = 5        # 总共 5 波，打完给评级

# ---------------------------------------------------------------- 简易音效
try:
    import numpy as _np
    pygame.mixer.init()
    _RATE = 44100

    def _tone(freq, dur, vol=0.22, slide=0):
        """用正弦波合成一个短音效，不依赖任何外部音频文件。"""
        n = int(_RATE * dur)
        t = _np.arange(n, dtype=_np.float32) / _RATE
        phase = 2 * _np.pi * _np.cumsum(freq + slide * t) / _RATE
        wave = _np.sin(phase)
        env = _np.linspace(1.0, 0.0, n) ** 1.5
        data = (wave * env * vol * 32767).astype(_np.int16)
        return pygame.sndarray.make_sound(_np.column_stack((data, data)))

    SND = {
        "hit":  _tone(880, 0.09, 0.20, 500),
        "hazard": _tone(170, 0.28, 0.30, -90),
        "miss": _tone(300, 0.10, 0.14, -120),
        "wave": _tone(523, 0.18, 0.20, 300),
        "win":  _tone(659, 0.30, 0.22, 400),
        "ui":   _tone(440, 0.06, 0.14),
    }
except Exception:
    SND = {}


def play(name):
    s = SND.get(name)
    if s is not None:
        try:
            s.play()
        except Exception:
            pass


def write_log(level, score, hits, misses, wrong):
    line = (f"{datetime.now():%Y-%m-%d %H:%M:%S} | 难度={level} 计分={score} "
            f"成功交互={hits} 漏交互={misses} 误交互干扰目标={wrong}\n")
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line)
    print("本局统计:", line.strip())


class Target:
    """一个目标对象。所有位置都是仿真环境内部状态，AI 无法直接访问。"""
    def __init__(self, kind, level):
        color, score, (r0, r1) = TARGETS[kind]
        shrink = 1.0 - 0.18 * (level - 1)          # 难度越高目标越小
        self.kind = kind
        self.color = COLORS[kind]
        self.score = score
        self.r = int(random.randint(r0, r1) * shrink)
        self.x = random.randint(self.r + 10, WIDTH - self.r - 10)
        self.y = random.randint(self.r + 70, HEIGHT - self.r - 10)
        self.life = max(0.9, 2.6 - 0.6 * (level - 1))  # 停留秒数
        self.born = pygame.time.get_ticks()

    def expired(self):
        return pygame.time.get_ticks() - self.born > self.life * 1000

    def hit(self, px, py):
        if self.kind == "circle":
            return (px - self.x) ** 2 + (py - self.y) ** 2 <= self.r ** 2
        return abs(px - self.x) <= self.r and abs(py - self.y) <= self.r

    def draw(self, surface):
        # 与数据集生成脚本共用同一套绘制逻辑 —— 目标本体一个像素没改
        draw_target(surface, self.kind, self.x, self.y, self.r)


class Particle:
    """成功交互小粒子：用金色/白色，绝不用目标的红蓝绿，避免被 YOLO 误认。"""
    def __init__(self, x, y):
        ang = random.uniform(0, 2 * math.pi)
        spd = random.uniform(60, 220)
        self.x, self.y = float(x), float(y)
        self.vx, self.vy = math.cos(ang) * spd, math.sin(ang) * spd
        self.life = 1.0
        self.color = GOLD if random.random() < 0.6 else WHITE

    def update(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.life -= dt * 2.6

    def draw(self, s):
        if self.life > 0:
            pygame.draw.circle(s, self.color,
                               (int(self.x), int(self.y)), max(1, int(4 * self.life)))


class FloatText:
    """成功交互后上浮的飘分文字。"""
    def __init__(self, x, y, text, color):
        self.x, self.y, self.text, self.color = x, y, text, color
        self.life = 1.0

    def update(self, dt):
        self.y -= 46 * dt
        self.life -= dt * 1.6

    def draw(self, s):
        if self.life > 0:
            img = FONT.render(self.text, True, self.color)
            img.set_alpha(int(255 * max(0, self.life)))
            s.blit(img, (self.x, int(self.y)))


def draw_backdrop(s, bg=BG, grid=GRID):
    """铺背景 + 极淡网格。网格色与背景差 ≤6，AI 眼里仍是整块背景。"""
    s.fill(bg)
    for gx in range(0, WIDTH, 80):
        pygame.draw.line(s, grid, (gx, 0), (gx, HEIGHT))
    for gy in range(0, HEIGHT, 80):
        pygame.draw.line(s, grid, (0, gy), (WIDTH, gy))


def draw_hud(s, level, score, combo, wave, hits, misses):
    """顶部 HUD。目标生成区域从 y≈70 开始，所以 HUD 与目标永不重叠。"""
    s.blit(FONT.render(f"难度 {level}   波次 {wave}/{TOTAL_WAVES}   计分 {score}",
                       True, WHITE), (20, 12))
    s.blit(FONT.render(f"成功交互 {hits}   漏交互 {misses}", True, GRAY), (20, 42))
    if combo >= 2:
        img = FONT_MID.render(f"COMBO ×{min(combo, 10)}", True, GOLD)
        s.blit(img, (WIDTH - img.get_width() - 24, 12))
    pygame.draw.line(s, (70, 78, 92), (20, 76), (WIDTH - 20, 76), 2)


def draw_menu(s, level):
    draw_backdrop(s)
    title = FONT_BIG.render("YOLO 自动交互仿真场景", True, WHITE)
    s.blit(title, (WIDTH // 2 - title.get_width() // 2, 150))
    sub = FONT.render("让 AI 只看画面，自己瞄准交互 —— 多轮挑战", True, GRAY)
    s.blit(sub, (WIDTH // 2 - sub.get_width() // 2, 230))

    # 装饰用空心描边，不用实心目标色，避免 AI 在菜单阶段误检
    for cx, col in [
        (WIDTH // 2 - 210, COLORS["circle"]),
        (WIDTH // 2, COLORS["square"]),
        (WIDTH // 2 + 210, COLORS["triangle"]),
    ]:
        pygame.draw.circle(s, col, (cx, 350), 34, 3)
    pygame.draw.circle(s, GOLD, (WIDTH // 2 + 380, 350), 30, 3)

    lines = [
        f"当前难度：{level}   （1 简单 / 2 中等 / 3 困难）",
        "按 1 / 2 / 3 选择难度并开始",
        "按 空格 用当前难度开始（配合 AI 时用这个）",
        "仿真环境中：1/2/3 换难度重开，ESC 退出",
    ]
    for i, text in enumerate(lines):
        img = FONT.render(text, True, WHITE if i == 1 else GRAY)
        s.blit(img, (WIDTH // 2 - img.get_width() // 2, 430 + i * 42))
    pygame.display.flip()


def draw_banner(s, text, sub=""):
    """波间提示：只有文字和细线，不大面积盖住背景（保证 AI 仍能定位窗口）。"""
    draw_backdrop(s)
    img = FONT_MID.render(text, True, GOLD)
    s.blit(img, (WIDTH // 2 - img.get_width() // 2, HEIGHT // 2 - 40))
    if sub:
        im2 = FONT.render(sub, True, WHITE)
        s.blit(im2, (WIDTH // 2 - im2.get_width() // 2, HEIGHT // 2 + 16))
    pygame.display.flip()


def grade(score, hits, misses, wrong):
    total = hits + misses
    rate = hits / total if total else 0.0
    if wrong == 0 and rate >= 0.85:
        return "S"
    if rate >= 0.70 and wrong <= 1:
        return "A"
    if rate >= 0.50:
        return "B"
    return "C"


def draw_result(s, level, score, hits, misses, wrong):
    # 结算画面必须用 OVER_BG：AI 认不出这个颜色 = 仿真环境结束信号，会自动停止释放鼠标
    draw_backdrop(s, OVER_BG, OVER_GRID)
    g = grade(score, hits, misses, wrong)
    s.blit(FONT_BIG.render("本局结束", True, WHITE),
           (WIDTH // 2 - FONT_BIG.size("本局结束")[0] // 2, 110))
    badge = FONT_BIG.render(g, True, GOLD)
    s.blit(badge, (WIDTH // 2 - badge.get_width() // 2, 200))
    rate = hits / (hits + misses) if hits + misses else 0
    rows = [
        f"难度 {level}    计分 {score}",
        f"成功交互 {hits}    漏交互 {misses}    误交互干扰目标 {wrong}",
        f"成功交互率 {rate * 100:.1f}%",
    ]
    for i, text in enumerate(rows):
        img = FONT.render(text, True, WHITE)
        s.blit(img, (WIDTH // 2 - img.get_width() // 2, 320 + i * 46))
    tip = FONT.render("AI 已自动停止   按 R 再来一局   按 ESC 退出", True, GRAY)
    s.blit(tip, (WIDTH // 2 - tip.get_width() // 2, 520))
    pygame.display.flip()


def pick_level(event):
    return {pygame.K_1: 1, pygame.K_2: 2, pygame.K_3: 3}.get(event.key)


def menu(level):
    """开始菜单：按 1/2/3 选难度并开始，空格用当前难度开始。"""
    while True:
        draw_menu(SCREEN, level)
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return None
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    return None
                lv = pick_level(e)
                if lv is not None:
                    play("ui")
                    return lv
                if e.key == pygame.K_SPACE:
                    play("ui")
                    return level
        CLOCK.tick(60)


def result_screen(level, score, hits, misses, wrong):
    """结算画面：R 重开、ESC 退出。"""
    while True:
        draw_result(SCREEN, level, score, hits, misses, wrong)
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return None
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    return None
                if e.key in (pygame.K_r, pygame.K_SPACE):
                    play("ui")
                    return level
        CLOCK.tick(60)


def main(level):
    targets = []
    particles = []
    floats = []
    score = hits = misses = wrong = combo = 0
    wave = 1
    spawned_this_wave = 0
    spawn_interval = max(350, 1100 - 220 * (level - 1))   # 沿用原参数
    last_spawn = pygame.time.get_ticks()
    banner_until = 0
    last_t = pygame.time.get_ticks()

    while True:
        now = pygame.time.get_ticks()
        dt = min(0.05, (now - last_t) / 1000.0)
        last_t = now

        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                write_log(level, score, hits, misses, wrong)
                return None
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    write_log(level, score, hits, misses, wrong)
                    return None
                lv = pick_level(e)
                if lv is not None:                      # 仿真环境中换难度 = 重开一局
                    write_log(level, score, hits, misses, wrong)
                    return lv
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                px, py = e.pos
                for t in targets[:]:
                    if t.hit(px, py):
                        if t.kind == "hazard":
                            wrong += 1
                            combo = 0
                            play("hazard")
                            floats.append(FloatText(t.x, t.y, "-20", (255, 120, 120)))
                        else:
                            combo += 1
                            gained = int(t.score * (1 + min(combo, 10) * 0.1))
                            score += gained
                            hits += 1
                            play("hit")
                            for _ in range(12):
                                particles.append(Particle(t.x, t.y))
                            floats.append(FloatText(t.x, t.y, f"+{gained}", GOLD))
                        targets.remove(t)
                        break

        # 超时移除（干扰目标超时不计漏交互）
        for t in targets[:]:
            if t.expired():
                if t.kind != "hazard":
                    misses += 1
                    combo = 0
                    play("miss")
                targets.remove(t)

        # 波内生成：本波生成满 WAVE_SIZE 个且场上清空后进入结算
        in_banner = now < banner_until
        if not in_banner and spawned_this_wave < WAVE_SIZE:
            if now - last_spawn > spawn_interval and len(targets) < 6:
                targets.append(Target(random.choice(KINDS), level))
                last_spawn = now
                spawned_this_wave += 1
        elif not in_banner and spawned_this_wave >= WAVE_SIZE and not targets:
            play("win" if wave >= TOTAL_WAVES else "wave")
            if wave >= TOTAL_WAVES:
                write_log(level, score, hits, misses, wrong)
                return result_screen(level, score, hits, misses, wrong)
            draw_banner(SCREEN, f"第 {wave} 波完成！",
                        f"计分 {score}　即将进入第 {wave + 1} 波")
            pygame.time.wait(900)
            wave += 1
            spawned_this_wave = 0
            last_spawn = pygame.time.get_ticks()
            banner_until = pygame.time.get_ticks() + 300

        # 特效更新
        for p in particles[:]:
            p.update(dt)
            if p.life <= 0:
                particles.remove(p)
        for f in floats[:]:
            f.update(dt)
            if f.life <= 0:
                floats.remove(f)

        # 绘制：背景 → 目标（本体不变）→ 特效 → HUD
        draw_backdrop(SCREEN)
        for t in targets:
            t.draw(SCREEN)
        for p in particles:
            p.draw(SCREEN)
        for f in floats:
            f.draw(SCREEN)
        draw_hud(SCREEN, level, score, combo, wave, hits, misses)
        pygame.display.flip()
        CLOCK.tick(60)


if __name__ == "__main__":
    current = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    while current is not None:
        shown = menu(current)                 # 开始菜单
        if shown is None:
            break
        current = main(shown)                 # 战斗 + 结算，返回 None 则退出
    pygame.quit()
