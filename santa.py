# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26"]
# ///
"""NumPy だけで作るプロシージャル・ターミナルアニメーション。

画面を (rows*2, cols) のピクセル配列として扱い、毎フレーム全ピクセルの RGB を
NumPy で一括計算 → 上下2ピクセルを「▀」1文字(前景=上, 背景=下)に詰めて
ANSI 24bit カラーで出力する。

    uv run santa.py            # Ctrl+C で終了
    uv run santa.py --frames 1 # 1フレームだけ出力
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time

import numpy as np

FPS = 30
BAYER = np.array([
    [0, 8, 2, 10],
    [12, 4, 14, 6],
    [3, 11, 1, 9],
    [15, 7, 13, 5],
])

# 自作のピクセルスプライト(1文字=1ピクセル, '.'は透過)。右向きに飛ぶ。
SPRITE = [
    "............B.B.",
    "....WW......BBN.",
    "...RRRR....BBB..",
    "..RRKRR....BBBB.",
    "YRRRRRRR--BBBB..",
    ".RRRRRRR...B..B.",
    "YYYYYYYYY.......",
]
PALETTE = {
    "R": (0.85, 0.10, 0.12), "W": (1.0, 0.95, 0.9), "K": (0.1, 0.05, 0.05),
    "B": (0.45, 0.28, 0.15), "N": (1.0, 0.2, 0.2), "Y": (0.95, 0.75, 0.2),
    "-": (0.6, 0.45, 0.3),
}


def fft_noise(h: int, w: int, beta: float, seed: int) -> np.ndarray:
    """1/f^beta スペクトルのノイズを FFT で生成し 0..1 に正規化。"""
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    f = np.sqrt(fx**2 + fy**2)
    f[0, 0] = 1.0
    spec = (rng.normal(size=f.shape) + 1j * rng.normal(size=f.shape)) / f**beta
    spec[0, 0] = 0
    n = np.fft.irfft2(spec, s=(h, w))
    return (n - n.min()) / (np.ptp(n) + 1e-9)


class Scene:
    def __init__(self, cols: int, rows: int):
        self.w, self.h = cols, rows * 2  # ▀ で縦解像度2倍
        self.scale = max(1, min(self.w // 100, self.h // 56))
        self.horizon = int(self.h * 0.55)
        y, x = np.mgrid[0 : self.h, 0 : self.w]
        self.y = y / self.h
        self.x = x / self.w
        # 山の稜線: 1次元ノイズ(FFTノイズの1行)を2層
        self.ridge_far = fft_noise(4, self.w * 2, 1.6, 1)[0]
        self.ridge_near = fft_noise(4, self.w * 2, 1.9, 2)[0]
        # 雲: 横に長い2Dノイズをタイル状にスクロールさせる
        self.cloud = fft_noise(self.h, self.w * 2, 1.4, 3)
        # サンタ: スプライトを RGB 配列とアルファマスクに変換
        sh, sw = len(SPRITE), len(SPRITE[0])
        self.spr_rgb = np.zeros((sh, sw, 3))
        self.spr_a = np.zeros((sh, sw), bool)
        for i, row in enumerate(SPRITE):
            for j, ch in enumerate(row):
                if ch in PALETTE:
                    self.spr_rgb[i, j] = PALETTE[ch]
                    self.spr_a[i, j] = True
        self.spr_rgb = self.spr_rgb.repeat(self.scale, axis=0).repeat(self.scale, axis=1)
        self.spr_a = self.spr_a.repeat(self.scale, axis=0).repeat(self.scale, axis=1)
        self.trail = np.zeros((self.h, self.w))  # 軌跡の明るさ(毎フレーム減衰)
        self.gifts: list[list[float]] = []  # [x, y, vy]
        self.next_drop = 1.0
        self.presents = 0
        self.altitude = 0.0
        self.last_t = 0.0
        self.rng = np.random.default_rng(7)

    def render(self, t: float) -> np.ndarray:
        h, w, hz = self.h, self.w, self.horizon
        y, x = self.y, self.x
        img = np.zeros((h, w, 3))

        # 空: 縦グラデーション
        top = np.array([0.08, 0.10, 0.30])
        low = np.array([0.95, 0.55, 0.35])
        g = np.clip(y / (hz / h), 0, 1)[..., None] ** 1.3
        img[:] = top * (1 - g) + low * g

        # 太陽: 距離場 + グロー
        sx, sy = 0.65 + 0.2 * np.sin(t * 0.05), 0.62 * hz / h
        d = np.hypot((x - sx) * w / h, y - sy)
        halo = (0.50 * np.exp(-d * 14))[..., None]
        img += (np.array([1.0, 0.62, 0.38]) - img) * halo
        disc = np.clip((0.036 - d) * h + 0.5, 0, 1)[..., None]
        sun = np.array([1.0, 0.82, 0.55]) + np.clip(1 - d / 0.036, 0, 1)[..., None] * [0, 0.14, 0.28]
        img += (sun - img) * disc

        # 雲: ノイズを横スクロールして閾値でマスク
        off = int(t * 6 * self.scale) % w
        c = self.cloud[:, off : off + w]
        cloud_fade = np.clip((0.88 - y * h / hz) / 0.25, 0, 1)
        cm = np.clip((c - 0.45) * 3, 0, 1) * cloud_fade
        img = img * (1 - cm[..., None] * 0.6) + np.array([1.0, 0.85, 0.8]) * cm[..., None] * 0.6

        # 山: 稜線より下を塗る(視差で遠景はゆっくり)
        cols = np.arange(w)
        for ridge, speed, base, amp, col in (
            (self.ridge_far, 2, 0.08, 0.30, (0.42, 0.30, 0.50)),
            (self.ridge_near, 5, 0.02, 0.16, (0.16, 0.12, 0.24)),
        ):
            r = ridge[(cols + int(t * speed * self.scale)) % ridge.size]
            ry = hz - (base + amp * r) * hz
            coverage = np.clip(np.arange(hz)[:, None] - ry + 0.5, 0, 1)[..., None]
            img[:hz] += (col - img[:hz]) * coverage

        img = self._santa(img, t)

        # 水面: 地平線より上を、sin でずらした座標から逆向きにサンプリング(反射)
        wy = np.arange(hz, h)
        depth = (wy - hz) / max(h - hz, 1)
        src_y = np.clip(2 * hz - wy - 1, 0, hz - 1)
        ripple = np.sin(wy[:, None] * (0.9 / self.scale) - t * 3 + x[hz:] * 20)
        src_x = np.clip(cols + ripple * (2 * self.scale) * (0.3 + depth[:, None]), 0, w - 1)
        left = src_x.astype(int)
        right = np.minimum(left + 1, w - 1)
        a = img[src_y[:, None], left]
        b = img[src_y[:, None], right]
        refl = a + (b - a) * (src_x - left)[..., None]
        img[hz:] = refl * (0.75 - 0.3 * depth[:, None, None]) + np.array([0.02, 0.05, 0.12])

        return np.clip(img, 0, 1)


    def _santa(self, img: np.ndarray, t: float) -> np.ndarray:
        h, w, hz = self.h, self.w, self.horizon
        dt, self.last_t = t - self.last_t, t
        sh, sw = self.spr_a.shape
        scale = self.scale
        span = w + sw * 2
        px = int((t * 14 * scale) % span) - sw
        py = int(hz * 0.35 + np.sin(t * 1.3) * hz * 0.15 + np.sin(t * 3.1) * 2 * scale)
        self.altitude = (hz - py) / hz * 2000

        # 軌跡: 減衰させてから、ソリ後方に新しい光を足す
        self.trail *= 0.90
        tx, ty = px, py + sh - 2 * scale
        if 0 <= tx < w and 0 <= ty < h:
            self.trail[ty, tx] = 1.0
            jx = np.clip(tx - self.rng.integers(0, 4 * scale, 3), 0, w - 1)
            jy = np.clip(ty + self.rng.integers(-scale, scale + 1, 3), 0, h - 1)
            self.trail[jy, jx] = np.maximum(self.trail[jy, jx], 0.7)
        img = img + np.array([1.0, 0.9, 0.5]) * (self.trail ** 1.5)[..., None]

        # プレゼント: 一定間隔で投下、重力で落下、地平線に着いたらカウント
        self.next_drop -= dt
        if self.next_drop <= 0 and 0 <= px < w - sw:
            self.gifts.append([px + 4 * scale, py + sh, 0.0])
            self.next_drop = 1.2 + self.rng.random()
        alive = []
        for g in self.gifts:
            g[2] += 40 * scale * dt
            g[1] += g[2] * dt
            if g[1] >= hz - scale:
                self.presents += 1
                continue
            alive.append(g)
            gx, gy = int(g[0]), int(g[1])
            img[max(gy, 0) : gy + 2 * scale, max(gx, 0) : gx + 2 * scale] = (0.2, 0.8, 0.3)
            if 0 <= gy < h and 0 <= gx < w:
                img[gy : gy + scale, gx : gx + scale] = (0.95, 0.2, 0.2)  # リボン
        self.gifts = alive

        # スプライトを画面内にクリップして合成
        y0, x0 = max(py, 0), max(px, 0)
        y1, x1 = min(py + sh, hz), min(px + sw, w)
        if y1 > y0 and x1 > x0:
            sub_a = self.spr_a[y0 - py : y1 - py, x0 - px : x1 - px]
            sub_c = self.spr_rgb[y0 - py : y1 - py, x0 - px : x1 - px]
            region = img[y0:y1, x0:x1]
            region[sub_a] = sub_c[sub_a]
        return img


def to_ansi(img: np.ndarray) -> str:
    """(2R, C, 3) の 0..1 RGB を ▀ + 24bit ANSI の文字列へ。"""
    rows, cols = img.shape[:2]
    # 1階調未満の差を近傍に分散し、暗いグラデーションの縞を抑える。
    threshold = BAYER[np.arange(rows)[:, None] % 4, np.arange(cols) % 4]
    px = (img * 255 + (threshold[..., None] + 0.5) / 16).astype(np.uint8)
    top, bot = px[0::2], px[1::2]
    lines = []
    for tr, br in zip(top, bot):
        lines.append(
            "".join(
                f"\x1b[38;2;{a[0]};{a[1]};{a[2]}m\x1b[48;2;{b[0]};{b[1]};{b[2]}m▀"
                for a, b in zip(tr.tolist(), br.tolist())
            )
            + "\x1b[0m"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=0, help="0 = 無限")
    args = ap.parse_args()

    cols, lines = shutil.get_terminal_size((100, 30))
    rows = max(lines - 2, 8)
    scene = Scene(cols, rows)
    out = sys.stdout
    out.write("\x1b[?25l\x1b[2J")  # カーソル非表示 + 画面クリア
    frame, t0 = 0, time.perf_counter()
    try:
        while args.frames == 0 or frame < args.frames:
            start = time.perf_counter()
            t = start - t0
            body = to_ansi(scene.render(t))
            fps = frame / t if t > 0 else 0
            status = (
                f" altitude {scene.altitude:,.0f} m | presents {scene.presents}"
                f" | cells {cols * rows:,} | {fps:4.1f} fps "
            )
            out.write("\x1b[H" + body + "\n\x1b[0m" + status.ljust(cols)[:cols])
            out.flush()
            frame += 1
            # 締め切り基準で待つ(sleep の誤差を累積させない)
            time.sleep(max(0.0, t0 + frame / FPS - time.perf_counter()))
    except KeyboardInterrupt:
        pass
    finally:
        out.write("\x1b[0m\x1b[?25h\n")


if __name__ == "__main__":
    main()
