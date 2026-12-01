# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26"]
# ///
"""An animated winter lantern, drawn with colored terminal characters.

Run with `uv run lantern.py`. Press Ctrl+C to exit.
"""
import argparse
import shutil
import sys
import time

import numpy as np

FPS = 30
GLYPHS = np.array(list(" .:-+=*#%@"))
FLAKE_GLYPHS = np.array(list(".+*"))
FLASH_PALETTES = (
    (105, 255, 210),
    (255, 188, 95),
    (204, 150, 255),
)


class Lantern:
    def __init__(self, cols: int, rows: int):
        self.cols = cols
        self.rows = rows
        self.step = 2.06 / rows
        self.aspect = 0.55
        self.y, self.x = np.meshgrid(
            (np.arange(rows) + 0.5) * self.step,
            (np.arange(cols) + 0.5 - cols / 2) * self.step * self.aspect,
            indexing="ij",
        )
        rng = np.random.default_rng(37)
        self.grain = rng.random((rows, cols))
        self.flakes = rng.random((200, 5))
        self.build()

    def to_cell(self, sx, sy):
        """World coordinates to the cells inside the glass, plus the mask of points kept."""
        cols = np.floor(sx / (self.step * self.aspect) + self.cols / 2).astype(int)
        rows = np.floor(sy / self.step).astype(int)
        keep = (cols >= 0) & (cols < self.cols) & (rows >= 0) & (rows < self.rows)
        keep[keep] = self.glass[rows[keep], cols[keep]]
        return rows[keep], cols[keep], keep

    def glow(self, cx, cy, spread):
        return np.exp(-((self.x - cx) ** 2 + (self.y - cy) ** 2) / spread)

    def paint(self, mask, color, density=0.6, glyph=None):
        """Lay down an opaque layer with a material-specific glyph density."""
        self.ink[mask] = np.broadcast_to(color, self.ink.shape)[mask]
        if glyph is None:
            levels = np.broadcast_to(density, mask.shape)
            levels = np.clip((levels * 9 + self.grain * 0.85).astype(int), 1, 9)
            self.letters[mask] = GLYPHS[levels[mask]]
        else:
            self.letters[mask] = glyph

    def window(self, x, y):
        mask = (abs(self.x - x) < 0.014) & (abs(self.y - y) < 0.025)
        self.paint(mask, (255, 192, 98), glyph="o")
        self.windows.append((x, y))

    def cabin(self, x, ground, width, height, near):
        d = abs(self.x - x) / width
        eaves = ground - height
        roof = eaves - (1 - d) * height * 0.55
        walls = (d < 0.85) & (self.y > eaves) & (self.y < ground)
        wood = ([110, 66, 61] + self.grain[..., None] * [30, 26, 20]) * (1 if near else 0.68)
        self.paint(walls, wood, 0.45 + self.grain * 0.28)
        under_roof = (d < 1) & (self.y >= roof)
        self.paint(under_roof & (self.y < eaves + self.step), (94, 109, 145), 0.50)
        self.paint(under_roof & (self.y < roof + self.step * 1.55), (219, 230, 249), 0.79)
        self.paint((abs(self.x - x) < 0.022) & walls & (self.y > ground - height * 0.37),
                   (50, 47, 66), glyph="|")
        self.window(x - width * 0.43, eaves + height * 0.42)
        self.window(x + width * 0.43, eaves + height * 0.42)

    def pine(self, x, base, height, width):
        u = (base - self.y) / height
        dx = abs(self.x - x)
        self.paint((dx < 0.014) & (u > -0.05) & (u < 0.42), (127, 91, 74), glyph="|")
        # Stacked boughs with snow resting on their upper edges.
        sunward = np.clip((x - self.x) / width + 0.45, 0, 1)
        color = (0.60 + sunward * 0.34 + self.grain * 0.19)[..., None] * [75, 167, 147]
        for bottom, top, spread in ((0.08, 0.58, 1), (0.31, 0.81, 0.78), (0.55, 1, 0.54)):
            bound = width * spread * np.clip((top - u) / (top - bottom), 0, 1)
            branch = (u > bottom) & (dx < bound)
            self.paint(branch, color, 0.5 + self.grain * 0.4)
            self.paint(branch & (dx > bound - self.step * 0.46), (167, 217, 215), 0.64)

    def build(self):
        self.ink = np.zeros((self.rows, self.cols, 3))
        self.letters = np.full((self.rows, self.cols), " ", dtype="<U1")
        x, y = self.x, self.y
        a = abs(x)
        self.windows = []
        stars = (self.grain > 0.979) & (y < 1.83)
        self.paint(stars, (62, 85, 114), glyph=".")
        self.paint(stars & (self.grain > 0.997), (143, 171, 206), glyph="+")
        # Brushed-brass feet, crown, and handle.
        foot = ((a / 0.86) ** 4 + ((y - 1.83) / 0.12) ** 4) < 1
        crown = ((a / 0.69) ** 4 + ((y - 0.34) / 0.116) ** 4) < 1
        handle = np.hypot(x, (y - 0.252) * 1.08)
        handle = (abs(handle - 0.158) < 0.025) & (y < 0.308)
        self.paint(handle, (172, 125, 66), glyph="=")
        self.brass_mask = foot | crown | handle
        brass = self.brass()
        self.paint(foot | crown, brass, 0.42 + self.grain * 0.42)
        self.paint(foot & (abs(y - 1.825 - 0.065 * (1 - (x / 0.86) ** 2)) < self.step * 0.50),
                   (240, 167, 83), glyph="=")
        self.paint(crown & (abs(y - 0.302 + 0.045 * (x / 0.69) ** 2) < self.step * 0.48),
                   (238, 173, 98), glyph="-")
        # Beveled glass: straight panes with shoulders and a narrower sill.
        self.edge = 0.80 - np.maximum(0.61 - y, 0) * 0.80 - np.maximum(y - 1.55, 0) * 0.56
        self.glass = (a < self.edge) & (y > 0.405) & (y < 1.74)
        moon = np.hypot(x + 0.36, y - 0.70)
        self.paint(self.glass & (moon < 0.144), (115, 157, 192), 0.17)
        self.paint(self.glass & (moon < 0.104), (214, 232, 247), 0.76 + self.grain * 0.16)
        self.paint(self.glass & (moon < 0.070) & (self.grain > 0.68), (173, 196, 225), 0.57)
        for offset, color, level in ((0, (76, 105, 152), 0.44), (0.13, (87, 128, 165), 0.56)):
            peak = 0.97 + offset + 0.095 * np.sin(x * 7 + offset * 10)
            peak += 0.059 * np.cos(x * 15 - offset * 18)
            shade = 0.63 + 0.33 * np.clip((1 + np.sin(x * 11 + y * 9 + offset * 20)) / 2, 0, 1)
            self.paint(self.glass & (y > peak), shade[..., None] * color, level + self.grain * 0.19)
            self.paint(self.glass & (y > peak) & (y < peak + 0.07),
                       (136, 165, 203), 0.46 + self.grain * 0.25)
        snow_depth = 1.49 + 0.076 * np.sin(x * 4.4 + 1) + 0.02 * np.sin(x * 12)
        snow = np.clip((y - snow_depth) / 0.29, 0, 1)
        snow_color = [213, 229, 254] - snow[..., None] * [119, 106, 65]
        self.paint(self.glass & (y >= snow_depth), snow_color, 0.76 - snow * 0.28 + self.grain * 0.18)
        self.pine(-0.55, 1.48, 0.44, 0.15)
        self.pine(0.56, 1.52, 0.43, 0.14)
        self.cabin(0.16, 1.43, 0.14, 0.19, False)
        self.cabin(-0.19, 1.56, 0.23, 0.25, True)
        self.pine(0.45, 1.67, 0.61, 0.20)
        scenery = self.letters != " "  # stars, brass and everything painted inside the glass
        rim = self.glass & ((self.edge - a < self.step * 1.18) | (y > 1.71))
        self.paint(rim, (116, 149, 188), glyph="/")
        self.paint(rim & (x > 0), (106, 151, 185), glyph="\\")
        self.paint(rim & (y > 0.62) & (y < 1.56), (143, 185, 214), glyph="|")
        self.paint(rim & (y > 1.71), (160, 146, 134), glyph="=")
        glint = self.glass & (self.edge - a > self.step * 1.3) & (self.edge - a < self.step * 2)
        self.paint(glint & (x < 0) & (y > 0.64) & (y < 0.96), (90, 143, 176), glyph=":")
        self.paint(glint & (x > 0) & (y > 1.16) & (y < 1.40), (84, 126, 153), glyph=":")
        self.base_ink, self.base_letters = self.ink, self.letters
        # Masks and glows that do not change over time.
        open_sky = self.glass & ~scenery
        self.aurora_sky = open_sky & (a < self.edge - self.step * 1.2)
        self.show_sky = open_sky & (a < self.edge - 0.07) & (y > 0.47)
        self.reflection = (self.edge - a < 0.08) & self.glass
        self.window_glows = [(wx, self.glow(wx, wy, 0.0033)) for wx, wy in self.windows]

    def brass(self):
        x, y = self.x, self.y
        luster = 0.31 + 0.27 * np.exp(-((x + 0.33) / 0.38) ** 2)
        luster += 0.19 * self.grain + 0.12 * np.sin(y * 139) ** 2
        return luster[..., None] * [243, 161, 78]

    def frame(self, t, show=False):
        self.ink, self.letters = self.base_ink.copy(), self.base_letters.copy()
        x, y = self.x, self.y
        aurora_y = 0.76 + 0.12 * np.sin(x * 4 - t * 0.53) + 0.06 * np.cos(x * 7 + t * 0.29)
        curtain = np.exp(-((y - aurora_y) / 0.105) ** 2)
        curtain *= (0.56 + 0.24 * np.sin(x * 43 + t * 0.4) + 0.18 * self.grain)
        curtain *= np.clip((x + 0.46) * 4, 0, 1)
        sky = self.aurora_sky & (curtain > 0.055)
        color = curtain[..., None] * np.array([76, 219, 185]) + [17, 32, 53]
        self.paint(sky, color, 0.05 + curtain * 0.36)
        for wx, glow in self.window_glows:
            flicker = 0.79 + 0.2 * np.sin(t * 2.1 + wx * 18)
            near = self.glass & (glow > 0.12) & (self.letters != " ")
            self.ink[near] += (glow * flicker)[near, None] * [106, 47, 5]
        # Snow with independent depths, velocities and horizontal drift.
        fx, fy, speed, phase, depth = self.flakes.T
        sx = (fx - 0.5) * 1.57 + 0.046 * np.sin(t * (0.7 + speed) + phase * 6)
        sy = 0.42 + (fy * 1.30 + t * (0.048 + speed * 0.115)) % 1.30
        row, col, keep = self.to_cell(sx, sy)
        depth = depth[keep]
        inside = abs(x[row, col]) < self.edge[row, col] - self.step
        row, col, depth = row[inside], col[inside], depth[inside]
        self.letters[row, col] = FLAKE_GLYPHS[(depth > 0.56).astype(int) + (depth > 0.9)]
        self.ink[row, col] = np.array([104, 139, 184]) + depth[:, None] * [138, 105, 66]
        if show:
            self.light_show(t)
        return self.letters, np.clip(self.ink, 0, 255).astype(np.uint8)

    def light_show(self, t):
        x, y = self.x, self.y
        # A slow base light keeps the glass and scenery legible between bursts.
        pulse = 0.5 + 0.5 * np.sin(t * 2.1)
        reflection = self.reflection
        sweep = np.exp(-((y - (0.5 + (t * 0.43 % 1.2))) / 0.17) ** 2)
        self.ink[reflection] += (sweep * (0.7 + 0.3 * pulse))[reflection, None] * [65, 130, 155]
        brass = self.brass_mask
        luster = np.exp(-((x - 0.78 * np.sin(t * 1.7) + y * 0.16) / 0.24) ** 2)
        self.ink[brass] += (0.22 + 0.78 * luster[brass, None]) * [110, 77, 24]

        # Woven aurora bands change hue along their crest and leave the foreground clear.
        sky = self.show_sky & (self.letters != "*")
        folds = (0.5 + 0.5 * np.sin(x * 67 + np.sin(x * 15 - t * 0.72) * 3)) ** 0.58
        for index, hue in enumerate(((74, 255, 196), (160, 122, 255), (88, 170, 255))):
            ridge = 0.70 + index * 0.07 + 0.115 * np.sin(x * 4.7 - t * 0.72 + index * 0.71)
            ridge += 0.045 * np.sin(x * 8.1 + t * 0.56 + index)
            distance = (y - ridge) / (0.027 + index * 0.009)
            veil = np.exp(-distance ** 2) * (0.48 + 0.52 * folds)
            veil += np.exp(-np.maximum(distance, 0) * 0.8) * (distance > 0) * 0.20 * folds
            veil *= np.clip((x + 0.22 - index * 0.09) / 0.36, 0, 1)
            visible = sky & (veil > 0.18)
            tinted = np.asarray(hue) * (0.38 + 0.62 * veil[..., None])
            self.ink[visible] = np.maximum(self.ink[visible], tinted[visible])
            bright = visible & (veil > 0.54)
            self.letters[visible & (self.letters == " ")] = "."
            self.letters[bright] = np.where(veil[bright] > 0.76, "+", ":")

        # Stagger firework blooms across the glass, including a multi-color finale.
        phase = t % 15
        for start, cx, cy, size, hue in (
            (0.7, -0.47, 0.81, 0.18, 0),
            (3.1, 0.41, 0.68, 0.22, 1),
            (5.9, -0.21, 0.87, 0.24, 2),
            (8.4, 0.42, 0.79, 0.25, 0),
            (10.7, -0.39, 0.69, 0.22, 1),
            (11.4, 0.48, 0.72, 0.25, 2),
            (12.0, 0.02, 0.91, 0.30, 0),
            (13.2, -0.43, 0.83, 0.23, 2),
            (13.4, 0.36, 0.63, 0.23, 1),
        ):
            age = phase - start
            if 0 <= age < 1.85:
                self.bloom(age, cx, cy, size, hue)

    def bloom(self, age, cx, cy, size, hue):
        color = np.asarray(FLASH_PALETTES[hue])
        progress = age / 1.85
        decay = (1 - progress) ** 0.8
        glow = self.glow(cx, cy, 0.023)
        lit = self.glass & (glow > 0.10) & (self.letters != " ")
        self.ink[lit] += glow[lit, None] * color * (0.7 * np.exp(-age * 4))
        rays = np.arange(24)
        theta = rays * (2 * np.pi / len(rays)) + hue * 0.3
        velocity = 0.77 + 0.23 * np.sin(rays * 7.1 + hue) ** 2
        for tail, glyph, light in ((0.15, ".", 0.47), (0.075, "+", 0.78), (0, "*", 1.18)):
            u = max(0, progress - tail)
            radius = size * (1 - np.exp(-u * 4.5)) * velocity
            sx = cx + radius * np.cos(theta)
            sy = cy + radius * np.sin(theta) + 0.10 * u ** 2
            rows, cols, _ = self.to_cell(sx, sy)
            self.letters[rows, cols] = glyph
            self.ink[rows, cols] = color * (light * decay)


def to_ansi(letters, colors):
    lines = []
    for glyph_row, color_row in zip(letters.tolist(), colors.tolist()):
        cells = (
            " " if ch == " " else f"\x1b[38;2;{r};{g};{b}m{ch}"
            for ch, (r, g, b) in zip(glyph_row, color_row)
        )
        lines.append("".join(cells))
    return "\r\n".join(lines) + "\x1b[0m"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=0, help="0 runs until interrupted")
    parser.add_argument("--show", action="store_true", help="add a 15-second looping light show")
    args = parser.parse_args()
    if args.frames < 0:
        parser.error("--frames must be nonnegative")
    cols, rows = shutil.get_terminal_size((112, 63))
    cols = max(1, cols - 1)
    rows = max(1, min(rows - 2, int(cols / 1.65)))
    lantern = Lantern(cols, rows)
    sys.stdout.write("\x1b[?25l\x1b[2J")
    start = time.perf_counter()
    frame = 0
    try:
        while not args.frames or frame < args.frames:
            t = frame / FPS
            letters, rgb = lantern.frame(t, show=args.show)
            footer = f" WINTER LANTERN  /  {cols * rows:,} CELLS  /  {t:05.2f}s "
            sys.stdout.write("\x1b[?2026h\x1b[H" + to_ansi(letters, rgb) + "\r\n"
                             + footer[:cols] + "\x1b[?2026l")
            sys.stdout.flush()
            frame += 1
            time.sleep(max(0, start + frame / FPS - time.perf_counter()))
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\x1b[0m\x1b[?25h\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
