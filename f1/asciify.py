"""Turns a rendered picture into text characters: for each cell, the character
whose shape best matches the picture there, in the picture's colour, over a
faint haze of the picture itself, with a soft glow round bright characters."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf"
# letters make busy noise; keep symbols, digits and a few round or straight letters
CHARS = " .,:;'`-_~^=+*<>/\\|()[]v#%@oO0"


def atlas(cw, ch, chars=CHARS):
    """Coverage masks (0..1) of each character in a cw x ch cell."""
    size = ch
    font = ImageFont.truetype(FONT, size)
    # shrink the font until the widest character fits the cell
    while True:
        bbox = font.getbbox("M")
        if font.getlength("M") <= cw + 0.01 and size * 1.0 <= ch * 1.25:
            break
        size -= 0.25
        font = ImageFont.truetype(FONT, size)
    asc, desc = font.getmetrics()
    top = (ch - (asc + desc)) / 2
    masks = []
    uniq = []
    for c in chars:
        if c in uniq:
            continue
        uniq.append(c)
        # draw 4x bigger and box-filter down for clean antialiasing
        S = 4
        big = Image.new("L", (cw * S, ch * S), 0)
        fb = ImageFont.truetype(FONT, size * S)
        d = ImageDraw.Draw(big)
        w = fb.getlength(c)
        d.text(((cw * S - w) / 2, top * S), c, font=fb, fill=255)
        m = np.asarray(big, np.float32).reshape(ch, S, cw, S).mean(axis=(1, 3)) / 255.0
        masks.append(m)
    return uniq, np.stack(masks)


def blur_small(m):
    """A 3x3 blur, zero outside the cell."""
    p = np.pad(m, 1)
    k = np.array([0.25, 0.5, 0.25], np.float32)
    h = p[:, :-2] * k[0] + p[:, 1:-1] * k[1] + p[:, 2:] * k[2]
    return h[:-2] * k[0] + h[1:-1] * k[1] + h[2:] * k[2]


def blur_small_cells(lum, rows, cols, ch, cw):
    """The same blur on every cell of a picture, each cell on its own."""
    c = lum.reshape(rows, ch, cols, cw).transpose(0, 2, 1, 3)
    p = np.pad(c, ((0, 0), (0, 0), (1, 1), (1, 1)))
    k = (0.25, 0.5, 0.25)
    h = p[..., :-2] * k[0] + p[..., 1:-1] * k[1] + p[..., 2:] * k[2]
    v = h[:, :, :-2] * k[0] + h[:, :, 1:-1] * k[1] + h[:, :, 2:] * k[2]
    return v.reshape(rows * cols, -1)


def blur(img, r):
    """Separable box blur, three passes (close to a gaussian)."""
    out = img.astype(np.float32)
    for _ in range(3):
        for ax in (0, 1):
            n = out.shape[ax]
            c = np.cumsum(np.pad(out, [(r + 1, r) if a == ax else (0, 0) for a in range(out.ndim)], mode="edge"), axis=ax)
            hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=ax)
            lo = np.take(c, np.arange(0, n), axis=ax)
            out = (hi - lo) / (2 * r + 1)
    return out


class Asciifier:
    def __init__(self, W, H, cw, ch, haze=0.16, glow=0.35, max_cover=0.30, ink_weight=4.0, edge=0.25, dark=0.04, local=1.5, sat=1.6, ramp=" .:-=+*o%#@"):
        self.max_cover = max_cover
        self.ink_weight = ink_weight
        self.edge = edge
        self.local = local
        self.sat = sat
        self.levels = None
        self.levels_rate = 0.1
        self.dark = dark
        # a fixed scatter of small offsets per cell (no pattern for the eye to find)
        self.noise = np.random.default_rng(5).random((H // ch) * (W // cw))
        self.cw, self.ch = cw, ch
        self.cols, self.rows = W // cw, H // ch
        self.W, self.H = self.cols * cw, self.rows * ch
        self.chars, self.masks = atlas(cw, ch, CHARS + ramp)
        self.ramp = np.array([self.chars.index(c) for c in ramp])
        G = len(self.chars)
        self.M = self.masks.reshape(G, -1)                 # G x P
        self.cover = self.M.mean(1)
        # shapes compared slightly blurred, as the eye sees them from a distance
        self.Mb = np.stack([blur_small(mk) for mk in self.masks]).reshape(G, -1)
        self.Mbn = (self.Mb ** 2).sum(1)
        self.haze = haze
        self.glow = glow

    def __call__(self, img):
        """img: H x W x 3 display-space floats 0..1. Returns the text picture and the characters."""
        cw, ch, cols, rows = self.cw, self.ch, self.cols, self.rows
        img = img[: self.H, : self.W]
        lum = img @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        if self.local > 0:
            base = blur(lum[:, :, None], self.cw * 4)[:, :, 0]
            lum = np.clip(lum + self.local * (lum - base), 0, 1)
        # cells as rows of pixels
        L = lum.reshape(rows, ch, cols, cw).transpose(0, 2, 1, 3).reshape(rows * cols, -1)
        Lb = blur_small_cells(lum, rows, cols, ch, cw)
        Ci = img.reshape(rows, ch, cols, cw, 3).transpose(0, 2, 1, 3, 4).reshape(rows * cols, -1, 3)
        # stretch the tones of the frame to the full range of characters
        # (levels: from the darkest few percent to the brightest), held steady over time
        lo, hi = np.percentile(L.mean(1), [3, 99.5])
        if self.levels is None:
            self.levels = np.array([lo, hi])
        else:
            self.levels += (np.array([lo, hi]) - self.levels) * self.levels_rate
        lo, hi = self.levels
        L = np.clip((L - lo) / max(hi - lo, 0.05), 0, 1)
        Lb = np.clip((Lb - lo) / max(hi - lo, 0.05), 0, 1)
        m = L.mean(1)
        mx = L.max(1)
        # how bright the character is drawn: bright enough that its ink can carry the cell
        # brightness carried two ways, as in hand-made ASCII art: by how much
        # ink the character has (cover) and by how bright it is drawn (b)
        cover = self.max_cover * np.power(np.clip(m, 0, 1), 0.9)
        b = np.clip(0.25 + 0.75 * np.sqrt(np.clip(m, 0, 1)), 0, 1)
        P = Lb * (cover / np.maximum(m, 1e-4))[:, None]    # the ink pattern wanted, blurred
        # shape: |P - Mb|^2 = |P|^2 - 2 <P,Mb> + |Mb|^2 ; amount of ink: (cover_g - cover)^2
        n = P.shape[1]
        err = (-2 * (P @ self.Mb.T) + self.Mbn[None, :]
               + self.ink_weight * n * (self.cover[None, :] - cover[:, None]) ** 2)
        g = err.argmin(1)
        # where the cell is smooth (most of the smoke, the sky), a fixed ramp of
        # characters by amount of ink reads better than shapes picked from noise;
        # a little ordered dither breaks up the bands
        contrast = L.std(1) / (m + 0.03)
        level = cover / self.max_cover * (len(self.ramp) - 1) + (self.noise - 0.5) * 0.8
        ri = np.clip(np.round(level), 0, len(self.ramp) - 1).astype(np.int64)
        smooth = contrast < self.edge
        g = np.where(smooth, self.ramp[ri], g)
        g[m < self.dark] = 0  # dark: nothing
        # colour: the cell's own, at brightness b
        wsum = L.sum(1, keepdims=True) + 1e-6
        col = (Ci * L[:, :, None]).sum(1) / wsum
        # hue carries what the eye needs to tell a navy car from white smoke:
        # push the colour away from grey, then draw it with its brightest channel at b
        grey = col.mean(1, keepdims=True)
        col = np.clip(grey + (col - grey) * self.sat, 0, None)
        peak = col.max(1, keepdims=True)
        col = col / np.maximum(peak, 1e-4) * b[:, None]
        ink = self.masks[g]                                # N x ch x cw
        fg = ink[:, :, :, None] * col[:, None, None, :]
        fg = fg.reshape(rows, cols, ch, cw, 3).transpose(0, 2, 1, 3, 4).reshape(self.H, self.W, 3)
        a = ink.reshape(rows, cols, ch, cw).transpose(0, 2, 1, 3).reshape(self.H, self.W)[:, :, None]
        bg = blur(img, max(cw, 3)) * self.haze
        out = bg * (1 - a) + fg
        if self.glow > 0:
            out = out + blur(fg, cw) * self.glow
        text = np.array(self.chars)[g].reshape(rows, cols)
        return np.clip(out, 0, 1), text
