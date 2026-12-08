"""Turns a rendered picture into text characters: for each cell, the character
whose shape best matches the picture there, in the picture's colour, over a
faint haze of the picture itself, with a soft glow round bright characters."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf"
# letters make busy noise; keep symbols, digits and a few round or straight letters
CHARS = " .,:;'`-_~^=+*<>/\\|()[]v#%@oO0"


def atlas(cw, ch, chars=CHARS, fill=None):
    """Coverage masks (0..1) of each character in a cw x ch cell.
    fill: draw each character over the whole cell (one line of the font
    stretched to the cell), so the characters are as big as the cell allows
    and the rows sit tight; otherwise the font is fitted to the cell width."""
    import os
    if fill is None:
        fill = os.environ.get("ASCII_FILL", "0") == "1"
    if fill:
        S = 4
        fb = ImageFont.truetype(FONT, 48 * S)
        asc_, desc_ = fb.getmetrics()
        adv = fb.getlength("M")
        # the band from cap top to the bottom of brackets, which is where the ink of these characters lives
        top_ = fb.getbbox("|")[1]
        bot_ = fb.getbbox("|")[3]
        uniq, masks = [], []
        for c in chars:
            if c in uniq:
                continue
            uniq.append(c)
            big = Image.new("L", (int(adv), int(bot_ - top_)), 0)
            d = ImageDraw.Draw(big)
            d.text(((adv - fb.getlength(c)) / 2, -top_), c, font=fb, fill=255)
            sm = big.resize((cw * 4, ch * 4), Image.BOX).resize((cw, ch), Image.BOX)
            masks.append(np.asarray(sm, np.float32) / 255.0)
        return uniq, np.stack(masks)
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


OUTLINE = "_-=/\\|()[]<>^v.,'`:;#%@o"


def _blur_batch(p):
    """blur_small on a stack of cells."""
    q = np.pad(p, ((0, 0), (1, 1), (1, 1)))
    k = (0.25, 0.5, 0.25)
    h = q[:, :, :-2] * k[0] + q[:, :, 1:-1] * k[1] + q[:, :, 2:] * k[2]
    return h[:, :-2] * k[0] + h[:, 1:-1] * k[1] + h[:, 2:] * k[2]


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
    """Separable box blur, three passes (close to a gaussian). Wide blurs are
    done on a smaller copy of the picture and scaled back up (the same result
    to the eye, many times faster)."""
    img = np.asarray(img, np.float32)
    f = 1
    while r // (f * 2) >= 2 and img.shape[0] % (f * 2) == 0 and img.shape[1] % (f * 2) == 0:
        f *= 2
    if f > 1:
        H, W = img.shape[:2]
        small = img.reshape(H // f, f, W // f, f, *img.shape[2:]).mean((1, 3))
        b = _box3(small, max(r // f, 1))
        return _upscale(b, f)
    return _box3(img, r)


def _upscale(x, f):
    """Bilinear upscale by a whole factor f (pixel centres kept aligned)."""
    H, W = x.shape[:2]
    def axis(n):
        c = (np.arange(n * f) + 0.5) / f - 0.5
        i0 = np.clip(np.floor(c).astype(np.int64), 0, n - 1)
        i1 = np.clip(i0 + 1, 0, n - 1)
        w = np.clip(c - np.floor(c), 0, 1).astype(np.float32)
        w = np.where(c < 0, 0, w)
        return i0, i1, w
    y0, y1, wy = axis(H)
    x0, x1, wx = axis(W)
    sh = (-1,) + (1,) * (x.ndim - 1)
    rows = x[y0] * (1 - wy.reshape(sh)) + x[y1] * wy.reshape(sh)
    sh2 = (1, -1) + (1,) * (x.ndim - 2)
    return (rows[:, x0] * (1 - wx.reshape(sh2)) + rows[:, x1] * wx.reshape(sh2)).astype(np.float32)


def _box3(img, r):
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
    def __init__(self, W, H, cw, ch, haze=0.16, glow=0.35, max_cover=0.30, ink_weight=4.0, edge=0.25, dark=0.04, local=2.0, sat=1.6, ramp=" .:-=+*o%#@"):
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
        self.chars, self.masks = atlas(cw, ch, CHARS + ramp + OUTLINE)
        self.ramp = np.array([self.chars.index(c) for c in ramp])
        G = len(self.chars)
        self.M = self.masks.reshape(G, -1)                 # G x P
        self.cover = self.M.mean(1)
        # shapes compared slightly blurred, as the eye sees them from a distance
        self.Mb = np.stack([blur_small(mk) for mk in self.masks]).reshape(G, -1)
        self.Mbn = (self.Mb ** 2).sum(1)
        # characters for outlines
        self.outline = np.array([self.chars.index(c) for c in OUTLINE])
        self.Mb_out = self.Mb[self.outline]
        self.Mbn_out = self.Mbn[self.outline]
        # thin characters only, for the car's lines
        self.line_chars = np.array([self.chars.index(c) for c in "_-=/\\|()[]<>^v.,'`:;"])
        self.Mb_line = self.Mb[self.line_chars]
        self.Mbn_line = self.Mbn[self.line_chars]
        self.haze = haze
        self.glow = glow

    def cells(self, x):
        """H x W (x C) picture -> (cells, pixels per cell (, C))."""
        rows, cols, ch, cw = self.rows, self.cols, self.ch, self.cw
        x = x[: self.H, : self.W]
        if x.ndim == 2:
            return x.reshape(rows, ch, cols, cw).transpose(0, 2, 1, 3).reshape(rows * cols, -1)
        return x.reshape(rows, ch, cols, cw, -1).transpose(0, 2, 1, 3, 4).reshape(rows * cols, ch * cw, -1)

    @staticmethod
    def car_edges(mask, mat, depth, carlum):
        """Line drawing of the car, per pixel: its outline, the borders between
        materials (tyre and body, red and navy), jumps in depth (a wheel in front
        of the body) and sharp changes in its shading."""
        E = np.zeros(mask.shape, bool)
        for ax in (0, 1):
            def nb(x):
                return np.roll(x, -1, ax)
            m2 = nb(mask)
            sil = mask != m2
            both_ = mask & m2
            matb = both_ & (mat != nb(mat))
            dep = both_ & (np.abs(depth - nb(depth)) > 0.25)
            lum = both_ & (np.abs(carlum - nb(carlum)) > 0.3)
            e = sil | matb | dep | lum
            # mark the pixel on the car side (or the nearer one)
            E |= e & mask
            E |= np.roll(e & ~mask | (e & (nb(depth) < depth)), 1, ax) & mask
        return E

    def car_cells(self, g, col, car, mask, trans, mat=None, depth=None):
        """The car drawn as its own layer, as line art: its outline and the
        borders of its parts in outline characters, its panels filled lightly
        by their own shading, in its own colours made bright enough to read;
        a dark ring round it cuts it out of the smoke behind; smoke in front
        still covers it. Returns characters, colours and haze per cell."""
        rows, cols = self.rows, self.cols
        haze_k = np.ones(rows * cols, np.float32)
        Mc_all = self.cells(mask.astype(np.float32))
        cov = Mc_all.mean(1)
        on = cov >= 0.2
        cell_bg = np.zeros((rows * cols, 3), np.float32)
        if not on.any():
            return g, col, haze_k, cell_bg
        if mat is None:
            mat = mask.astype(np.int32)
        if depth is None:
            depth = np.zeros(mask.shape, np.float32)
        carlum = car @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        # outlines from the car's geometry only (silhouette, parts, depth steps):
        # edges inside the paint (lettering, logos) make noise at this size
        E = self.car_edges(mask, mat, depth, np.zeros_like(carlum)).astype(np.float32)
        T_all = self.cells(trans).mean(1)
        Tq_all = np.clip((T_all - 0.12) / 0.5, 0, 1) * (cov > 0)
        # the ring: cells next to the car (not on it) are darkened, as much as the car shows there
        grid = (Tq_all * (cov > 0.05)).reshape(rows, cols)
        dil = grid.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                dil = np.maximum(dil, np.roll(np.roll(grid, dy, 0), dx, 1))
        ring = (dil.reshape(-1) > 0) & ~on
        k = 1 - 0.7 * dil.reshape(-1)[ring]
        col = col.copy()
        g = g.copy()
        col[ring] *= k[:, None]
        haze_k[ring] = k
        idx = np.nonzero(on)[0]
        Mc = Mc_all[on]
        Ec = self.cells(E)[on]
        Cc = self.cells(car)[on]
        Lc = Cc @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        w = Mc.sum(1, keepdims=True) + 1e-6
        lc = (Lc * Mc).sum(1) / w[:, 0]
        cc = (Cc * Mc[:, :, None]).sum(1) / w
        lo, hi = np.percentile(lc, [5, 97]) if len(lc) > 10 else (0.0, 1.0)
        ln = np.clip((lc - lo) / max(hi - lo, 0.03), 0, 1)
        # panels: a light fill by shading, so the lines stand out
        fill = " .:-=+*o%#"
        fi = np.array([self.chars.index(c) for c in fill])
        lev = np.clip(np.round(3 + ln * (len(fill) - 4) + (self.noise[idx] - 0.5) * 0.6), 2, len(fill) - 1)
        gi = fi[lev.astype(np.int64)]
        # lines: the outline character that best fits the edge pixels in the cell
        ep = Ec.sum(1)
        line = ep >= max(2, 0.06 * Ec.shape[1])
        if line.any():
            P = Ec[line] * 0.9
            Pb = _blur_batch(P.reshape(-1, self.ch, self.cw)).reshape(len(P), -1)
            err = -2 * (Pb @ self.Mb_line.T) + self.Mbn_line[None, :]
            gi[line] = self.line_chars[err.argmin(1)]
        # colour: the car's hue, pushed from grey and lifted toward white, bright on the lines
        grey = cc.mean(1, keepdims=True)
        sat = np.clip(grey + (cc - grey) * 2.0, 0, None)
        hue = sat / np.maximum(sat.max(1, keepdims=True), 1e-4)
        lum_h = hue @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        lift = np.clip(0.55 - lum_h, 0, 0.35)[:, None]
        hue = hue * (1 - lift) + lift * np.array([0.55, 0.7, 1.0], np.float32)
        b = np.where(line, 0.95 + 0.05 * ln, 0.6 + 0.4 * ln)
        # behind the characters, the panel's own colour, dim: the car reads as a solid thing
        sat_hue = sat / np.maximum(sat.max(1, keepdims=True), 1e-4)
        bgc = sat_hue * (0.16 + 0.34 * ln)[:, None]
        cc = hue * b[:, None]
        mt = self.cells(mat.astype(np.float32))[on]
        mo = np.round(np.where(Mc > 0.5, mt, 0)).astype(np.int64)
        counts = np.stack([(mo == k_).sum(1) for k_ in range(16)], 1)
        counts[:, 0] = 0
        mm = counts.argmax(1)
        from carmesh import TYRE, RIM, INLET, VISOR, DARK, CARBON, HELMET
        dark = np.isin(mm, (TYRE, CARBON, DARK))
        grey_c = np.array([0.62, 0.62, 0.68], np.float32)
        cc[dark] = grey_c * np.where(line[dark], 0.85, 0.35 + 0.3 * ln[dark])[:, None]
        bgc[dark] = np.array([0.03, 0.03, 0.035], np.float32) * (1 + ln[dark])[:, None]
        redring = (mm == TYRE) & (hue[:, 0] > 0.9) & (hue[:, 1] < 0.5)
        cc[redring] = np.array([1.0, 0.15, 0.12], np.float32)
        rim = mm == RIM
        cc[rim] = grey_c * (0.45 + 0.55 * ln[rim])[:, None]
        bgc[rim] = np.array([0.06, 0.06, 0.07], np.float32) * (0.5 + ln[rim])[:, None]
        hole = np.isin(mm, (INLET, VISOR)) & ~line
        gi[hole] = 0
        bgc[hole] = 0
        hel = mm == HELMET
        cc[hel] = np.array([0.95, 0.95, 1.0], np.float32) * (0.55 + 0.45 * ln[hel])[:, None]
        bgc[hel] = np.array([0.25, 0.25, 0.28], np.float32) * (0.5 + 0.5 * ln[hel])[:, None]
        # through the smoke: the smoke's colour over it, and the smoke's character where it is thick
        Tq = Tq_all[on]
        newcol = cc * Tq[:, None] + col[idx] * (1 - Tq[:, None])
        show = Tq > 0.3
        g[idx[show]] = gi[show]
        col[idx] = np.where(show[:, None], newcol, col[idx])
        haze_k[idx] = 1 - 0.85 * Tq
        # where the car shows, its panel colour behind the character (partly covered cells less)
        cell_bg[idx] = bgc * (Tq * np.clip(cov[on] / 0.6, 0, 1) * show)[:, None]
        return g, col, haze_k, cell_bg

    def __call__(self, img, car=None, mask=None, trans=None, mat=None, depth=None):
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
        lo, hi = np.percentile(L.mean(1), [3, 98.5])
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
        cover = self.max_cover * np.power(np.clip(m, 0, 1), 0.75)
        b = np.clip(np.clip(m, 0, 1) ** 0.45, 0, 1)   # ink x brightness ~ proportional to the picture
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
        haze_k = None
        cell_bg = None
        if car is not None:
            g, col, haze_k, cell_bg = self.car_cells(g, col, car, mask, trans, mat, depth)
        ink = self.masks[g]                                # N x ch x cw
        fg = ink[:, :, :, None] * col[:, None, None, :]
        fg = fg.reshape(rows, cols, ch, cw, 3).transpose(0, 2, 1, 3, 4).reshape(self.H, self.W, 3)
        a = ink.reshape(rows, cols, ch, cw).transpose(0, 2, 1, 3).reshape(self.H, self.W)[:, :, None]
        bg = blur(img, max(cw, 3)) * self.haze
        if haze_k is not None:
            hk = np.repeat(np.repeat(haze_k.reshape(rows, cols), ch, 0), cw, 1)[:, :, None]
            bg = bg * hk
            bg = bg + np.repeat(np.repeat(cell_bg.reshape(rows, cols, 3), ch, 0), cw, 1)
        out = bg * (1 - a) + fg
        if self.glow > 0:
            out = out + blur(fg, cw) * self.glow
        text = np.array(self.chars)[g].reshape(rows, cols)
        return np.clip(out, 0, 1), text
