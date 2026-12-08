"""Everything behind the track: the barrier, the grandstand with its little
lights, the floodlight towers, the white tent tower, the night sky, and the
fireworks over it all.

All of it is a function of the loop time only (no state carried from frame
to frame), so it repeats exactly every `loop` seconds.
"""
import math

import numpy as np
from numba import njit, prange

from asciify import blur

RED = np.array([1.0, 0.10, 0.05], np.float32)
GOLD = np.array([1.0, 0.55, 0.18], np.float32)
WHITE = np.array([1.0, 0.85, 0.75], np.float32)


# ---------------------------------------------------------------- drawing sparks

@njit(fastmath=True)
def _splat(buf, x, y, r, g, b, rad):
    H, W = buf.shape[0], buf.shape[1]
    R = int(rad * 2.5) + 1
    xi, yi = int(x), int(y)
    inv = 1.0 / (rad * rad)
    for yy in range(max(yi - R, 0), min(yi + R + 1, H)):
        for xx in range(max(xi - R, 0), min(xi + R + 1, W)):
            d2 = (xx + 0.5 - x) ** 2 + (yy + 0.5 - y) ** 2
            k = math.exp(-d2 * inv)
            if k > 0.01:
                buf[yy, xx, 0] += r * k
                buf[yy, xx, 1] += g * k
                buf[yy, xx, 2] += b * k


@njit(fastmath=True)
def draw_trails(buf, P, I, C, rad):
    """P: (n, m, 2) screen points along each spark's trail, head first;
    I: (n, m) brightness at each; C: (n, 3) colour. Lines are splatted
    every half pixel, fading from the head back."""
    H, W = buf.shape[0], buf.shape[1]
    n, m = P.shape[0], P.shape[1]
    for s in range(n):
        for j in range(m - 1):
            x0, y0 = P[s, j, 0], P[s, j, 1]
            x1, y1 = P[s, j + 1, 0], P[s, j + 1, 1]
            i0, i1 = I[s, j], I[s, j + 1]
            if i0 <= 0.002 and i1 <= 0.002:
                continue
            if (x0 < -20 and x1 < -20) or (y0 < -20 and y1 < -20) or (x0 > W + 20 and x1 > W + 20) or (y0 > H + 20 and y1 > H + 20):
                continue
            L = math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)
            steps = max(int(L / 0.6), 1)
            # brightness per unit length stays the same however fast the spark moves
            per = min(1.0, 0.6 / max(L / steps, 1e-3)) * 0.6
            for k in range(steps):
                f = (k + 0.5) / steps
                inten = (i0 * (1 - f) + i1 * f) * per
                _splat(buf, x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, C[s, 0] * inten, C[s, 1] * inten,
                       C[s, 2] * inten, rad)


@njit(fastmath=True)
def draw_points(buf, P, C, rad):
    """Single round sparks: P (k, 2) screen points, C (k, 3) colour times brightness."""
    for s in range(P.shape[0]):
        if C[s, 0] + C[s, 1] + C[s, 2] <= 0.003:
            continue
        _splat(buf, P[s, 0], P[s, 1], C[s, 0], C[s, 1], C[s, 2], rad)


# ---------------------------------------------------------------- the fireworks

class Fireworks:
    def __init__(self, loop, seed=11):
        rng = np.random.default_rng(seed)
        self.loop = loop
        bursts = []
        t = 0.6
        while t < loop - 0.5:
            # mostly single shells, sometimes a volley of two or three together
            k = rng.choice([1, 1, 2, 3], p=[0.45, 0.2, 0.25, 0.1])
            for j in range(k):
                kind = rng.choice([0, 0, 0, 1, 2], p=[0.5, 0.15, 0.1, 0.15, 0.1])
                col = [RED, RED, RED, GOLD, WHITE][rng.integers(0, 5)] if kind else RED
                bursts.append(dict(
                    t0=t + j * rng.uniform(0.15, 0.5),
                    c=np.array([rng.uniform(-70, 70), rng.uniform(38, 60), rng.uniform(-200, -140)], np.float32),
                    R=rng.uniform(36, 56),
                    n=int(rng.integers(260, 380)),
                    col=col,
                    seed=int(rng.integers(1 << 30)),
                ))
            t += rng.uniform(1.6, 3.4)
        self.bursts = bursts
        # sparks of each burst: directions on a sphere, a little scatter in speed
        for b in bursts:
            r = np.random.default_rng(b["seed"])
            n = b["n"]
            # evenly spread directions (golden spiral) with a little jitter
            i = np.arange(n) + 0.5
            phi = np.arccos(1 - 2 * i / n)
            th = math.pi * (1 + 5 ** 0.5) * i
            d = np.stack([np.cos(th) * np.sin(phi), np.cos(phi), np.sin(th) * np.sin(phi)], 1)
            d += r.normal(0, 0.06, d.shape)
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            b["dir"] = d.astype(np.float32)
            b["speed"] = r.uniform(0.85, 1.1, n).astype(np.float32)
            b["life"] = r.uniform(2.2, 3.2, n).astype(np.float32)
            b["phase"] = r.uniform(0, 6.28, n).astype(np.float32)
            b["crackle"] = r.random(n) < 0.4
        self.life = 3.4
        self.rise = 1.6

    K = 1.9       # air drag, 1/s
    G = 9.8

    def positions(self, b, tau):
        """Spark positions at tau seconds after the burst (any shape of tau)."""
        k, g = self.K, self.G
        tau = np.maximum(tau, 0)
        v0 = b["R"] * k * b["speed"]
        s = (1 - np.exp(-k * tau)) / k
        drop = (g / k) * (tau - s)
        p = b["c"] + b["dir"][:, None, :] * (v0[:, None] * s)[..., None]
        p[..., 1] -= drop
        return p

    def active(self, t):
        """(burst, tau) for bursts burning or rising at loop time t (wrapping round the loop)."""
        out = []
        for b in self.bursts:
            tau = (t - b["t0"]) % self.loop
            if tau > self.loop - self.rise:
                tau -= self.loop
            if -self.rise <= tau <= self.life:
                out.append((b, tau))
        return out

    def flash(self, b, tau):
        """How brightly a burst lights its surroundings."""
        if tau < 0:
            return 0.0
        return math.exp(-tau / 0.9) * 1.4 + 0.25 * max(0.0, 1 - tau / self.life)

    def glow(self, t):
        g = np.zeros(3, np.float32)
        for b, tau in self.active(t):
            g += b["col"] * self.flash(b, tau) * (b["R"] / 36.0) ** 2
        return g

    def draw(self, cam, W, H, t):
        """The fireworks alone, HDR, at W x H."""
        buf = np.zeros((H, W, 3), np.float32)
        haze = np.zeros((H, W, 3), np.float32)
        s = W / cam.W
        f = cam.focal * s
        scale = W / 1920

        def proj(p):
            d = p - cam.pos
            z = d @ cam.fwd
            x = W / 2 + (d @ cam.right) * f / z
            y = H / 2 - (d @ cam.up) * f / z
            return np.stack([x, y], -1).astype(np.float32)

        for b, tau in self.active(t):
            if tau < 0:
                # the shell going up: a thin gold streak
                u = 1 + tau / self.rise
                top = b["c"] + np.array([0, -(1 - u) ** 2 * 40, 0], np.float32)
                pts = np.stack([top - np.array([0, 6 * j, 0], np.float32) for j in range(5)])
                P = proj(pts)[None]
                I = np.array([[1.0, 0.7, 0.45, 0.25, 0.1]], np.float32) * 2.0
                draw_trails(buf, P, I, GOLD[None].astype(np.float32), 1.0 * scale)
                continue
            # each star: a short bright head, and behind it a wake of glitter,
            # tiny points it shed along its path that twinkle on and off and
            # die away. That reads as grain rather than long streaks.
            n = b["n"]
            life = b["life"][:, None]
            hot = math.exp(-tau / 0.25)
            C0 = (b["col"] * (1 - hot) + np.array([1, 0.9, 0.8], np.float32) * hot).astype(np.float32)
            back = np.array([0.0, 0.025, 0.05], np.float32)
            taus = tau - back
            pos = self.positions(b, taus[None, :].repeat(n, 0))
            P = proj(pos.reshape(-1, 3)).reshape(n, len(back), 2)
            age = taus[None, :]
            on = (age > 0) & (age < life)
            fade = np.clip(1 - (age / life) ** 3, 0, 1)
            fl = 0.5 + 0.5 * np.sin(age * 37 + b["phase"][:, None])
            late = np.clip((age / life - 0.6) / 0.4, 0, 1)
            fade = np.where(b["crackle"][:, None], fade * (1 - late + late * (fl > 0.6)), fade)
            I = (on * fade * np.exp(-back / 0.04)[None, :] * 6.0).astype(np.float32)
            draw_trails(buf, P, I, C0[None].repeat(n, 0), 0.9 * scale)
            # glitter: shed every 1/30 s, falls a little, lives ~0.6 s
            m = 22
            gb = (np.arange(1, m + 1, dtype=np.float32) * (1 / 30.0))
            rel = tau - gb                                   # when each bit was shed
            gpos = self.positions(b, np.maximum(rel, 0)[None, :].repeat(n, 0))   # n x m x 3
            gpos[..., 1] -= 0.5 * 4.0 * gb[None, :] ** 2     # slow fall after shedding
            alive = (rel[None, :] > 0.04) & (rel[None, :] < life)
            sid = np.arange(n, dtype=np.int64)[:, None] * 7919 + np.round(rel * 30).astype(np.int64)[None, :] * 104729
            frame = int(math.floor(t * 30.0))
            hsh = ((sid + frame * 2654435761) * 2246822519) & 0xFFFFFF
            tw = (hsh / float(0xFFFFFF))
            twinkle = np.where(tw > 0.55, (tw - 0.55) / 0.45, 0.0) ** 0.7
            gfade = np.exp(-gb / 0.32)[None, :] * np.clip(1 - (rel[None, :] / life) ** 2, 0, 1)
            gi = (alive * twinkle * gfade * 5.0).astype(np.float32)
            gc = (gi[..., None] * C0[None, None, :]).reshape(-1, 3).astype(np.float32)
            gp = proj(gpos.reshape(-1, 3)).astype(np.float32)
            draw_points(buf, gp, gc, 0.75 * scale)
            # the glow of the burst on the sky (smoke and haze up there lit by it)
            c = proj(b["c"][None])[0]
            Rs = b["R"] * f / float((b["c"] - cam.pos) @ cam.fwd)
            x0, x1 = int(max(c[0] - 3.5 * Rs, 0)), int(min(c[0] + 3.5 * Rs, W))
            y0, y1 = int(max(c[1] - 3.5 * Rs, 0)), int(min(c[1] + 3.5 * Rs, H))
            if x1 > x0 and y1 > y0:
                yy, xx = np.mgrid[y0:y1, x0:x1]
                d2 = ((xx - c[0]) ** 2 + (yy - c[1]) ** 2) / (1.2 * Rs) ** 2
                hz = np.maximum(np.exp(-d2) - math.exp(-(3.5 / 1.2) ** 2), 0)
                haze[y0:y1, x0:x1] += (hz * 0.035 * self.flash(b, tau))[..., None] * b["col"]
        bloom = blur(buf, max(int(6 * scale), 2))
        return buf + bloom * 0.8 + haze


# ---------------------------------------------------------------- the stadium

def _hash2(a, b):
    h = (a * 374761393 + b * 668265263) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return (h & 0xFFFFFF) / float(1 << 24)


class Background:
    TOWERS = (-17.0, 3.0, 23.0)      # floodlight towers, x
    TOWER_Z = -26.0
    TOWER_H = 13.0
    STAND_Z0, STAND_Z1 = -34.0, -50.0
    STAND_Y0, STAND_Y1 = 2.6, 10.0
    BARRIER_Z = -9.5
    TENT = (-17.0, -31.0)            # x, z

    def __init__(self, W, H, loop=36.0):
        self.W, self.H = W, H
        self.loop = loop
        self.fw = Fireworks(loop)
        self.base_back = np.array([0.32, 0.05, 0.04], np.float32)

    def step(self, t, dt):
        pass

    def glow_color(self, t):
        return self.base_back + 0.55 * self.fw.glow(t % self.loop)

    def draw(self, scene, sky):
        """The background this frame: what does not change is worked out once
        (the camera never moves); per frame only the fireworks, their glow on
        everything, and the twinkle of the crowd's lights are added."""
        if getattr(self, "_static", None) is None:
            self._static = self.build(scene)
        S = self._static
        t_loop = scene.t % self.loop
        glow = self.fw.glow(t_loop)
        cam = scene.cam
        H, W = scene.dirs.shape[:2]
        tw = 0.6 + 0.4 * np.sin(2 * np.pi * S["kf"] * t_loop / self.loop + S["ph"])
        out = S["col"] + S["gmap"][..., None] * glow + (S["spot"] * tw)[..., None] * S["tint"]
        fw = self.fw.draw(cam, W, H, t_loop)
        self.last_fw = np.where(S["hit"][..., None], 0, fw)
        out = np.where(S["hit"][..., None], out, out + fw) + S["lamps"]
        return out.astype(np.float32), S["T"]

    # each piece: distance along the ray and its colour where it is hit
    def build(self, scene):
        cam = scene.cam
        dirs = scene.dirs
        H, W = dirs.shape[:2]
        t_loop = 0.0
        o = cam.pos
        dx, dy, dz = dirs[..., 0], dirs[..., 1], dirs[..., 2]
        T = np.full((H, W), 1e30, np.float32)
        col = np.zeros((H, W, 3), np.float32)
        gmap = np.zeros((H, W), np.float32)
        scale = W / 1920
        glow = np.zeros(3, np.float32)

        def put(t, c, hit, g=0.0):
            nonlocal T
            near = hit & (t < T) & (t > 0)
            T = np.where(near, t, T)
            col[near] = c[near] if c.ndim == 3 else c
            gmap[near] = g
            return near

        # sky: dark navy, with the floodlit haze low down and the fireworks' red glow
        e = dy
        sky = np.zeros((H, W, 3), np.float32)
        sky[...] = (0.004, 0.005, 0.014)
        hz = np.exp(-np.maximum(e - 0.02, 0) / 0.10)[..., None]
        sky += hz * np.array([0.05, 0.022, 0.03], np.float32)
        sky_g = np.exp(-np.maximum(e - 0.05, 0) / 0.35) * 0.02

        # grandstand: a raked plane of seats, its front wall, a roof
        k = (self.STAND_Y1 - self.STAND_Y0) / (self.STAND_Z0 - self.STAND_Z1)
        den = dy + dz * k
        ts = np.where(np.abs(den) > 1e-6, (self.STAND_Y0 + (self.STAND_Z0 - o[2]) * k - o[1]) / np.where(np.abs(den) > 1e-6, den, 1), -1)
        p = o + dirs * ts[..., None]
        on = (p[..., 2] <= self.STAND_Z0) & (p[..., 2] >= self.STAND_Z1) & (np.abs(p[..., 0] + 10) < 75)
        row = ((p[..., 1] - self.STAND_Y0) / 0.42)
        ri = np.floor(row).astype(np.int64)
        seat = 0.035 + 0.015 * (np.mod(ri, 2))
        # people, floodlit: shirts and flags in many colours (lots of navy and red)
        cx = np.floor(p[..., 0] / 0.5).astype(np.int64)
        hsh = (((cx * 374761393 + ri * 668265263) & 0xFFFFFF) / float(1 << 24))
        h2 = (((cx * 2246822519 + ri * 3266489917) & 0xFFFFFF) / float(1 << 24))
        pal = np.array([[0.9, 0.9, 0.85], [0.75, 0.08, 0.06], [0.10, 0.14, 0.45], [0.95, 0.65, 0.10],
                        [0.15, 0.15, 0.17], [0.55, 0.40, 0.30], [0.10, 0.14, 0.45], [0.75, 0.08, 0.06]], np.float32)
        hue = pal[np.minimum((h2 * len(pal)).astype(np.int64), len(pal) - 1)]
        hue = 0.55 * hue + 0.45 * hue.mean(-1, keepdims=True)   # less candy-coloured at a distance
        crowd = (0.05 + 0.13 * hsh)[..., None] * hue
        c = seat[..., None] * np.array([1.0, 1.0, 1.15], np.float32) + crowd
        # lights in the crowd (phones, flags): small, bright, twinkling, a whole number of times a loop
        cell = np.floor(p[..., 0] / 1.1).astype(np.int64) * 7919 + ri * 104729
        hl = (((cell * 2654435761) & 0xFFFFFF) / float(1 << 24))
        lit = hl < 0.06
        jx = (hl * 977 % 1) - 0.5
        jy = (hl * 1531 % 1) - 0.5
        fx = np.mod(p[..., 0] / 1.1, 1.0) - 0.5 - jx * 0.6
        fy = np.mod(row, 1.0) - 0.5 - jy * 0.3
        dist2 = (fx * 1.1) ** 2 + (fy * 0.55) ** 2
        rad = 0.06 * max(1.0, 1.0 / scale) ** 0.5
        kf = (np.floor(hl * 1e4) % 5 + 1) * 6
        ph = hl * 50
        spot = lit * np.exp(-dist2 / (rad * rad)) * 6.0
        tint = np.where((hl * 37 % 1)[..., None] < 0.7, np.array([1.0, 0.95, 0.85], np.float32),
                        np.array([1.0, 0.25, 0.15], np.float32))
        stand = put(ts, c.astype(np.float32), on)
        # front wall of the stand, with a lit strip along it
        tw_ = (self.STAND_Z0 - o[2]) / np.where(np.abs(dz) > 1e-6, dz, -1e-6)
        p = o + dirs * tw_[..., None]
        on = (p[..., 1] >= 0) & (p[..., 1] <= self.STAND_Y0) & (np.abs(p[..., 0] + 10) < 75)
        strip = np.abs(p[..., 1] - 1.7) < 0.35
        seg = np.mod(np.floor(p[..., 0] / 6.0), 3)
        sc = np.where((seg == 0)[..., None], np.array([0.10, 0.75, 0.70], np.float32)[None, None],
                      np.array([0.55, 0.55, 0.6], np.float32)[None, None]) * 0.15
        c = np.where(strip[..., None], sc, np.array([0.012, 0.012, 0.016], np.float32))
        put(tw_, c.astype(np.float32), on)
        # roof: dark underside with a row of lamps along its edge
        y_roof = self.STAND_Y1 + 2.0
        tr = (y_roof - o[1]) / np.where(np.abs(dy) > 1e-6, dy, 1e-6)
        p = o + dirs * tr[..., None]
        on = (dy > 0) & (p[..., 2] <= self.STAND_Z1 + 5) & (p[..., 2] >= self.STAND_Z1 - 40) & (np.abs(p[..., 0] + 10) < 75)
        put(tr, np.broadcast_to(np.array([0.006, 0.006, 0.009], np.float32), (H, W, 3)).copy(), on)
        # its lamps: round on screen, whatever the angle they are seen at
        bulbs = np.zeros((H, W), np.float32)
        bulb_t = np.full((H, W), 1e30, np.float32)    # how far the lamp is, to drop it if something nearer covers it
        yy_, xx_ = np.mgrid[0:H, 0:W].astype(np.float32)
        for lx in np.arange(-85.0, 65.0, 3.0):
            q = np.array([lx + 0.25, y_roof, self.STAND_Z1 + 4.6], np.float32)
            sx, sy, sz = cam.project(q)
            sx, sy = sx * W / cam.W, sy * W / cam.W
            if not (-50 < sx < W + 50 and -50 < sy < H + 50) or sz <= 0:
                continue
            r = max(0.22 * cam.focal * (W / cam.W) / sz, 1.5)
            x0, x1 = max(int(sx - r - 3), 0), min(int(sx + r + 4), W)
            y0, y1 = max(int(sy - r - 3), 0), min(int(sy + r + 4), H)
            if x0 >= x1 or y0 >= y1:
                continue
            d = np.sqrt((xx_[y0:y1, x0:x1] - sx) ** 2 + (yy_[y0:y1, x0:x1] - sy) ** 2)
            disc = np.clip(r + 0.5 - d, 0, 1)
            # a lamp hangs just under the roof's edge: show the whole disc unless something nearer covers it
            dist = float(np.linalg.norm(q - o))
            vis = T[y0:y1, x0:x1] >= dist - 1.5
            bulbs[y0:y1, x0:x1] = np.maximum(bulbs[y0:y1, x0:x1], disc * vis)
            bulb_t[y0:y1, x0:x1] = np.where(disc * vis > 0, dist - 1.5, bulb_t[y0:y1, x0:x1])
        T = np.where(bulbs > 0, np.minimum(T, bulb_t), T)
        roof_bulbs = bulbs.copy()

        # the white tent tower: a peaked fabric spire lit from below
        tx, tz = self.TENT
        tt = (tz - o[2]) / np.where(np.abs(dz) > 1e-6, dz, -1e-6)
        p = o + dirs * tt[..., None]
        yy = p[..., 1]
        hgt = 27.0
        half = 3.0 * np.clip(1 - yy / hgt, 0, 1) ** 0.8
        u = (p[..., 0] - tx) / np.maximum(half, 1e-3)
        on = (yy >= 0) & (yy <= hgt) & (np.abs(u) <= 1)
        seams = 0.75 + 0.25 * np.abs(np.cos(u * 4.5 * np.pi))
        light = (0.35 + 0.65 * np.exp(-yy / 14.0)) * seams * (1 - 0.35 * u ** 2)
        cables = 1 - 0.5 * (np.abs(np.mod(yy, 3.4) - 1.7) < 0.06)
        c = np.array([0.30, 0.30, 0.34], np.float32) * (light * cables)[..., None]
        put(tt, c.astype(np.float32), on, 0.04)

        # floodlight towers: lattice poles with a bank of lamps on top
        lamps = np.zeros((H, W, 3), np.float32)
        for xt in self.TOWERS:
            tt = (self.TOWER_Z - o[2]) / np.where(np.abs(dz) > 1e-6, dz, -1e-6)
            p = o + dirs * tt[..., None]
            xr = p[..., 0] - xt
            yy = p[..., 1]
            pole = (np.abs(xr) < 0.45 * (1 - 0.4 * yy / self.TOWER_H)) & (yy >= 0) & (yy < self.TOWER_H - 1.5)
            lattice = 0.6 + 0.4 * (np.mod(yy + np.abs(xr) * 3, 1.2) < 0.25)
            put(tt, (np.array([0.02, 0.02, 0.025], np.float32) * lattice[..., None]).astype(np.float32), pole, 0.01)
            bank = (np.abs(xr) < 2.2) & (yy >= self.TOWER_H - 1.0) & (yy <= self.TOWER_H + 1.2)
            gx = np.mod(xr + 2.2, 0.55) / 0.55
            gy = np.mod(yy - self.TOWER_H + 1.0, 0.55) / 0.55
            # each lamp a crisp round disc (edge one pixel soft) in a dark frame
            rr = np.sqrt((gx - 0.5) ** 2 + (gy - 0.5) ** 2) * 0.55       # metres from the lamp's centre
            px = np.maximum(tt / (cam.focal * W / cam.W), 1e-6)          # metres per pixel there
            disc = np.clip((0.19 - rr) / px + 0.5, 0, 1)
            c = np.array([0.03, 0.03, 0.035], np.float32) + disc[..., None] * np.array([40.0, 38.0, 34.0], np.float32)
            near = put(tt, c.astype(np.float32), bank)
            bulbs = np.where(near, disc, bulbs)
            bulb_t = np.where(near, tt, bulb_t)
            # glare round the bank
            ctr = cam.project(np.array([xt, self.TOWER_H + 0.1, self.TOWER_Z], np.float32))
            sx, sy = ctr[0] * W / cam.W, ctr[1] * W / cam.W
            yy_, xx_ = np.mgrid[0:H, 0:W]
            d2 = (xx_ - sx) ** 2 + (yy_ - sy) ** 2
            R0 = 60 * scale
            lamps += (np.exp(-d2 / (R0 * R0)) * 0.5 + np.exp(-d2 / (4 * R0) ** 2) * 0.06)[..., None] \
                * np.array([1.0, 0.95, 0.85], np.float32)

        # the barrier along the far edge of the track: white and teal panels
        tb = (self.BARRIER_Z - o[2]) / np.where(np.abs(dz) > 1e-6, dz, -1e-6)
        p = o + dirs * tb[..., None]
        on = (p[..., 1] >= 0) & (p[..., 1] <= 1.1) & (np.abs(p[..., 0]) < 80)
        panel = np.mod(np.floor(p[..., 0] / 1.6), 2) == 0
        band = (p[..., 1] > 0.35) & (p[..., 1] < 0.75)
        teal = np.array([0.006, 0.085, 0.08], np.float32)
        white = np.array([0.075, 0.078, 0.085], np.float32)
        c = np.where((panel & band)[..., None], teal, white)
        c = c * (0.55 + 0.45 * np.clip(p[..., 1] / 1.1, 0, 1))[..., None]
        # catch fence above it: thin posts, faint
        put(tb, c.astype(np.float32), on)
        fence = (p[..., 1] > 1.1) & (p[..., 1] < 4.0) & (np.mod(p[..., 0], 4.0) < 0.08) & (np.abs(p[..., 0]) < 80)
        put(tb, np.broadcast_to(np.array([0.03, 0.03, 0.035], np.float32), (H, W, 3)).copy(), fence)

        bulbs = np.where(T < bulb_t - 1e-3, 0, bulbs)
        roof_bulbs = np.where(T < bulb_t - 1e-3, 0, roof_bulbs)
        col = col + roof_bulbs[..., None] * (np.array([3.0, 2.8, 2.5], np.float32) - col)
        hit = T < 1e29
        # crowd lights only where the stand is still the nearest thing
        stand_now = stand & (T == ts)
        spot = np.where(stand_now, spot, 0)
        col = np.where(hit[..., None], col, sky)
        gmap = np.where(hit, gmap, sky_g)
        return dict(col=col.astype(np.float32), gmap=gmap.astype(np.float32), spot=spot.astype(np.float32),
                    tint=tint.astype(np.float32), kf=kf.astype(np.float32), ph=ph.astype(np.float32),
                    lamps=lamps.astype(np.float32), hit=hit, T=T, bulbs=bulbs.astype(np.float32))

    def overlay(self, scene, out):
        return out
