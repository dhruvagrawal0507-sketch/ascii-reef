"""The whole scene: the car's doughnuts, the smoke, the track, the sky, and
one frame of it rendered into separate layers that the ASCII pass puts
together.

Time is in seconds of the loop. A Scene is stepped forward at a fixed rate
(60 steps a second) and rendered at any of those steps.
"""
import math

import numpy as np

import carmesh as cm
from car import Car
from carmesh import PALETTE, GLOSS, TYRE, RIM, LIGHT, PAINT, TEX
from render import Camera, march, sprites, upsample, aces, value_noise, detail_noise
from smoke import Smoke

KEY = (2.0, 1.95, 1.85)
FILL = (0.16, 0.17, 0.22)
BACK = (0.5, 0.07, 0.05)
AMB = (0.035, 0.035, 0.05)
TAIL = (3.5, 0.06, 0.03)
L_KEY = np.array([0.25, 1.0, 0.55], np.float32)
L_KEY /= np.linalg.norm(L_KEY)
L_BACK = np.array([0.0, 0.45, -1.0], np.float32)
L_BACK /= np.linalg.norm(L_BACK)

MARK_N = 1024
MARK_EXT = 12.0


class Scene:
    def __init__(self, W, H, loop=36.0, march_scale=2, seed=1, background=None):
        self.W, self.H = W, H
        self.loop = loop
        self.dt = 1 / 60
        self.t = 0.0
        self.cam = Camera(pos=(0.0, 1.0, 15.5), target=(0.0, 2.3, 0.0), hfov_deg=50, W=W, H=H)
        self.car = Car()
        self.smoke = Smoke(seed=seed)
        self.center = np.array([0.0, 0.0, 0.0], np.float32)
        self.marks = np.zeros((MARK_N, MARK_N), np.float32)
        self.ms = march_scale
        self.noise = detail_noise()
        self.dirs = self.cam.rays(W, H)
        self.dirs_lo = self.cam.rays(W // march_scale, H // march_scale)
        self.background = background      # draws the stadium and the fireworks, if given
        self.exposure = 0.75
        # how much smoke comes off the tyres each second at the mean rate of spin
        self.smoke_rate = 1.3
        self.car.routine(0.0, self.center, loop=loop)

    # ------------------------------------------------------------------ motion
    def step(self):
        """One sixtieth of a second."""
        car, smoke = self.car, self.smoke
        dt = self.dt
        spin = car.routine(self.t, self.center, loop=self.loop)
        rc = car.rear_contacts()
        vel_pts = car.point_vel(rc)
        back = -car.fwd()
        # a harder spin burns more rubber
        rate = self.smoke_rate * max(spin, 0.2) ** 1.5
        n_per = int(round(1600 * dt))
        for k in range(2):
            v0 = vel_pts[k] * 0.55 + back * (5.0 + 3.0 * spin) + np.array([0, 1.6, 0], np.float32)
            smoke.emit(n_per, rc[k] + np.array([0, 0.12, 0], np.float32), v0, spread=1.4, life=2.4,
                       mass=rate / 1600.0, radius=0.12)
        smoke.step(dt, car)
        self.lay_rubber(rc, 0.05 * spin, 0.18)
        fc = car.to_world(np.array([[1.8, 0, 0.8], [1.8, 0, -0.8]], np.float32))
        self.lay_rubber(fc, 0.008, 0.15)
        if self.background is not None:
            self.background.step(self.t, dt)
        self.t += dt

    def lay_rubber(self, points, strength, radius_m):
        r = int(radius_m / (2 * MARK_EXT) * MARK_N) + 1
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        disc = np.exp(-(xx ** 2 + yy ** 2) / (0.5 * r * r)).astype(np.float32) * strength
        for p in points:
            i = int((p[0] + MARK_EXT) / (2 * MARK_EXT) * MARK_N)
            j = int((p[2] + MARK_EXT) / (2 * MARK_EXT) * MARK_N)
            if r <= i < MARK_N - r and r <= j < MARK_N - r:
                sl = self.marks[j - r:j + r + 1, i - r:i + r + 1]
                np.minimum(sl + disc * (1 - sl), 1.0, out=sl)

    # ------------------------------------------------------------------ shading
    def car_geometry(self):
        """The car's triangles this frame: car-frame and world positions, world normals."""
        car = self.car
        bV, bN, bF, bM, _ = cm.BODY
        wV, wN = cm.wheel_vertices(car.steer)
        _, _, wF, wM, _ = cm.WHEEL
        L = np.concatenate([bV, wV])
        N = np.concatenate([bN, wN])
        F = np.concatenate([bF, wF + len(bV)])
        M = np.concatenate([bM, wM])
        f, l = car.fwd(), car.left()
        up = np.array([0, 1, 0], np.float32)
        # the body (not the wheels) rolls toward the outside of the turn
        r = getattr(car, "roll", 0.0)
        cr, sr = np.float32(np.cos(r)), np.float32(np.sin(r))
        nb = len(bV)
        Lr, Nr = L.copy(), N.copy()
        y0 = np.float32(0.3)
        Lr[:nb, 1] = (L[:nb, 1] - y0) * cr - L[:nb, 2] * sr + y0
        Lr[:nb, 2] = (L[:nb, 1] - y0) * sr + L[:nb, 2] * cr
        Nr[:nb, 1] = N[:nb, 1] * cr - N[:nb, 2] * sr
        Nr[:nb, 2] = N[:nb, 1] * sr + N[:nb, 2] * cr
        P = car.center + Lr[:, :1] * f + Lr[:, 1:2] * up + Lr[:, 2:3] * l
        Nw = Nr[:, :1] * f + Nr[:, 1:2] * up + Nr[:, 2:3] * l
        return L, P.astype(np.float32), Nw.astype(np.float32), F, M

    def surfaces(self, dirs):
        """Distance to the car along each ray (1e30 where it misses), its normal,
        material and the point hit in the car's own frame; and distance to the ground."""
        cam = self.cam
        Hh, Ww = dirs.shape[:2]
        L, P, Nw, F, M = self.car_geometry()
        f = cam.focal * Ww / cam.W
        d = P - cam.pos
        z = (d @ cam.fwd).astype(np.float32)
        sx = (Ww / 2 + (d @ cam.right) * f / z).astype(np.float32)
        sy = (Hh / 2 - (d @ cam.up) * f / z).astype(np.float32)
        uvt = np.concatenate([cm.BODY_UV, np.tile(np.array([[0, 0, -1]], np.float32), (len(L) - len(cm.BODY_UV), 1))])
        attr = np.concatenate([L, Nw, uvt], 1).astype(np.float32)
        zb = np.full((Hh, Ww), 1e30, np.float32)
        out = np.zeros((Hh, Ww, 9), np.float32)
        m_car = np.zeros((Hh, Ww), np.int32)
        cm.rasterize(sx, sy, z, attr, F, M, Ww, Hh, 32, zb, out, m_car)
        hit = zb < 1e29
        t_car = np.where(hit, zb / (dirs @ cam.fwd), 1e30).astype(np.float32)
        n_car = out[..., 3:6]
        n_car /= np.maximum(np.linalg.norm(n_car, axis=-1, keepdims=True), 1e-6)
        lp = out[..., 0:3]
        if not hasattr(self, '_uvt'):
            self._uvt = {}
        self._uvt[dirs.shape] = out[..., 6:9].copy()
        dy = dirs[..., 1]
        t_g = np.where(dy < -1e-4, -self.cam.pos[1] / np.minimum(dy, -1e-4), 1e30).astype(np.float32)
        return t_car, n_car, m_car, lp, t_g

    def sample_shadow(self, shadow_col, x, z):
        o, h = self.smoke.o, self.smoke.h
        gi = (x - o[0]) / h - 0.5
        gk = (z - o[2]) / h - 0.5
        nx, nz = shadow_col.shape
        inside = (gi >= 0) & (gi < nx - 1) & (gk >= 0) & (gk < nz - 1)
        gi = np.clip(gi, 0, nx - 1.001)
        gk = np.clip(gk, 0, nz - 1.001)
        i, k = gi.astype(np.int64), gk.astype(np.int64)
        fi, fk = gi - i, gk - k
        s = (shadow_col[i, k] * (1 - fi) * (1 - fk) + shadow_col[i + 1, k] * fi * (1 - fk)
             + shadow_col[i, k + 1] * (1 - fi) * fk + shadow_col[i + 1, k + 1] * fi * fk)
        return np.where(inside, s, 1.0)

    def ground(self, dirs, t_ground, shadow_col, sky):
        key = dirs.shape
        if getattr(self, "_gcache", None) is None or self._gcache[0] != key:
            cam = self.cam
            p = cam.pos + dirs * np.minimum(t_ground, 1e4)[..., None]
            x, z = p[..., 0], p[..., 2]
            n = 0.6 * value_noise(x * 7, z * 7, 1) + 0.4 * value_noise(x * 37, z * 37, 2)
            alb = 0.075 * (0.6 + 0.8 * n)
            line = (np.abs(z - 4.6) < 0.09) | (np.abs(z + 4.8) < 0.09) | ((np.abs(z + 0.6) < 0.06) & (np.mod(x, 4.0) < 2.2))
            line |= (np.abs(x + 7.0) < 0.07) & (z > -4.8) & (z < 4.6)
            alb = np.where(line, 0.55, alb).astype(np.float32)
            mi = np.clip(((x + MARK_EXT) / (2 * MARK_EXT) * MARK_N).astype(np.int64), 0, MARK_N - 1)
            mj = np.clip(((z + MARK_EXT) / (2 * MARK_EXT) * MARK_N).astype(np.int64), 0, MARK_N - 1)
            inside = (np.abs(x) < MARK_EXT) & (np.abs(z) < MARK_EXT)
            # floodlit: bright over the whole track, falling off slowly toward the edges
            pool = (0.35 + 0.65 * np.exp(-((x * x + (z + 2) ** 2) / (30.0 ** 2)))).astype(np.float32)
            fog = np.exp(-np.maximum(t_ground - 18, 0) / 25.0)[..., None].astype(np.float32)
            self._gcache = (key, x.astype(np.float32), z.astype(np.float32), alb, mi, mj, inside, pool, fog)
        _, x, z, alb, mi, mj, inside, pool, fog = self._gcache
        hit = t_ground < 1e29
        rub = np.where(inside, self.marks[mj, mi], 0)
        alb = alb * (1 - 0.8 * rub)
        sh = self.sample_shadow(shadow_col, x, z)
        # the car's own soft shadow and the dark under its floor
        car = self.car
        f, l = car.fwd(), car.left()
        rx, rz = x - car.center[0], z - car.center[2]
        lx = rx * f[0] + rz * f[2]
        lz = rx * l[0] + rz * l[2]
        ss = lambda a, w: np.clip(a / w, 0, 1)
        under = ss(2.5 - np.abs(lx - 0.25), 0.5) * ss(0.95 - np.abs(lz), 0.35)
        for wx, wz, _ in cm.WHEELS:
            under = np.maximum(under, ss(0.42 - np.sqrt((lx - wx) ** 2 + (lz - wz) ** 2), 0.2))
        sh = sh * (1 - 0.8 * under)
        irr = (np.array(KEY, np.float32) * 1.15 * (pool * sh)[..., None]
               + np.array(AMB, np.float32) * (1 - 0.6 * under)[..., None] + self.back_light() * 0.15)
        tl = car.tail_light()
        d2 = (x - tl[0]) ** 2 + (z - tl[2]) ** 2 + tl[1] ** 2
        irr += np.array(TAIL, np.float32) * 0.35 / (1 + d2 / 0.6)[..., None]
        col = alb[..., None] * irr
        col = col * fog + sky * (1 - fog)
        return np.where(hit[..., None], col, sky).astype(np.float32)

    def back_light(self):
        """The red light of the sky on everything, stronger while fireworks burst."""
        if self.background is not None:
            return self.background.glow_color(self.t)
        return np.array(BACK, np.float32)

    def shade_car(self, dirs, t, n, m, lp, mask):
        cam, car = self.cam, self.car
        idx = np.nonzero(mask)
        d = dirs[idx]
        tt = t[idx]
        nn = n[idx]
        mm = m[idx]
        q = lp[idx]
        p = cam.pos + d * tt[:, None]
        # thin parts are seen from both sides: the normal that faces us
        flip = (nn * d).sum(-1) > 0
        nn = np.where(flip[:, None], -nn, nn)
        base = PALETTE[mm].copy()
        gloss = GLOSS[mm].copy()
        pt = mm == PAINT
        if pt.any():
            base[pt], gloss[pt] = cm.livery(q[pt])
        tx = mm == TEX
        if tx.any() and cm.TEX_MAPS is not None:
            uvt = self._uvt[dirs.shape][idx][tx]
            maps = cm.TEX_MAPS
            S = maps.shape[1]
            ti = np.clip(np.round(uvt[:, 2]).astype(np.int64), 0, len(maps) - 1)
            u = np.mod(uvt[:, 0], 1.0) * (S - 1)
            v = np.mod(uvt[:, 1], 1.0) * (S - 1)
            c = maps[ti, v.astype(np.int64), u.astype(np.int64)].astype(np.float32) / 255.0
            base[tx] = (c ** 2.2) * 0.9
        # wheels: where on the wheel, in its own turning frame
        wh = (mm == TYRE) | (mm == RIM)
        if wh.any():
            qw = q[wh]
            wi = (qw[:, 0] < 0).astype(np.int64) * 2 + (qw[:, 2] < 0).astype(np.int64)
            wc = cm.WHEELS[wi]
            st = np.where(wi < 2, car.steer, 0.0)
            c, s_ = np.cos(st), np.sin(st)
            dx, dz = qw[:, 0] - wc[:, 0], qw[:, 2] - wc[:, 1]
            vx = dx * c - dz * s_
            vz = dx * s_ + dz * c
            vy = qw[:, 1] - cm.R_WHEEL
            r = np.sqrt(vx * vx + vy * vy)
            ang = np.arctan2(vy, vx)
            spin = np.where(wi < 2, car.spin_front, car.spin_rear)
            rate = np.abs(np.where(wi < 2, car.rate_front, car.rate_rear))
            sidewall = (mm[wh] == TYRE) & (np.abs(vz) > wc[:, 2] * 0.8)
            # soft-compound tyre: a broad red band round the sidewall, a thin one nearer the rim
            ring = sidewall & (r > 0.291) & (r < 0.307)
            b = base[wh]
            b = np.where(ring[:, None], np.array([0.70, 0.02, 0.03], np.float32), b)
            # rims behind black aero covers (as on the 2022+ cars): flat black disc,
            # a dark metal lip at the edge, the wheel nut in the middle
            rim = mm[wh] == RIM
            lip = rim & (r > 0.212)
            nut = rim & (r < 0.045)
            rb = np.where(lip, 0.035, np.where(nut, 0.03, 0.008 + 0.006 * (r / 0.21)))
            b = np.where(rim[:, None], rb[:, None] * np.array([1.0, 1.0, 1.08], np.float32), b)
            base[wh] = b
        nk = np.clip(nn @ L_KEY, 0, 1)
        nb = np.clip(nn @ L_BACK, 0, 1)
        nv = np.clip(-(nn * d).sum(-1), 0, 1)
        up = np.clip(nn[:, 1], 0, 1)
        # a little occlusion low down on the car and under the wings
        ao = np.clip(0.45 + 1.4 * q[:, 1], 0.45, 1.0)
        col = base * (np.array(KEY, np.float32) * 0.55 * nk[:, None] + np.array(FILL, np.float32) * 0.6 * nv[:, None]
                      + np.array(AMB, np.float32) * (0.5 + up)[:, None]) * ao[:, None]
        back = self.back_light()
        col += base * back * 1.2 * nb[:, None] + back * 0.12 * (nb ** 4)[:, None] * gloss[:, None]
        hv = L_KEY[None, :] - d
        hv /= np.linalg.norm(hv, axis=-1, keepdims=True)
        sharp = 12 + 80 * gloss
        spec = np.clip((nn * hv).sum(-1), 0, 1) ** sharp * gloss * 1.4
        fres = (1 - nv) ** 4 * gloss * 0.3
        col += (spec + fres)[:, None] * np.array([0.9, 0.9, 1.0], np.float32) * ao[:, None]
        # the red glow of the floodlit sky caught in the paint from behind
        hb = L_BACK[None, :] - d
        hb /= np.linalg.norm(hb, axis=-1, keepdims=True)
        col += (np.clip((nn * hb).sum(-1), 0, 1) ** sharp * gloss)[:, None] * back * 0.6
        tl = car.tail_light()
        d2 = ((p - tl) ** 2).sum(-1)
        col += base * np.array(TAIL, np.float32) * 2.0 / (1 + d2 / 0.08)[:, None]
        lit = mm == LIGHT
        if lit.any():
            blink = 0.75 + 0.25 * math.sin(self.t * 2 * math.pi * 4) ** 2
            col[lit] = np.array(TAIL, np.float32) * 1.5 * blink
        out = np.zeros(dirs.shape, np.float32)
        out[idx] = col
        return out

    def sky(self, dirs):
        e = dirs[..., 1]
        sky = np.zeros(dirs.shape, np.float32)
        sky[...] = (0.004, 0.005, 0.012)
        if self.background is None:
            glow = np.exp(-((e - 0.09) / 0.07) ** 2)[..., None]
            sky += glow * np.array([0.06, 0.005, 0.004], np.float32)
        return sky

    # ------------------------------------------------------------------ a frame
    def render(self):
        """Layers of the frame at the current time, display-space 0..1:
        img: everything; car: the car alone as lit (no smoke); mask: where the car is;
        trans: how much of the car shows through the smoke in front of it."""
        W, H, cam, smoke, car = self.W, self.H, self.cam, self.smoke, self.car
        dirs = self.dirs
        back = self.back_light()
        light = smoke.lit(tuple(1.5 * k for k in KEY), FILL, tuple(back), AMB, car.tail_light(), TAIL, 0.9)
        shadow_col = np.exp(-smoke.sigma * smoke.h * smoke.rho.sum(axis=1)).astype(np.float32)
        shadow_col = 0.25 + 0.75 * shadow_col
        t_car, n_car, m_car, lp, t_g = self.surfaces(dirs)
        sky = self.sky(dirs)
        # stadium and fireworks: far behind everything, drawn into the sky
        t_bg = np.full((H, W), 1e30, np.float32)
        if self.background is not None:
            sky, t_bg = self.background.draw(self, sky)
        t_far = np.minimum(t_g, t_bg)
        col = self.ground(dirs, t_g, shadow_col, sky)
        col = np.where((t_bg < t_g)[..., None], sky, col)
        on_car = t_car < t_far
        car_col = self.shade_car(dirs, t_car, n_car, m_car, lp, on_car)
        col = np.where(on_car[..., None], car_col, col)
        t_surf = np.minimum(t_car, t_far)
        t_surf_m = np.minimum(t_surf, 300.0)
        zsurf = (t_surf * (dirs @ cam.fwd)).astype(np.float32)
        D = np.zeros((H, W), np.float32)
        Z = np.zeros((H, W), np.float32)
        C = np.zeros((H, W, 3), np.float32)
        s = smoke
        sprites(s.pos, s.age, s.life, s.mass, s.mass0, s.alive, light, s.o[0], s.o[1], s.o[2], s.h, s.sigma,
                cam.pos, cam.fwd, cam.right, cam.up, cam.focal, W, H, zsurf, D, Z, C)
        Tp = np.exp(-D)
        Lp = (1 - Tp)[..., None] * C / np.maximum(D, 1e-6)[..., None]
        ms = self.ms
        Hl, Wl = H // ms, W // ms
        lt_car, _, _, _, lt_g = self.surfaces(self.dirs_lo)
        lt_surf = np.minimum(lt_car, lt_g)
        if self.background is not None:
            lt_surf = np.minimum(lt_surf, 300.0)
        D2 = D[:Hl * ms, :Wl * ms].reshape(Hl, ms, Wl, ms).sum((1, 3))
        Z2 = Z[:Hl * ms, :Wl * ms].reshape(Hl, ms, Wl, ms).sum((1, 3))
        zsplit = np.where(D2 > 0.02, Z2 / np.maximum(D2, 1e-6), 1e30)
        tsplit = (zsplit / (self.dirs_lo @ cam.fwd)).astype(np.float32)
        Lf = np.zeros((Hl, Wl, 3), np.float32)
        Lb = np.zeros((Hl, Wl, 3), np.float32)
        Tf = np.zeros((Hl, Wl), np.float32)
        Tb = np.zeros((Hl, Wl), np.float32)
        sc = 64 / 5.0
        noff = np.array([-0.5 * self.t * sc * smoke.wind[0], -0.35 * self.t * sc, -0.5 * self.t * sc * smoke.wind[1]],
                        np.float32)
        march(cam.pos, self.dirs_lo, lt_surf, tsplit, s.rho, light, s.o[0], s.o[1], s.o[2], s.h, s.sigma,
              s.h * 0.7, int(self.t * 60), Lf, Tf, Lb, Tb, self.noise, sc, noff, 0.55)
        lo = np.concatenate([Lf, Tf[..., None], Lb, Tb[..., None]], -1)
        hi = np.empty((H, W, 8), np.float32)
        upsample(lo, lt_surf, t_surf_m.astype(np.float32), hi, 6.0)
        Lf, Tf, Lb, Tb = hi[..., 0:3], hi[..., 3:4], hi[..., 4:7], hi[..., 7:8]
        out = Lf + Tf * (Lp + Tp[..., None] * (Lb + Tb * col))
        trans = (Tf * Tp[..., None] * Tb)[..., 0]
        # the tail light, with its bloom, through the smoke in front of it
        tl = car.tail_light()
        sx, sy, sz = cam.project(tl)
        rear_vis = float(car.fwd() @ (cam.pos - tl)) < 0.3
        if 0 <= sx < W and 0 <= sy < H and rear_vis:
            r0 = 2.2 * W / 1920
            R = int(r0 * 9 * 3)
            x0, x1 = max(int(sx) - R, 0), min(int(sx) + R, W)
            y0, y1 = max(int(sy) - R, 0), min(int(sy) + R, H)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            d2 = (xx - sx) ** 2 + (yy - sy) ** 2
            blink = 0.75 + 0.25 * math.sin(self.t * 2 * math.pi * 4) ** 2
            bloom = (np.exp(-d2 / (r0 * r0)) * 6 + np.exp(-d2 / (r0 * 9) ** 2) * 0.5) * blink
            out[y0:y1, x0:x1] += (bloom * trans[y0:y1, x0:x1])[..., None] * np.array([1.0, 0.04, 0.02], np.float32)
        if self.background is not None:
            out = self.background.overlay(self, out)
        disp = lambda x: (aces(x * self.exposure) ** (1 / 2.2)).astype(np.float32)
        lay = dict(img=disp(out), car=disp(car_col), mask=on_car, trans=trans.astype(np.float32),
                   mat=np.where(on_car, m_car, 0), depth=np.where(on_car, t_car, 0).astype(np.float32))
        S = getattr(self.background, "_static", None)
        if S is not None and "bulbs" in S:
            # where a lamp shows (not behind the car or thick smoke)
            lay["bulbs"] = np.where(on_car | (t_bg >= t_g), 0, S["bulbs"]).astype(np.float32)
            # the fireworks' sparks alone (open sky only), as seen through the smoke
            fw = self.background.last_fw
            lum = fw @ np.array([0.3, 0.5, 0.2], np.float32)
            lay["sparks"] = (np.clip(lum * self.exposure * 1.5, 0, 1) * trans).astype(np.float32)
        return lay
