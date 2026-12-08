"""A stand-in car for the smoke test: boxes and wheels in roughly F1 sizes and
colours, turning in a doughnut about a point by its front axle.

Car frame: x forward, y up, z to its left. World = R(heading) * local + centre,
with R turning about +y: local x goes to (cos, 0, -sin), local z to (sin, 0, cos).
"""
import math

import numpy as np
from numba import njit, prange

NAVY, NAVY2, RED, YELLOW, TYRE, RIM, DARK = 1, 2, 3, 4, 5, 6, 7
# base colours, linear
PALETTE = np.array([
    [0, 0, 0],
    [0.010, 0.017, 0.065],   # navy body
    [0.010, 0.016, 0.050],   # darker navy / carbon
    [0.55, 0.015, 0.025],    # red
    [0.85, 0.50, 0.010],     # yellow
    [0.018, 0.018, 0.020],   # tyre rubber
    [0.50, 0.020, 0.030],    # red ring on the sidewall
    [0.008, 0.008, 0.010],   # black bits
], np.float32)
# how shiny each is
GLOSS = np.array([0, 0.55, 0.35, 0.6, 0.6, 0.08, 0.1, 0.2], np.float32)

WHEELBASE = 3.64
TRACK = 1.58
R_WHEEL = 0.36


def _boxes():
    b = []  # cx, cy, cz, hx, hy, hz, material
    a = lambda *v: b.append(v)
    a(0.3, 0.07, 0, 2.0, 0.04, 0.75, NAVY2)          # floor
    a(0.7, 0.36, 0, 1.15, 0.20, 0.30, NAVY)          # monocoque
    a(2.25, 0.30, 0, 0.75, 0.09, 0.15, NAVY)         # nose
    a(3.05, 0.25, 0, 0.12, 0.07, 0.11, YELLOW)       # nose tip
    a(-0.15, 0.32, 0.55, 0.95, 0.19, 0.22, NAVY)     # sidepods
    a(-0.15, 0.32, -0.55, 0.95, 0.19, 0.22, NAVY)
    a(-0.15, 0.30, 0.775, 0.70, 0.03, 0.006, RED)    # stripe on each sidepod
    a(-0.15, 0.30, -0.775, 0.70, 0.03, 0.006, RED)
    a(-1.05, 0.60, 0, 0.95, 0.20, 0.20, NAVY)        # engine cover
    a(-0.55, 0.76, 0, 0.45, 0.10, 0.205, RED)        # colour block on the cover
    a(-0.15, 0.80, 0, 0.12, 0.10, 0.205, YELLOW)
    a(0.05, 0.92, 0, 0.16, 0.10, 0.11, NAVY)         # airbox
    a(0.55, 0.70, 0, 0.32, 0.025, 0.24, DARK)        # halo
    a(0.85, 0.62, 0, 0.03, 0.09, 0.03, DARK)         # halo pillar
    a(-2.28, 0.88, 0, 0.17, 0.035, 0.52, NAVY)       # rear wing
    a(-2.20, 0.98, 0, 0.10, 0.02, 0.52, RED)         # its upper flap
    a(-2.28, 0.68, 0.53, 0.24, 0.28, 0.015, RED)     # end plates
    a(-2.28, 0.68, -0.53, 0.24, 0.28, 0.015, RED)
    a(-2.20, 0.50, 0, 0.05, 0.25, 0.04, DARK)        # wing pillar
    a(3.00, 0.09, 0, 0.26, 0.025, 0.92, NAVY)        # front wing
    a(3.05, 0.15, 0, 0.16, 0.02, 0.88, RED)          # its flap
    a(3.00, 0.15, 0.93, 0.26, 0.10, 0.012, NAVY)     # end plates
    a(3.00, 0.15, -0.93, 0.26, 0.10, 0.012, NAVY)
    return np.array(b, np.float32)


BOXES = _boxes()
# wheel centre x, z, half width
WHEELS = np.array([
    [WHEELBASE / 2, TRACK / 2, 0.185], [WHEELBASE / 2, -TRACK / 2, 0.185],
    [-WHEELBASE / 2, TRACK / 2, 0.205], [-WHEELBASE / 2, -TRACK / 2, 0.205],
], np.float32)


class Car:
    def __init__(self):
        self.heading = 0.0
        self.omega = 0.0
        self.center = np.zeros(3, np.float32)
        self.pivot = np.zeros(3, np.float32)
        self.pivot_vel = np.zeros(3, np.float32)
        self.box_half = np.array([2.9, 0.55, 1.0], np.float32)
        self.steer = 0.0
        self.roll = 0.0
        self.wheel_spin = 0.0
        self.spin_front = self.spin_rear = self.rate_front = self.rate_rear = 0.0

    def fwd(self):
        return np.array([math.cos(self.heading), 0, -math.sin(self.heading)], np.float32)

    def left(self):
        return np.array([math.sin(self.heading), 0, math.cos(self.heading)], np.float32)

    def to_world(self, p):
        p = np.asarray(p, np.float32)
        return self.center + self.fwd() * p[..., :1] + np.array([0, 1, 0], np.float32) * p[..., 1:2] + self.left() * p[..., 2:3]

    def point_vel(self, wp):
        r = wp - self.pivot
        return self.pivot_vel + np.stack([self.omega * r[..., 2], np.zeros_like(r[..., 0]), -self.omega * r[..., 0]], -1)

    def box_center(self):
        return self.to_world(np.array([0.3, 0.5, 0], np.float32))

    def doughnut(self, t, pivot, period=2.1, direction=1):
        """Turning about `pivot`, which sits a little inside the front axle."""
        self.omega = direction * 2 * math.pi / period
        self.heading = self.omega * t
        q = np.array([WHEELBASE / 2 - 0.2, 0, 0.9 * direction], np.float32)  # pivot in car frame
        self.pivot = np.asarray(pivot, np.float32)
        self.center = self.pivot - (self.fwd() * q[0] + self.left() * q[2])
        self.pivot_vel[:] = 0
        self.steer = -0.45 * direction   # counter-steer
        self.wheel_spin += 60.0 / 30.0

    def routine(self, t, center, loop=36.0, turns=8, cycles=3, swing=0.45, ellipse=(0.9, 0.55), phase=0.0):
        """Doughnuts the way a real car does them.

        The middle of the front axle runs round a small ellipse and the front
        tyres roll along it, pointing the way they move. The body is yawed
        inward from that path by `delta`, so the rear axle swings round a much
        bigger oval, sliding sideways: that is the drift. The front wheels are
        on opposite lock (steer = -delta). Speed rises and falls `cycles` times
        a loop. Everything repeats exactly after `loop` seconds."""
        a, b = ellipse
        C = np.asarray(center, np.float32)
        wm = 2 * math.pi * turns / loop
        wa = swing * wm
        k = 2 * math.pi * cycles / loop

        def phi_of(tt):
            return wm * tt - wa / k * (math.cos(k * tt + phase) - math.cos(phase))

        def fast_of(tt):
            return 0.5 + 0.5 * math.sin(k * tt + phase)

        def heading_of(tt):
            ph = phi_of(tt)
            base = ph + math.pi / 2
            th = math.atan2(b * math.cos(ph), -a * math.sin(ph))
            d = (th - base + math.pi) % (2 * math.pi) - math.pi
            fs = fast_of(tt)
            delta = 0.42 + 0.16 * fs
            return base + d + delta, delta

        ph = phi_of(t)
        dph = wm + wa * math.sin(k * t + phase)
        self.heading, delta = heading_of(t)
        e = 1e-3
        self.omega = (heading_of(t + e)[0] - heading_of(t - e)[0]) / (2 * e)
        F = C + np.array([a * math.cos(ph), 0, -b * math.sin(ph)], np.float32)
        self.pivot = F
        self.pivot_vel = np.array([-a * math.sin(ph) * dph, 0, -b * math.cos(ph) * dph], np.float32)
        self.center = F - self.fwd() * (WHEELBASE / 2)
        self.steer = -delta
        fs = fast_of(t)
        self.spin_rate = dph / wm
        # body roll toward the outside of the turn, more when it spins faster
        self.roll = 0.012 + 0.018 * fs
        # front tyres roll along the path; the total over a loop is rounded to
        # a whole fifth of a turn so the five-spoke rims repeat exactly
        if not hasattr(self, "_arc") or self._arc[0] != (a, b):
            n = 4096
            u = np.linspace(0, 2 * math.pi, n + 1)
            sp = np.sqrt((a * np.sin(u)) ** 2 + (b * np.cos(u)) ** 2)
            S = np.concatenate([[0], np.cumsum(0.5 * (sp[1:] + sp[:-1]) * (u[1] - u[0]))])
            self._arc = ((a, b), u, S)
        _, u, S = self._arc
        P = S[-1]
        lap = math.floor(ph / (2 * math.pi))
        s = lap * P + float(np.interp(ph - lap * 2 * math.pi, u, S))
        ang_total = turns * P / R_WHEEL
        step = 2 * math.pi / 5
        c = max(round(ang_total / step), 1) * step / ang_total
        self.spin_front = -s / R_WHEEL * c
        self.rate_front = math.sqrt((a * math.sin(ph)) ** 2 + (b * math.cos(ph)) ** 2) * dph / R_WHEEL * c
        # rear tyres spin flat out (a whole number of turns per loop)
        self.rate_rear = 2 * math.pi * 400 / loop
        self.spin_rear = -self.rate_rear * t
        return 0.45 + 1.1 * fs

    def rear_contacts(self):
        return self.to_world(np.array([[-WHEELBASE / 2 - 0.15, 0.08, TRACK / 2], [-WHEELBASE / 2 - 0.15, 0.08, -TRACK / 2]], np.float32))

    def tail_light(self):
        return self.to_world(np.array([-2.50, 0.36, 0], np.float32))


@njit(fastmath=True, inline="always")
def _slab(o, d, inv, lo, hi):
    tmin = -1e30
    tmax = 1e30
    ax = 0
    sgn = 1.0
    for a in range(3):
        if abs(d[a]) < 1e-9:
            if o[a] < lo[a] or o[a] > hi[a]:
                return 1e30, 0, 0.0
            continue
        t1 = (lo[a] - o[a]) * inv[a]
        t2 = (hi[a] - o[a]) * inv[a]
        s = -1.0
        if t1 > t2:
            t1, t2 = t2, t1
            s = 1.0
        if t1 > tmin:
            tmin = t1
            ax = a
            sgn = s
        if t2 < tmax:
            tmax = t2
        if tmin > tmax:
            return 1e30, 0, 0.0
    if tmax < 0:
        return 1e30, 0, 0.0
    return tmin, ax, sgn


@njit(parallel=True, fastmath=True)
def raycast_car(origin, dirs, cpos, cs, sn, boxes, wheels, r_wheel, steer, out_t, out_n, out_m, out_uv):
    """Nearest hit of each ray with the car. Normals come back in world space;
    out_uv holds, for wheels, how far from the hub (0..1) and the angle round it."""
    H, W = dirs.shape[0], dirs.shape[1]
    ol = np.empty(3, np.float32)
    # ray origin in the car frame (the same for every ray)
    dx = origin[0] - cpos[0]
    dy = origin[1] - cpos[1]
    dz = origin[2] - cpos[2]
    ol[0] = dx * cs - dz * sn
    ol[1] = dy
    ol[2] = dx * sn + dz * cs
    for r in prange(H):
        d = np.empty(3, np.float32)
        inv = np.empty(3, np.float32)
        lo = np.empty(3, np.float32)
        hi = np.empty(3, np.float32)
        o2 = np.empty(3, np.float32)
        d2 = np.empty(3, np.float32)
        for c in range(W):
            wx = dirs[r, c, 0]
            wy = dirs[r, c, 1]
            wz = dirs[r, c, 2]
            d[0] = wx * cs - wz * sn
            d[1] = wy
            d[2] = wx * sn + wz * cs
            for a in range(3):
                inv[a] = 1.0 / d[a] if abs(d[a]) > 1e-9 else 1e30
            best = 1e30
            bn0 = 0.0
            bn1 = 0.0
            bn2 = 0.0
            bm = 0
            bu = 0.0
            bv = 0.0
            for b in range(boxes.shape[0]):
                for a in range(3):
                    lo[a] = boxes[b, a] - boxes[b, 3 + a]
                    hi[a] = boxes[b, a] + boxes[b, 3 + a]
                t, ax, sgn = _slab(ol, d, inv, lo, hi)
                if t > 0 and t < best:
                    best = t
                    bn0 = sgn if ax == 0 else 0.0
                    bn1 = sgn if ax == 1 else 0.0
                    bn2 = sgn if ax == 2 else 0.0
                    bm = int(boxes[b, 6])
            # wheels: cylinders along z, the front ones turned by the steering
            for wi in range(wheels.shape[0]):
                wxc = wheels[wi, 0]
                wzc = wheels[wi, 1]
                hw = wheels[wi, 2]
                st = steer if wi < 2 else 0.0
                c2 = math.cos(st)
                s2 = math.sin(st)
                # into the wheel's own frame
                px = ol[0] - wxc
                py = ol[1] - r_wheel
                pz = ol[2] - wzc
                o2[0] = px * c2 - pz * s2
                o2[1] = py
                o2[2] = px * s2 + pz * c2
                d2[0] = d[0] * c2 - d[2] * s2
                d2[1] = d[1]
                d2[2] = d[0] * s2 + d[2] * c2
                # side faces (discs)
                tt = 1e30
                n0 = 0.0
                n1 = 0.0
                n2 = 0.0
                uu = 0.0
                vv = 0.0
                if abs(d2[2]) > 1e-9:
                    for side in (-1.0, 1.0):
                        t = (side * hw - o2[2]) / d2[2]
                        if t > 0 and t < tt:
                            hx = o2[0] + d2[0] * t
                            hy = o2[1] + d2[1] * t
                            rr = math.sqrt(hx * hx + hy * hy)
                            if rr <= r_wheel:
                                tt = t
                                n0 = 0.0
                                n1 = 0.0
                                n2 = side
                                uu = rr / r_wheel
                                vv = math.atan2(hy, hx)
                # the tread
                a2 = d2[0] * d2[0] + d2[1] * d2[1]
                if a2 > 1e-12:
                    b2 = o2[0] * d2[0] + o2[1] * d2[1]
                    cc = o2[0] * o2[0] + o2[1] * o2[1] - r_wheel * r_wheel
                    disc = b2 * b2 - a2 * cc
                    if disc >= 0:
                        t = (-b2 - math.sqrt(disc)) / a2
                        if t > 0 and t < tt:
                            hz = o2[2] + d2[2] * t
                            if abs(hz) <= hw:
                                hx = o2[0] + d2[0] * t
                                hy = o2[1] + d2[1] * t
                                tt = t
                                n0 = hx / r_wheel
                                n1 = hy / r_wheel
                                n2 = 0.0
                                uu = 1.0
                                vv = math.atan2(hy, hx)
                if tt < best:
                    best = tt
                    # wheel frame normal back to the car frame
                    bn0 = n0 * c2 + n2 * s2
                    bn1 = n1
                    bn2 = -n0 * s2 + n2 * c2
                    bm = TYRE
                    bu = uu
                    bv = vv
            out_t[r, c] = best
            if best < 1e29:
                # car frame -> world
                out_n[r, c, 0] = bn0 * cs + bn2 * sn
                out_n[r, c, 1] = bn1
                out_n[r, c, 2] = -bn0 * sn + bn2 * cs
                out_m[r, c] = bm
                out_uv[r, c, 0] = bu
                out_uv[r, c, 1] = bv
            else:
                out_m[r, c] = 0
