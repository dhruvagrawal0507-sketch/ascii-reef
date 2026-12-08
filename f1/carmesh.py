"""The detailed car: a triangle mesh built from simple shapes (lofted
sections, extruded outlines, revolved profiles, tubes), and a z-buffer
rasteriser that draws it into per-pixel layers (distance, normal, material,
position on the car).

Car frame as in car.py: x forward, y up, z to the car's left. The front
axle is at x = +1.8, the rear at -1.8, wheels of radius 0.36.

Livery in the spirit of the reference (matte navy, red, yellow), with no
names, logos or text.
"""
import math
import os

import numpy as np
from numba import njit, prange

# materials
NAVY, NAVY2, RED, YELLOW, TYRE, RIM, DARK, CARBON, HELMET, VISOR, INLET, METAL, LIGHT, PAINT, TEX = range(1, 16)
PALETTE = np.zeros((16, 3), np.float32)
PALETTE[NAVY] = (0.012, 0.020, 0.075)     # matte navy
PALETTE[NAVY2] = (0.008, 0.013, 0.045)    # darker navy panels
PALETTE[RED] = (0.60, 0.018, 0.028)
PALETTE[YELLOW] = (0.90, 0.55, 0.012)
PALETTE[TYRE] = (0.016, 0.016, 0.018)
PALETTE[RIM] = (0.030, 0.030, 0.034)
PALETTE[DARK] = (0.007, 0.007, 0.009)
PALETTE[CARBON] = (0.010, 0.010, 0.012)
PALETTE[HELMET] = (0.55, 0.55, 0.60)
PALETTE[VISOR] = (0.004, 0.004, 0.006)
PALETTE[INLET] = (0.002, 0.002, 0.003)
PALETTE[METAL] = (0.20, 0.20, 0.22)
PALETTE[LIGHT] = (0.40, 0.01, 0.01)
PALETTE[PAINT] = PALETTE[NAVY]
GLOSS = np.zeros(16, np.float32)
GLOSS[[NAVY, NAVY2]] = 0.25            # matte paint: broad, weak highlights
GLOSS[RED] = 0.35
GLOSS[YELLOW] = 0.35
GLOSS[TYRE] = 0.05
GLOSS[RIM] = 0.18
GLOSS[DARK] = 0.15
GLOSS[CARBON] = 0.45
GLOSS[HELMET] = 0.9
GLOSS[VISOR] = 1.0
GLOSS[METAL] = 0.8
GLOSS[LIGHT] = 0.5
GLOSS[PAINT] = 0.25
GLOSS[TEX] = 0.3

WHEELBASE = 3.64
TRACK = 1.58
R_WHEEL = 0.36
R_RIM = 0.235
WHEELS = np.array([   # centre x, z, half width
    [WHEELBASE / 2, TRACK / 2, 0.17], [WHEELBASE / 2, -TRACK / 2, 0.17],
    [-WHEELBASE / 2, TRACK / 2, 0.20], [-WHEELBASE / 2, -TRACK / 2, 0.20],
], np.float32)


class Mesh:
    """Grows a list of parts. Each part keeps its own vertices so its
    normals are smoothed only within itself (hard edges between parts)."""

    def __init__(self):
        self.V, self.F, self.M, self.N, self.G = [], [], [], [], []
        self.nv = 0

    def add(self, V, F, mat, smooth=True, group=0):
        V = np.asarray(V, np.float64)
        F = np.asarray(F, np.int64)
        if not smooth:   # every face its own vertices
            V = V[F].reshape(-1, 3)
            F = np.arange(len(V)).reshape(-1, 3)
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        vn = np.zeros_like(V)
        for k in range(3):
            np.add.at(vn, F[:, k], fn)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
        self.V.append(V)
        self.N.append(vn)
        self.F.append(F + self.nv)
        self.M.append(np.full(len(F), mat, np.int64) if np.isscalar(mat) else np.asarray(mat, np.int64))
        self.G.append(np.full(len(V), group, np.int64))
        self.nv += len(V)

    def arrays(self):
        return (np.concatenate(self.V).astype(np.float32), np.concatenate(self.N).astype(np.float32),
                np.concatenate(self.F).astype(np.int32), np.concatenate(self.M).astype(np.int32),
                np.concatenate(self.G).astype(np.int32))


# ------------------------------------------------------------------ shape makers

def ring(n, a, b, e=2.5, flat_bottom=0.0):
    """Points round a superellipse of half sizes a (sideways, z) and b (up, y)."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(th), np.sin(th)
    z = a * np.sign(c) * np.abs(c) ** (2 / e)
    y = b * np.sign(s) * np.abs(s) ** (2 / e)
    if flat_bottom:
        y = np.maximum(y, -b * flat_bottom)
    return z, y


def loft(sections, n=40, e=2.5, cap0=True, cap1=True, flat_bottom=0.0, z_side=0.0):
    """sections: (x, y_bottom, y_top, half_width[, z_centre]) along the body.
    Returns vertices and faces of a closed tube through them."""
    V = []
    for s in sections:
        x, yb, yt, hw = s[:4]
        zc = s[4] if len(s) > 4 else z_side
        z, y = ring(n, hw, (yt - yb) / 2, e, flat_bottom)
        V.append(np.stack([np.full(n, x), y + (yt + yb) / 2, z + zc], 1))
    V = np.concatenate(V)
    F = []
    m = len(sections)
    for i in range(m - 1):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            c, d = a + n, b + n
            F += [(a, b, d), (a, d, c)]
    V = list(V)
    for cap, i in ((cap0, 0), (cap1, m - 1)):
        if cap:
            base = len(V)
            ringv = [V[i * n + j] for j in range(n)]
            V += ringv
            V.append(np.mean(ringv, 0))
            ci = len(V) - 1
            for j in range(n):
                F.append((base + j, ci, base + (j + 1) % n))
    return np.array(V), np.array(F)


def smooth_sections(keys, n_out):
    """Catmull-Rom through key sections (each a tuple of numbers) for a smooth body."""
    K = np.array(keys, np.float64)
    P = np.concatenate([K[:1], K, K[-1:]])
    out = []
    segs = len(K) - 1
    for i in range(n_out):
        u = i / (n_out - 1) * segs
        k = min(int(u), segs - 1)
        t = u - k
        p0, p1, p2, p3 = P[k], P[k + 1], P[k + 2], P[k + 3]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    return [tuple(o) for o in out]


def box(c, h):
    c = np.asarray(c, np.float64)
    h = np.asarray(h, np.float64)
    s = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], np.float64)
    V = c + s * h
    F = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
         (3, 7, 6), (3, 6, 2), (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5)]
    return V, np.array(F)


def extrude(poly, z0, z1, axis="z"):
    """A flat outline (2D points) given thickness. axis z: poly in (x, y);
    axis y: poly in (x, z) between heights z0..z1."""
    P = np.asarray(poly, np.float64)
    n = len(P)
    V = []
    for zz in (z0, z1):
        for p in P:
            V.append((p[0], p[1], zz) if axis == "z" else (p[0], zz, p[1]))
    F = []
    for j in range(n):
        a, b = j, (j + 1) % n
        F += [(a, b, b + n), (a, b + n, a + n)]
    # caps: fan from the centroid (outlines here are star-shaped about it)
    ctr = P.mean(0)
    V.append((ctr[0], ctr[1], z0) if axis == "z" else (ctr[0], z0, ctr[1]))
    V.append((ctr[0], ctr[1], z1) if axis == "z" else (ctr[0], z1, ctr[1]))
    c0, c1 = 2 * n, 2 * n + 1
    for j in range(n):
        F += [(c0, (j + 1) % n, j), (c1, n + j, n + (j + 1) % n)]
    return np.array(V), np.array(F)


def airfoil(chord, thick, camber=0.04, n=14):
    """Outline of a wing section, leading edge at 0, trailing edge at -chord (x back)."""
    u = (1 - np.cos(np.linspace(0, np.pi, n))) / 2
    yt = 5 * thick * (0.2969 * np.sqrt(u) - 0.126 * u - 0.3516 * u ** 2 + 0.2843 * u ** 3 - 0.1036 * u ** 4)
    yc = camber * 4 * u * (1 - u)
    up = np.stack([-u * chord, (yc + yt) * chord], 1)
    lo = np.stack([-u * chord, (yc - yt) * chord], 1)
    return np.concatenate([up, lo[::-1][1:-1]])


def wing(x_le, y, span0, span1, chord, thick, angle, camber=0.05, rise=None, spoon=0.0, nz=16):
    """A wing element swept along z, tilted by `angle` (radians, nose down positive
    means trailing edge up), its height following rise(z)."""
    pr = airfoil(chord, thick, camber)
    # tilt: trailing edge (x negative) goes up by angle
    ca, sa = math.cos(angle), math.sin(angle)
    pr = np.stack([pr[:, 0] * ca + pr[:, 1] * sa, -pr[:, 0] * sa + pr[:, 1] * ca], 1)
    zs = np.linspace(span0, span1, nz)
    n = len(pr)
    V = []
    half = max(abs(span0), abs(span1))
    for z in zs:
        dy = (rise(z) if rise else 0.0) - spoon * (1 - (z / half) ** 2)
        for p in pr:
            V.append((x_le + p[0], y + p[1] + dy, z))
    F = []
    for i in range(nz - 1):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            F += [(a, b, b + n), (a, b + n, a + n)]
    for i, flip in ((0, False), (nz - 1, True)):
        ringv = V[i * n:(i + 1) * n]
        base = len(V)
        V += ringv
        V.append(tuple(np.mean(ringv, 0)))
        ci = len(V) - 1
        for j in range(n):
            f = (base + j, ci, base + (j + 1) % n)
            F.append(f[::-1] if flip else f)
    return np.array(V), np.array(F)


def tube(path, r, n=8, flat=1.0):
    """A thin tube along a polyline; flat < 1 squashes it (aero wishbones)."""
    P = np.asarray(path, np.float64)
    V = []
    for i in range(len(P)):
        t = P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]
        t /= np.linalg.norm(t)
        a = np.cross(t, (0, 1, 0)) if abs(t[1]) < 0.9 else np.cross(t, (1, 0, 0))
        a /= np.linalg.norm(a)
        b = np.cross(t, a)
        for j in range(n):
            th = 2 * np.pi * j / n
            V.append(P[i] + r * (np.cos(th) * a + flat * np.sin(th) * b))
    F = []
    for i in range(len(P) - 1):
        for j in range(n):
            a_, b_ = i * n + j, i * n + (j + 1) % n
            F += [(a_, b_, b_ + n), (a_, b_ + n, a_ + n)]
    return np.array(V), np.array(F)


def revolve(profile, n=48):
    """profile: (radius, axial) points; turned round the z axis (the axle)."""
    V = []
    P = np.asarray(profile, np.float64)
    for i in range(n):
        th = 2 * np.pi * i / n
        for r, w in P:
            V.append((r * math.cos(th), r * math.sin(th), w))
    m = len(P)
    F = []
    for i in range(n):
        i2 = (i + 1) % n
        for j in range(m - 1):
            a, b = i * m + j, i * m + j + 1
            c, d = i2 * m + j, i2 * m + j + 1
            F += [(a, c, d), (a, d, b)]
    return np.array(V), np.array(F)


def chaikin(P, k=3):
    """Corner cutting on an open polyline (ends kept): same count in, same count out."""
    P = np.asarray(P, np.float64)
    for _ in range(k):
        Q = [P[0]]
        for a, b in zip(P[:-1], P[1:]):
            Q += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
        Q.append(P[-1])
        P = np.array(Q)
    return P


def body_section(ys, ws, yp, wp, yu, wf, yb=0.075):
    """Right half (z >= 0) of the car's cross-section behind the cockpit, top
    centre round to bottom centre: the spine, the sidepod's flat top deck and
    rounded outer edge, then the undercut sweeping in to the floor."""
    c = [(0.0, ys), (0.6 * ws, ys), (ws, ys - 0.05), (ws + 0.3 * (wp - ws), yp + 0.02),
         (wp - 0.05, yp), (wp, yp - 0.06), (wp, max(yu, yb + 0.01) + 0.4 * max(yp - 0.06 - yu, 0) * 0.3),
         (wp - 0.02, yu), (wf + 0.25 * (wp - wf), yb + 0.35 * (yu - yb)), (wf, yb), (0.0, yb)]
    return chaikin(c, 3)


def loft_profiles(xs, halves):
    """Closed, mirrored tube through right-half profiles at stations xs."""
    rings = []
    for x, h in zip(xs, halves):
        full = np.concatenate([h, (h * np.array([-1, 1]))[::-1][1:-1]])   # right half then left half
        rings.append(np.stack([np.full(len(full), x), full[:, 1], full[:, 0]], 1))
    n = len(rings[0])
    V = list(np.concatenate(rings))
    F = []
    for i in range(len(rings) - 1):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            F += [(a, b, b + n), (a, b + n, a + n)]
    caps = []
    for i in (0, len(rings) - 1):
        base = len(V)
        ringv = rings[i]
        V += list(ringv)
        V.append(ringv.mean(0))
        ci = len(V) - 1
        for j in range(n):
            f = (base + j, ci, base + (j + 1) % n)
            F.append(f if i == 0 else f[::-1])
        caps.append((base, ci))
    return np.array(V), np.array(F)


def mirror_z(V, F):
    V2 = V * np.array([1, 1, -1])
    return V2, F[:, ::-1]


# ------------------------------------------------------------------ the car

def build():
    m = Mesh()
    both = lambda VF, mat, **k: (m.add(*VF, mat, **k), m.add(*mirror_z(*VF), mat, **k))

    # monocoque and nose: one smooth body from the cockpit back to the nose tip
    keys = [  # x, y bottom, y top, half width
        (-0.40, 0.10, 0.66, 0.40),
        (0.10, 0.10, 0.63, 0.40),
        (0.70, 0.11, 0.66, 0.34),
        (1.30, 0.15, 0.62, 0.26),
        (1.90, 0.18, 0.52, 0.18),
        (2.45, 0.15, 0.40, 0.12),
        (2.85, 0.11, 0.30, 0.085),
        (3.05, 0.10, 0.24, 0.055),
    ]
    V, F = loft(smooth_sections(keys, 30), n=36, e=2.6)
    # the nose, last third, in yellow-tipped navy: material per face by x
    m.add(V, F, PAINT)   # livery is painted per pixel (see livery())

    # cockpit opening (a dark recess drawn as a thin plate just below the rim) and the driver's helmet
    V, F = loft([(x, 0.58, 0.64, hw) for x, hw in ((-0.25, 0.26), (0.2, 0.28), (0.62, 0.20), (0.78, 0.05))], n=24, e=3)
    m.add(V, F, INLET)
    V, F = loft(smooth_sections([(0.12, 0.62, 0.70, 0.02), (0.20, 0.60, 0.84, 0.12), (0.30, 0.61, 0.87, 0.135),
                                 (0.42, 0.63, 0.84, 0.12), (0.52, 0.68, 0.76, 0.05)], 12), n=24, e=2.0)
    xs = V[F].mean(1)[:, 0]
    ys = V[F].mean(1)[:, 1]
    m.add(V, F, np.where((xs > 0.36) & (ys > 0.73) & (ys < 0.80), VISOR, HELMET))

    # engine cover with the airbox over the driver's head
    keys = [
        (0.06, 0.62, 0.99, 0.12),
        (-0.20, 0.40, 0.97, 0.20),
        (-0.70, 0.18, 0.86, 0.29),
        (-1.20, 0.15, 0.70, 0.27),
        (-1.70, 0.16, 0.52, 0.17),
        (-2.12, 0.20, 0.40, 0.08),
    ]
    V, F = loft(smooth_sections(keys, 24), n=36, e=2.4)
    m.add(V, F, PAINT)
    # airbox mouth
    V, F = loft([(0.07, 0.80, 0.97, 0.09), (0.09, 0.81, 0.96, 0.08)], n=20, e=3)
    m.add(V, F, INLET)
    # shark fin
    fin = [(-0.35, 0.93), (-0.9, 0.86), (-1.75, 0.60), (-1.75, 0.52), (-1.0, 0.70), (-0.35, 0.88)]
    m.add(*extrude(fin, -0.008, 0.008), NAVY, smooth=False)

    # sidepods and the body behind the cockpit as ONE surface: a wide inlet up
    # front, a flat deck that ramps down toward the rear, a deep undercut
    # beneath, and the coke-bottle taper into the gearbox
    st = [  # x, spine top, spine half width, pod top, pod half width, pod lower edge, floor half width
        (1.06, 0.62, 0.30, 0.60, 0.66, 0.42, 0.36),
        (0.98, 0.63, 0.30, 0.62, 0.72, 0.40, 0.35),
        (0.80, 0.64, 0.30, 0.62, 0.76, 0.37, 0.34),
        (0.35, 0.64, 0.30, 0.60, 0.77, 0.31, 0.32),
        (-0.20, 0.62, 0.28, 0.54, 0.72, 0.24, 0.30),
        (-0.75, 0.56, 0.26, 0.45, 0.60, 0.17, 0.28),
        (-1.25, 0.47, 0.22, 0.36, 0.44, 0.13, 0.25),
        (-1.70, 0.38, 0.16, 0.29, 0.27, 0.11, 0.18),
        (-2.05, 0.33, 0.09, 0.29, 0.11, 0.13, 0.09),
    ]
    st = smooth_sections(st, 26)
    xs = [r[0] for r in st]
    halves = [body_section(*r[1:]) for r in st]
    V, F = loft_profiles(xs, halves)
    c = V[F].mean(1)
    # the front face is the radiator inlet, dark where it is not covered by the monocoque
    inlet = (c[:, 0] > 1.04) & (np.abs(c[:, 2]) > 0.30) & (c[:, 1] > 0.38)
    m.add(V, F, np.where(inlet, INLET, PAINT))

    # floor, with its edge, and the diffuser
    floor = [(1.45, 0.30), (1.10, 0.62), (0.80, 0.80), (-1.30, 0.80), (-1.45, 0.62), (-2.05, 0.55),
             (-2.05, -0.55), (-1.45, -0.62), (-1.30, -0.80), (0.80, -0.80), (1.10, -0.62), (1.45, -0.30)]
    m.add(*extrude(floor, 0.035, 0.07, axis="y"), CARBON, smooth=False)
    m.add(*extrude([(0.8, 0.80), (-1.3, 0.80), (-1.3, 0.78), (0.8, 0.78)], 0.07, 0.11, axis="y"), CARBON,
          smooth=False)
    m.add(*extrude([(0.8, -0.78), (-1.3, -0.78), (-1.3, -0.80), (0.8, -0.80)], 0.07, 0.11, axis="y"), CARBON,
          smooth=False)
    dif = [(-1.6, 0.06), (-2.12, 0.30), (-2.12, 0.33), (-1.6, 0.09)]
    for z in (-0.5, -0.25, 0.0, 0.25, 0.5):
        m.add(*extrude(dif, z - 0.008, z + 0.008), CARBON, smooth=False)
    V = np.array([(-1.6, 0.06, -0.52), (-1.6, 0.06, 0.52), (-2.12, 0.30, 0.52), (-2.12, 0.30, -0.52)])
    m.add(V, np.array([(0, 1, 2), (0, 2, 3)]), CARBON, smooth=False)

    # front wing: main plane and three flaps rising toward the tips, end plates
    rise = lambda z: 0.045 * max(0.0, (abs(z) - 0.25) / 0.7) ** 2
    m.add(*wing(3.15, 0.085, -0.97, 0.97, 0.36, 0.08, 0.05, rise=lambda z: 0.03 * max(0.0, (abs(z) - 0.3) / 0.65) ** 2),
          NAVY)
    for k, (xle, y, ang) in enumerate(((2.86, 0.135, 0.30), (2.74, 0.185, 0.50), (2.63, 0.245, 0.70))):
        mat = RED if k == 2 else NAVY2
        span = 0.97 - 0.02 * k
        V, F = wing(xle, y, 0.16, span, 0.17 - 0.02 * k, 0.07, ang, rise=lambda z, k=k: rise(z) * (1 + 0.4 * k))
        both((V, F), mat)
    ep = [(3.17, 0.04), (3.17, 0.20), (2.95, 0.33), (2.55, 0.36), (2.50, 0.30), (2.62, 0.06)]
    both((extrude(ep, 0.965, 0.985)), NAVY, smooth=False)
    # the nose's two pylons down to the main plane
    for z in (-0.06, 0.06):
        m.add(*extrude([(2.95, 0.10), (2.70, 0.10), (2.72, 0.17), (2.95, 0.15)], z - 0.006, z + 0.006), NAVY2,
              smooth=False)

    # rear wing: spoon main plane, steep flap, curved end plates, beam wing, pylon, DRS pod
    m.add(*wing(-2.20, 0.82, -0.50, 0.50, 0.34, 0.09, 0.25, spoon=0.05), NAVY)
    m.add(*wing(-2.38, 0.90, -0.50, 0.50, 0.20, 0.08, 0.75, spoon=0.03), RED)
    rep = [(-2.16, 0.58), (-2.16, 0.90), (-2.24, 1.00), (-2.42, 1.03), (-2.58, 0.97), (-2.60, 0.66), (-2.44, 0.56)]
    both((extrude(rep, 0.505, 0.525)), NAVY, smooth=False)
    m.add(*wing(-2.22, 0.44, -0.40, 0.40, 0.18, 0.08, 0.2), CARBON)
    m.add(*wing(-2.36, 0.50, -0.40, 0.40, 0.14, 0.08, 0.5), CARBON)
    m.add(*extrude([(-2.18, 0.30), (-2.18, 0.80), (-2.34, 0.82), (-2.34, 0.30)], -0.015, 0.015), CARBON,
          smooth=False)
    V, F = loft([(-2.40, 0.95, 1.01, 0.025), (-2.48, 0.95, 1.01, 0.025), (-2.50, 0.96, 1.00, 0.018)], n=12, e=2)
    m.add(V, F, NAVY2)
    # rain light under the wing
    m.add(*box((-2.44, 0.45, 0.0), (0.02, 0.03, 0.05)), LIGHT, smooth=False)
    # gearbox fairing between the cover and the light
    V, F = loft([(-1.95, 0.20, 0.38, 0.09), (-2.25, 0.25, 0.42, 0.06), (-2.42, 0.36, 0.48, 0.04)], n=16, e=2.5)
    m.add(V, F, CARBON)

    # halo: centre pillar and the hoop round the cockpit
    m.add(*tube([(1.02, 0.60, 0), (0.98, 0.70, 0), (0.88, 0.79, 0)], 0.03, n=10), NAVY2)
    hoop = []
    for th in np.linspace(-2.45, 2.45, 33):
        x = 0.36 + 0.52 * math.cos(th)
        z = 0.30 * math.sin(th)
        y = 0.80 + 0.02 * math.cos(th) - (0.10 if abs(th) > 2.2 else 0.0) * (abs(th) - 2.2) / 0.25
        hoop.append((x, y, z))
    m.add(*tube(hoop, 0.028, n=10), NAVY2)

    # mirrors on stalks
    for s in (1, -1):
        m.add(*tube([(0.66, 0.60, 0.33 * s), (0.68, 0.74, 0.47 * s)], 0.012, n=6), CARBON)
        V, F = loft([(0.72, 0.73, 0.80, 0.07, 0.50 * s), (0.64, 0.73, 0.80, 0.07, 0.50 * s)], n=16, e=3)
        m.add(V, F, NAVY)
        # the mirror glass on its back face
        m.add(*box((0.635, 0.765, 0.50 * s), (0.004, 0.028, 0.06)), METAL, smooth=False)

    # suspension: wishbones, push/pull rods, track rods, from the chassis to each upright
    for s in (1, -1):
        zf = TRACK / 2 - 0.14
        # front: upper and lower wishbones, a pushrod
        for y0, y1 in ((0.44, 0.50), (0.24, 0.20)):
            for xa in (1.45, 2.05):
                m.add(*tube([(xa, y0, 0.22 * s), (1.80, y1, zf * s)], 0.016, n=6, flat=0.35), CARBON)
        m.add(*tube([(1.75, 0.55, 0.20 * s), (1.80, 0.22, zf * s)], 0.014, n=6), CARBON)
        m.add(*tube([(1.95, 0.36, 0.20 * s), (1.92, 0.33, zf * s)], 0.010, n=6), CARBON)
        # rear
        zr = TRACK / 2 - 0.16
        for y0, y1 in ((0.38, 0.46), (0.20, 0.18)):
            for xa in (-1.35, -2.05):
                m.add(*tube([(xa, y0, 0.18 * s), (-1.80, y1, zr * s)], 0.016, n=6, flat=0.35), CARBON)
        m.add(*tube([(-1.60, 0.20, 0.16 * s), (-1.80, 0.46, zr * s)], 0.013, n=6), CARBON)
        # brake ducts at each upright
        for xw, zz in ((1.80, zf), (-1.80, zr)):
            V, F = loft([(xw + 0.16, 0.20, 0.52, 0.035, zz * s), (xw - 0.16, 0.20, 0.52, 0.035, zz * s)], n=12,
                        e=3)
            m.add(V, F, CARBON)

    body = m.arrays()

    # wheels: a tyre (rounded, low profile) and a dished rim with a cover, round the z axis at the origin
    wheels = []
    for wx, wz, hw in WHEELS:
        R, r0 = R_WHEEL, R_RIM
        # from rim at -hw*0.92, bulging out, round shoulder, flat tread, mirror
        pts = [(r0, -hw * 0.90), (r0 + 0.03, -hw * 1.0), (r0 + 0.07, -hw * 1.02), (R - 0.035, -hw * 0.98),
               (R - 0.012, -hw * 0.90), (R, -hw * 0.75), (R, hw * 0.75), (R - 0.012, hw * 0.90),
               (R - 0.035, hw * 0.98), (r0 + 0.07, hw * 1.02), (r0 + 0.03, hw * 1.0), (r0, hw * 0.90)]
        V, F = revolve(pts, n=56)
        tyre = (V, F)
        # rims, both faces: a shallow dish to the hub, a hub cap
        rim = [(r0, hw * 0.90), (r0 - 0.02, hw * 0.88), (0.11, hw * 0.70), (0.05, hw * 0.74), (0.0, hw * 0.74)]
        Vr, Fr = revolve(rim, n=40)
        Vr2, Fr2 = revolve([(p[0], -p[1]) for p in rim], n=40)
        Fr2 = Fr2[:, ::-1]
        wheels.append((tyre, (Vr, Fr), (Vr2, Fr2)))
    wm = Mesh()
    for wi, (tyre, r1, r2) in enumerate(wheels):
        wm.add(*tyre, TYRE, group=wi)
        wm.add(*r1, RIM, group=wi)
        wm.add(*r2, RIM, group=wi)
    return body, wm.arrays()


BODY, WHEEL = build()
# per-vertex texture coordinates and which colour map (-1: none)
BODY_UV = np.zeros((len(BODY[0]), 3), np.float32)
BODY_UV[:, 2] = -1
TEX_MAPS = None


def _use_model(folder):
    """Replace the hand-built body with a real car model (see rb19.py); the
    wheels stay ours, since the game model leaves them to the game."""
    global BODY, BODY_UV, TEX_MAPS
    import rb19
    m = rb19.build(folder, sharp=os.environ.get("F1_LIVERY", "sharp") == "sharp")
    P, Nn, T = m["P"], m["N"], m["T"]
    names = [str(n) for n in m["names"]]
    obj = m["tri_obj"]
    mat = np.full(len(T), TEX, np.int32)
    for i, n in enumerate(names):
        if n == "rear_light_on":
            mat[obj == i] = LIGHT
    # each triangle its own vertices are not needed: the model already splits them at hard edges
    texid = np.full(len(P), -1, np.float32)
    texid[T.ravel()] = np.repeat(m["tri_mat"], 3)
    uv = np.concatenate([m["UV"], texid[:, None]], 1).astype(np.float32)
    BODY = (P.astype(np.float32), Nn.astype(np.float32), T.astype(np.int32), mat, np.zeros(len(P), np.int32))
    BODY_UV = uv
    TEX_MAPS = m["maps"]


_MODEL = os.environ.get("F1_MODEL", "/mnt/project-files/f1-video/model")
if _MODEL and os.path.isdir(_MODEL) and any(f.endswith(".gp4") for f in os.listdir(_MODEL)):
    _use_model(_MODEL)


def wheel_vertices(steer):
    """Wheel vertices and normals in the car frame (fronts turned by `steer`)."""
    V, N, F, M, G = WHEEL
    Vo = np.empty_like(V)
    No = np.empty_like(N)
    for wi in range(4):
        sel = G == wi
        wx, wz, _ = WHEELS[wi]
        st = steer if wi < 2 else 0.0
        c, s = math.cos(st), math.sin(st)
        # turn about y: x' = x c + z s, z' = -x s + z c
        v = V[sel]
        n = N[sel]
        Vo[sel, 0] = v[:, 0] * c + v[:, 2] * s + wx
        Vo[sel, 1] = v[:, 1] + R_WHEEL
        Vo[sel, 2] = -v[:, 0] * s + v[:, 2] * c + wz
        No[sel, 0] = n[:, 0] * c + n[:, 2] * s
        No[sel, 1] = n[:, 1]
        No[sel, 2] = -n[:, 0] * s + n[:, 2] * c
    return Vo, No


# ------------------------------------------------------------------ rasteriser

@njit(parallel=True, fastmath=True)
def rasterize(sx, sy, sz, attr, tris, mats, W, H, bands, zbuf, out_attr, out_mat):
    """Draws triangles (screen x, y, view depth per vertex) with a z-buffer,
    sampling at pixel centres, and interpolates per-vertex attributes with
    perspective correction. Rows are split into bands, one per thread."""
    na = attr.shape[1]
    T = tris.shape[0]
    rows_per = (H + bands - 1) // bands
    for b in prange(bands):
        r0 = b * rows_per
        r1 = min(H, r0 + rows_per)
        for t in range(T):
            i0, i1, i2 = tris[t, 0], tris[t, 1], tris[t, 2]
            z0, z1, z2 = sz[i0], sz[i1], sz[i2]
            if z0 < 0.1 or z1 < 0.1 or z2 < 0.1:
                continue
            x0, y0, x1, y1, x2, y2 = sx[i0], sy[i0], sx[i1], sy[i1], sx[i2], sy[i2]
            ymin = max(int(math.floor(min(y0, min(y1, y2)) - 0.5)), r0)
            ymax = min(int(math.ceil(max(y0, max(y1, y2)) - 0.5)), r1 - 1)
            if ymin > ymax:
                continue
            xmin = max(int(math.floor(min(x0, min(x1, x2)) - 0.5)), 0)
            xmax = min(int(math.ceil(max(x0, max(x1, x2)) - 0.5)), W - 1)
            if xmin > xmax:
                continue
            area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if abs(area) < 1e-12:
                continue
            ia = 1.0 / area
            w0i, w1i, w2i = 1.0 / z0, 1.0 / z1, 1.0 / z2
            for py in range(ymin, ymax + 1):
                fy = py + 0.5
                for px in range(xmin, xmax + 1):
                    fx = px + 0.5
                    l0 = ((x1 - fx) * (y2 - fy) - (x2 - fx) * (y1 - fy)) * ia
                    l1 = ((x2 - fx) * (y0 - fy) - (x0 - fx) * (y2 - fy)) * ia
                    l2 = 1.0 - l0 - l1
                    if l0 < 0 or l1 < 0 or l2 < 0:
                        continue
                    iw = l0 * w0i + l1 * w1i + l2 * w2i
                    z = 1.0 / iw
                    if z >= zbuf[py, px]:
                        continue
                    zbuf[py, px] = z
                    q0, q1, q2 = l0 * w0i * z, l1 * w1i * z, l2 * w2i * z
                    for a in range(na):
                        out_attr[py, px, a] = q0 * attr[i0, a] + q1 * attr[i1, a] + q2 * attr[i2, a]
                    out_mat[py, px] = mats[t]


def livery(q):
    """Base colour of painted panels at car-frame points q (N x 3): matte navy
    with red and yellow sweeps, no names, numbers or logos."""
    x, y, z = q[:, 0], q[:, 1], np.abs(q[:, 2])
    col = np.broadcast_to(PALETTE[NAVY], q.shape).copy()
    red = np.zeros(len(q), bool)
    yel = np.zeros(len(q), bool)
    # nose: yellow tip, a red flash along its top
    yel |= x > 2.80
    red |= (x > 1.35) & (x < 2.62) & (y > np.interp(x, [1.35, 2.62], [0.56, 0.35])) & (z < 0.16)
    # engine cover flank: a big red sweep that rises forward, a yellow block ahead of it
    top = np.interp(x, [-1.9, -1.2, -0.5, 0.0], [0.42, 0.63, 0.82, 0.92])
    cover = (z > 0.07) & (z < 0.30) & (y > 0.40)
    red |= cover & (x < -0.48) & (x > -1.85) & (y < top) & (y > top - 0.20)
    # a slanted yellow band ahead of the red sweep
    sl = x + 0.55 * (y - 0.70)
    yel |= cover & (sl <= -0.30) & (sl >= -0.42) & (y > 0.58) & (y < 0.92)
    # sidepods: a red wedge low down, a thin yellow line above it
    pod = z > 0.30
    rt = np.interp(x, [-1.5, -0.4, 0.5, 1.0], [0.19, 0.29, 0.37, 0.41])
    red |= pod & (y < rt) & (y > 0.15) & (x > -1.5) & (x < 0.99)
    yel |= pod & (y >= rt) & (y < rt + 0.03) & (x > -1.2) & (x < 0.97)
    col[red] = PALETTE[RED]
    col[yel] = PALETTE[YELLOW]
    gl = np.where(red | yel, GLOSS[RED], GLOSS[NAVY])
    return col, gl
