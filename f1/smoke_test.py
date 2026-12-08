"""Smoke test clip: the stand-in car doing doughnuts at night, smoke off the
rear tyres, rendered and turned into text characters.

  python3 smoke_test.py --out clip.mp4 --seconds 5 --fps 30 --size 1920x1080 --cell 6x12
  python3 smoke_test.py --stills 0,2.5,4.9 --out still   (PNG stills, raw render beside them)
"""
import argparse
import math
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from asciify import Asciifier
from car import Car, BOXES, WHEELS, R_WHEEL, PALETTE, GLOSS, TYRE, RIM, DARK, raycast_car
from render import Camera, march, sprites, upsample, aces, value_noise, detail_noise
from smoke import Smoke

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="smoke_test.mp4")
ap.add_argument("--seconds", type=float, default=5)
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--size", default="1920x1080")
ap.add_argument("--cell", default="6x12")
ap.add_argument("--stills", default="")
ap.add_argument("--preroll", type=float, default=3.0)
ap.add_argument("--exposure", type=float, default=0.75)
ap.add_argument("--raw", action="store_true", help="the clip without the characters")
args = ap.parse_args()

W, H = map(int, args.size.split("x"))
CW, CH = map(int, args.cell.split("x"))
FPS = args.fps
SUB = max(1, round(60 / FPS))     # the simulation runs at 60 steps a second
DT = 1.0 / (FPS * SUB)

cam = Camera(pos=(0.0, 1.05, 17.5), target=(0.0, 1.55, 0.0), hfov_deg=42, W=W, H=H)
car = Car()
smoke = Smoke()
asc = Asciifier(W, H, CW, CH, haze=0.35, glow=0.3)
PIVOT = np.array([0.6, 0.0, 0.4], np.float32)

# lights (linear)
KEY = (2.0, 1.95, 1.85)
FILL = (0.16, 0.17, 0.22)
BACK = (0.5, 0.07, 0.05)
AMB = (0.035, 0.035, 0.05)
TAIL = (3.5, 0.06, 0.03)
L_KEY = np.array([0.25, 1.0, 0.55], np.float32); L_KEY /= np.linalg.norm(L_KEY)
L_BACK = np.array([0.0, 0.45, -1.0], np.float32); L_BACK /= np.linalg.norm(L_BACK)

# rubber laid down on the track: a texture over x, z in [-12, 12]
MARK_N = 1024
MARK_EXT = 12.0
marks = np.zeros((MARK_N, MARK_N), np.float32)


def lay_rubber(points, strength, radius_m):
    r = int(radius_m / (2 * MARK_EXT) * MARK_N) + 1
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disc = np.exp(-(xx ** 2 + yy ** 2) / (0.5 * r * r)).astype(np.float32) * strength
    for p in points:
        i = int((p[0] + MARK_EXT) / (2 * MARK_EXT) * MARK_N)
        j = int((p[2] + MARK_EXT) / (2 * MARK_EXT) * MARK_N)
        if r <= i < MARK_N - r and r <= j < MARK_N - r:
            sl = marks[j - r:j + r + 1, i - r:i + r + 1]
            np.minimum(sl + disc * (1 - sl), 1.0, out=sl)


def sim_step(t):
    car.doughnut(t, PIVOT, period=2.1, direction=1)
    rc = car.rear_contacts()
    vel_pts = car.point_vel(rc)
    back = -car.fwd()
    n_per = int(round(1600 * DT))
    for k in range(2):
        # the spinning tyre throws its smoke back and up; the car's own swing carries it sideways
        v0 = vel_pts[k] * 0.55 + back * 7.5 + np.array([0, 1.5, 0], np.float32)
        smoke.emit(n_per, rc[k] + np.array([0, 0.12, 0], np.float32), v0, spread=1.4, life=2.2,
                   mass=0.85 / 1600.0, radius=0.12)
    smoke.step(DT, car)
    lay_rubber(rc, 0.06, 0.18)
    fc = car.to_world(np.array([[1.8, 0, 0.8], [1.8, 0, -0.8]], np.float32))
    lay_rubber(fc, 0.01, 0.15)


def ground_and_sky(dirs, t_ground, shadow_col):
    """Shaded asphalt where the rays hit the ground, the night sky elsewhere."""
    o = cam.pos
    p = o + dirs * np.minimum(t_ground, 1e4)[..., None]
    x, z = p[..., 0], p[..., 2]
    hit = t_ground < 1e29
    # sky: dark with a red glow low down from the fireworks
    e = dirs[..., 1]
    sky = np.zeros(dirs.shape, np.float32)
    sky[...] = (0.004, 0.005, 0.012)
    glow = np.exp(-((e - 0.09) / 0.07) ** 2)[..., None]
    sky += glow * np.array([0.06, 0.005, 0.004], np.float32) * (0.75 + 0.25 * value_noise(dirs[..., 0] * 9, e * 9, 3)[..., None])
    # asphalt: grain at two sizes
    n = 0.6 * value_noise(x * 7, z * 7, 1) + 0.4 * value_noise(x * 37, z * 37, 2)
    alb = 0.055 * (0.6 + 0.8 * n)
    # painted lines: two edges of the track and a dashed one between
    line = (np.abs(z - 4.6) < 0.09) | (np.abs(z + 4.8) < 0.09) | ((np.abs(z + 0.6) < 0.06) & (np.mod(x, 4.0) < 2.2))
    line |= (np.abs(x + 7.0) < 0.07) & (z > -4.8) & (z < 4.6)
    alb = np.where(line, 0.55, alb)
    # rubber
    mi = np.clip(((x + MARK_EXT) / (2 * MARK_EXT) * MARK_N).astype(np.int64), 0, MARK_N - 1)
    mj = np.clip(((z + MARK_EXT) / (2 * MARK_EXT) * MARK_N).astype(np.int64), 0, MARK_N - 1)
    inside = (np.abs(x) < MARK_EXT) & (np.abs(z) < MARK_EXT)
    rub = np.where(inside, marks[mj, mi], 0)
    alb = alb * (1 - 0.8 * rub)
    # light: floodlights (in the smoke's shadow), the tail light's red pool, a little red from the sky
    sh = sample_shadow(shadow_col, x, z)
    pool = np.exp(-((x * x + (z + 2) ** 2) / (22.0 ** 2)))
    irr = (np.array(KEY, np.float32) * 0.45 * (pool * sh)[..., None]
           + np.array(AMB, np.float32) + np.array([0.08, 0.01, 0.008], np.float32))
    tl = car.tail_light()
    d2 = (x - tl[0]) ** 2 + (z - tl[2]) ** 2 + tl[1] ** 2
    irr += np.array(TAIL, np.float32) * 0.35 / (1 + d2 / 0.6)[..., None]
    col = alb[..., None] * irr
    # far ground sinks into the dark
    fog = np.exp(-np.maximum(t_ground - 18, 0) / 25.0)[..., None]
    col = col * fog + sky * (1 - fog)
    return np.where(hit[..., None], col, sky).astype(np.float32)


def sample_shadow(shadow_col, x, z):
    o, h = smoke.o, smoke.h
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


def shade_car(dirs, t, n, m, uv):
    p = cam.pos + dirs * np.minimum(t, 1e4)[..., None]
    base = PALETTE[m]
    # the sidewall: a red ring, a dark hub
    side = (m == TYRE) & (uv[..., 0] < 0.999)
    ring = side & (uv[..., 0] > 0.70) & (uv[..., 0] < 0.80)
    hub = side & (uv[..., 0] < 0.42)
    base = np.where(ring[..., None], PALETTE[RIM], base)
    base = np.where(hub[..., None], np.array([0.05, 0.05, 0.055], np.float32), base)
    gloss = GLOSS[m]
    nk = np.clip(n @ L_KEY, 0, 1)
    nb = np.clip(n @ L_BACK, 0, 1)
    nv = np.clip(-(n * dirs).sum(-1), 0, 1)
    up = np.clip(n[..., 1], 0, 1)
    col = base * (np.array(KEY, np.float32) * 0.55 * nk[..., None] + np.array(FILL, np.float32) * 0.6 * nv[..., None]
                  + np.array(AMB, np.float32) * (0.5 + up)[..., None])
    # red light of the sky catches the edges facing away from us
    col += base * np.array(BACK, np.float32) * 0.6 * nb[..., None] + np.array(BACK, np.float32) * 0.05 * (nb ** 4)[..., None]
    # floodlight highlights
    hv = L_KEY[None, None, :] - dirs
    hv /= np.linalg.norm(hv, axis=-1, keepdims=True)
    spec = np.clip((n * hv).sum(-1), 0, 1) ** 45 * gloss * 1.6
    fres = (1 - nv) ** 4 * gloss * 0.25
    col += (spec + fres)[..., None] * np.array([0.9, 0.9, 1.0], np.float32)
    # the tail light's red on the rear of the car
    tl = car.tail_light()
    d2 = ((p - tl) ** 2).sum(-1)
    col += base * np.array(TAIL, np.float32) * 2.0 / (1 + d2 / 0.08)[..., None]
    return col.astype(np.float32)


def surfaces(dirs):
    """Distances to the car and the ground along each ray, and the car's hit details."""
    Hh, Ww = dirs.shape[:2]
    t_car = np.empty((Hh, Ww), np.float32)
    n_car = np.zeros((Hh, Ww, 3), np.float32)
    m_car = np.zeros((Hh, Ww), np.int64)
    uv = np.zeros((Hh, Ww, 2), np.float32)
    raycast_car(cam.pos, dirs, car.center.astype(np.float32), math.cos(car.heading), math.sin(car.heading),
                BOXES, WHEELS, R_WHEEL, car.steer, t_car, n_car, m_car, uv)
    dy = dirs[..., 1]
    t_g = np.where(dy < -1e-4, -cam.pos[1] / np.minimum(dy, -1e-4), 1e30).astype(np.float32)
    return t_car, n_car, m_car, uv, t_g


NOISE = detail_noise()
DIRS = cam.rays(W, H)
DIRS_LO = cam.rays(W // 2, H // 2)


def frame(index):
    light = smoke.lit(tuple(1.5 * k for k in KEY), FILL, BACK, AMB, car.tail_light(), TAIL, 0.9)
    shadow_col = np.exp(-smoke.sigma * smoke.h * smoke.rho.sum(axis=1)).astype(np.float32)
    shadow_col = 0.25 + 0.75 * shadow_col
    t_car, n_car, m_car, uv, t_g = surfaces(DIRS)
    t_surf = np.minimum(t_car, t_g)
    col = ground_and_sky(DIRS, t_g, shadow_col)
    on_car = t_car < t_g
    col = np.where(on_car[..., None], shade_car(DIRS, t_car, n_car, m_car, uv), col)
    # view depth of each pixel's surface, for the particles
    zsurf = (t_surf * (DIRS @ cam.fwd)).astype(np.float32)
    D = np.zeros((H, W), np.float32)
    Z = np.zeros((H, W), np.float32)
    C = np.zeros((H, W, 3), np.float32)
    s = smoke
    sprites(s.pos, s.age, s.life, s.mass, s.mass0, s.alive, light, s.o[0], s.o[1], s.o[2], s.h, s.sigma,
            cam.pos, cam.fwd, cam.right, cam.up, cam.focal, W, H, zsurf, D, Z, C)
    Tp = np.exp(-D)
    Lp = (1 - Tp)[..., None] * C / np.maximum(D, 1e-6)[..., None]
    # the smoke box, at half size
    lt_car, _, _, _, lt_g = surfaces(DIRS_LO)
    lt_surf = np.minimum(lt_car, lt_g)
    D2 = D.reshape(H // 2, 2, W // 2, 2).sum((1, 3))
    Z2 = Z.reshape(H // 2, 2, W // 2, 2).sum((1, 3))
    zsplit = np.where(D2 > 0.02, Z2 / np.maximum(D2, 1e-6), 1e30)
    tsplit = (zsplit / (DIRS_LO @ cam.fwd)).astype(np.float32)
    Hl, Wl = H // 2, W // 2
    Lf = np.zeros((Hl, Wl, 3), np.float32)
    Lb = np.zeros((Hl, Wl, 3), np.float32)
    Tf = np.zeros((Hl, Wl), np.float32)
    Tb = np.zeros((Hl, Wl), np.float32)
    march(cam.pos, DIRS_LO, lt_surf, tsplit, s.rho, light, s.o[0], s.o[1], s.o[2], s.h, s.sigma,
          s.h * 0.7, index, Lf, Tf, Lb, Tb, NOISE, 64 / 3.0,
          np.array([-0.5 * index / FPS * 64 / 3.0 * smoke.wind[0], -0.25 * index / FPS * 64 / 3.0, 0.0], np.float32), 0.75)
    lo = np.concatenate([Lf, Tf[..., None], Lb, Tb[..., None]], -1)
    hi = np.empty((H, W, 8), np.float32)
    upsample(lo, lt_surf, t_surf, hi, 6.0)
    Lf, Tf, Lb, Tb = hi[..., 0:3], hi[..., 3:4], hi[..., 4:7], hi[..., 7:8]
    out = Lf + Tf * (Lp + Tp[..., None] * (Lb + Tb * col))
    # the tail light itself, with its bloom, seen through whatever smoke is in front
    tl = car.tail_light()
    sx, sy, sz = cam.project(tl)
    rear_vis = float(car.fwd() @ (cam.pos - tl)) < 0.3  # it faces backwards
    if 0 <= sx < W and 0 <= sy < H and rear_vis:
        yy, xx = np.mgrid[0:H, 0:W]
        d2 = (xx - sx) ** 2 + (yy - sy) ** 2
        r0 = 2.2 * W / 1920
        blink = 0.75 + 0.25 * math.sin(index / FPS * 2 * math.pi * 4) ** 2
        bloom = (np.exp(-d2 / (r0 * r0)) * 6 + np.exp(-d2 / (r0 * 9) ** 2) * 0.5) * blink
        trans = (Tf * Tp[..., None] * Tb)[..., 0]
        out += (bloom * trans)[..., None] * np.array([1.0, 0.04, 0.02], np.float32)
    out = aces(out * args.exposure)
    return (out ** (1 / 2.2)).astype(np.float32)


def run():
    t = 0.0
    t_start = time.time()
    steps = int(args.preroll / DT)
    for _ in range(steps):
        sim_step(t)
        t += DT
    print(f"preroll {steps} steps in {time.time() - t_start:.1f}s", file=sys.stderr)
    nframes = int(args.seconds * FPS)
    stills = [float(x) for x in args.stills.split(",") if x]
    want = {int(round(s * FPS)) for s in stills}
    proc = None
    procs = []
    if not stills:
        for name in (args.out, args.out.replace(".mp4", "_raw.mp4")):
            procs.append(subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                           "-s", f"{asc.W}x{asc.H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                                           "-preset", "slow", "-crf", "14", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                                           name], stdin=subprocess.PIPE))
        proc = procs[0]
    last = max(want) if want else nframes - 1
    for f in range(last + 1):
        t0 = time.time()
        for _ in range(SUB):
            sim_step(t)
            t += DT
        ts = time.time() - t0
        if proc is None and f not in want:
            continue
        img = frame(f)
        if args.raw:
            pic = img[: asc.H, : asc.W]
        else:
            pic, text = asc(img)
        rgb = (pic * 255 + 0.5).astype(np.uint8)
        if proc is not None:
            proc.stdin.write(rgb.tobytes())
            procs[1].stdin.write((img[: asc.H, : asc.W] * 255 + 0.5).astype(np.uint8).tobytes())
        else:
            Image.fromarray(rgb).save(f"{args.out}_{f:04d}.png")
            Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save(f"{args.out}_{f:04d}_raw.png")
        print(f"frame {f}: sim {ts:.2f}s, total {time.time() - t0:.2f}s, particles {int(smoke.alive.sum())}",
              file=sys.stderr)
    for p in procs:
        p.stdin.close()
        p.wait()


run()
