"""Renders the scene to a video, a still, or a perfect loop.

  python3 make_video.py --size 1920x1080 --cell 6x12 --stills 3,9 --out /tmp/x      stills (+ raw)
  python3 make_video.py --size 1920x1080 --cell 6x12 --start 0 --seconds 8 --out a.mp4
  python3 make_video.py --loop --size 3840x2160 --cell 8x16 --fps 60 --out final.mp4
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from asciify import Asciifier
from scene import Scene

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="out.mp4")
ap.add_argument("--size", default="1920x1080")
ap.add_argument("--cell", default="6x12")
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--start", type=float, default=0.0, help="seconds into the loop")
ap.add_argument("--seconds", type=float, default=6)
ap.add_argument("--stills", default="")
ap.add_argument("--loop", action="store_true", help="one whole loop that joins up with itself")
ap.add_argument("--loop-len", type=float, default=36.0)
ap.add_argument("--fade", type=float, default=3.0, help="seconds over which the end blends into the start")
ap.add_argument("--warm", type=float, default=36.0, help="seconds simulated before anything is kept")
ap.add_argument("--march-scale", type=int, default=2)
ap.add_argument("--raw", action="store_true", help="also write the picture without characters")
ap.add_argument("--background", action="store_true", help="stadium and fireworks")
ap.add_argument("--crf", type=int, default=14)
ap.add_argument("--part", type=int, default=0, help="with --parts: which share of the loop this run renders")
ap.add_argument("--parts", type=int, default=1, help="split the loop over this many runs (in parallel)")
ap.add_argument("--segment", type=int, default=60, help="frames per segment file")
ap.add_argument("--haze", type=float, default=0.22)
ap.add_argument("--model-car", action="store_true",
                help="draw the car as the rendered 3D model over the characters, not as characters")
ap.add_argument("--real-sparks", action="store_true",
                help="draw the fireworks' sparks from the picture, not as characters")
ap.add_argument("--round-lights", action="store_true",
                help="draw the stadium's lamps as the round bulbs of the picture, not as characters")
args = ap.parse_args()

W, H = map(int, args.size.split("x"))
CW, CH = map(int, args.cell.split("x"))
bg = None
if args.background:
    from stadium import Background
    bg = Background(W, H, loop=args.loop_len)
scene = Scene(W, H, loop=args.loop_len, march_scale=args.march_scale, background=bg)
asc = Asciifier(W, H, CW, CH, haze=args.haze, glow=0.3)
SUB = 60 // args.fps
assert 60 % args.fps == 0


def advance_to(t):
    """Steps the scene until its clock reaches t (in whole sixtieths)."""
    n = int(round(t * 60))
    k = int(round(scene.t * 60))
    while k < n:
        scene.step()
        k += 1


def encoder(name):
    return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{asc.W}x{asc.H}", "-r", str(args.fps), "-i", "-", "-c:v", "libx264",
                             "-preset", "slow", "-crf", str(args.crf), "-pix_fmt", "yuv420p", "-threads", "2", "-x264-params", "rc-lookahead=20",
                             "-movflags", "+faststart", name], stdin=subprocess.PIPE)


def to8(x):
    return (np.clip(x[: asc.H, : asc.W], 0, 1) * 255 + 0.5).astype(np.uint8)


def ascii_frame(layers):
    if not (args.model_car or args.round_lights or args.real_sparks):
        pic, _ = asc(layers["img"], layers["car"], layers["mask"], layers["trans"], layers.get("mat"), layers.get("depth"))
        return pic
    # characters for everything but the car, then the picture itself where the car is
    # (the picture already has the smoke in front of the car mixed in)
    from scipy.ndimage import gaussian_filter
    mask = layers["mask"]
    if args.model_car:
        pic, _ = asc(layers["img"], layers["car"], np.zeros_like(mask), layers["trans"], None, None)
        m = gaussian_filter(mask.astype(np.float32), 0.8 * mask.shape[1] / 1920)
        # where thick smoke is in front of the car the characters of the smoke win,
        # so the car fades into the cloud instead of showing as a hard white cut-out
        m = m * np.clip(layers["trans"], 0, 1) ** 2.5
    else:
        pic, _ = asc(layers["img"], layers["car"], mask, layers["trans"], layers.get("mat"), layers.get("depth"))
        m = np.zeros(mask.shape, np.float32)
    if args.real_sparks and "sparks" in layers:
        m = np.maximum(m, layers["sparks"])
    m = m[..., None]
    h, w = pic.shape[:2]
    m = m[:h, :w]
    out = np.clip(pic, 0, 1) * (1 - m) + np.clip(layers["img"][:h, :w], 0, 1) * m
    if args.round_lights and "bulbs" in layers:
        # the lamps: clean round discs, dimmed only by smoke in front of them
        b = (layers["bulbs"] * (0.35 + 0.65 * np.clip(layers["trans"], 0, 1)))[:h, :w, None]
        out = out * (1 - b) + np.array([1.0, 0.98, 0.94], np.float32) * b
    return out


def blend(a, b, w):
    """Layers of two frames mixed: the car is the same in both, only the air differs."""
    out = dict(a)
    out["img"] = a["img"] * (1 - w) + b["img"] * w
    out["trans"] = a["trans"] * (1 - w) + b["trans"] * w
    return out


def main():
    t0 = time.time()
    stills = [float(x) for x in args.stills.split(",") if x]
    L = args.loop_len
    # simulate ahead so the smoke has built up and the rubber is down
    warm = args.warm
    advance_to(warm)
    print(f"warm-up {warm:.0f}s simulated in {time.time() - t0:.0f}s", file=sys.stderr)
    base = warm  # scene time that is loop time 0 (warm is a whole number of loops)
    if stills:
        for s in sorted(stills):
            advance_to(base + s)
            lay = scene.render()
            if os.environ.get("DUMP_LAYERS"):
                np.savez_compressed(f"{args.out}_{s:05.1f}_layers.npz", **{k: v for k, v in lay.items() if isinstance(v, np.ndarray)})
            pic = ascii_frame(lay)
            Image.fromarray(to8(pic)).save(f"{args.out}_{s:05.1f}.png")
            Image.fromarray(to8(lay["img"])).save(f"{args.out}_{s:05.1f}_raw.png")
            print(f"still {s}", file=sys.stderr)
        return
    if not args.loop:
        enc = [encoder(args.out)] + ([encoder(args.out.replace(".mp4", "_raw.mp4"))] if args.raw else [])
        n = int(round(args.seconds * args.fps))
        for i in range(n):
            t1 = time.time()
            advance_to(base + args.start + i / args.fps)
            lay = scene.render()
            enc[0].stdin.write(to8(ascii_frame(lay)).tobytes())
            if args.raw:
                enc[1].stdin.write(to8(lay["img"]).tobytes())
            print(f"frame {i}/{n} {time.time() - t1:.1f}s", file=sys.stderr)
        for e in enc:
            e.stdin.close()
            e.wait()
        return
    # A loop of L seconds. Frames from L to L + fade are rendered too and
    # blended into the first `fade` seconds, so the last frame runs straight
    # on into the first. The car repeats exactly every L seconds, so only the
    # smoke and the sky are being blended. The file starts at frame nF; the
    # blended frames (L..L+fade over 0..fade) end it.
    #
    # The work can be split over several runs (--parts): run p writes
    # out.partNN.mp4 holding its share of the file's frames in order; the
    # last run also keeps the head frames (0..fade) on disk for the seam.
    nL = int(round(L * args.fps))
    nF = int(round(args.fade * args.fps))
    P, p = args.parts, args.part
    # the file is made of short segments, each written to its own file and
    # kept once finished, so a run that is stopped can pick up where it was
    seg = args.segment
    nseg = (nL + seg - 1) // seg
    sb = [round(nseg * k / P) for k in range(P + 1)]
    segs = range(sb[p], sb[p + 1])
    tmp = args.out + ".head"
    os.makedirs(tmp, exist_ok=True)
    body_end = nL - nF                       # file frames below this are plain body frames
    segname = lambda q, raw="": args.out.replace(".mp4", f".seg{q:03d}{raw}.mp4")
    todo = [q for q in segs if not os.path.exists(segname(q))]
    if any((q + 1) * seg > body_end for q in todo):
        # this run makes the seam: keep the head first
        for i in range(nF):
            if os.path.exists(f"{tmp}/{i:05d}.npz"):
                continue
            advance_to(base + i / args.fps)
            lay = scene.render()
            np.savez(f"{tmp}/{i:05d}.tmp.npz", img=(np.clip(lay["img"], 0, 1) * 255 + 0.5).astype(np.uint8),
                     trans=(np.clip(lay["trans"], 0, 1) * 255).astype(np.uint8))
            os.replace(f"{tmp}/{i:05d}.tmp.npz", f"{tmp}/{i:05d}.npz")
            print(f"head {i}/{nF}", file=sys.stderr)
    for q in todo:
        part = segname(q).replace(".mp4", ".partial.mp4")
        enc = [encoder(part)] + ([encoder(part.replace(".mp4", "_raw.mp4"))] if args.raw else [])
        for k in range(q * seg, min((q + 1) * seg, nL)):
            t1 = time.time()
            if k < body_end:
                advance_to(base + (nF + k) / args.fps)
                lay = scene.render()
            else:
                i = k - body_end
                advance_to(base + L + i / args.fps)
                tail = scene.render()
                h = np.load(f"{tmp}/{i:05d}.npz")
                head = dict(tail, img=h["img"].astype(np.float32) / 255, trans=h["trans"].astype(np.float32) / 255)
                w = (i + 0.5) / nF
                w = w * w * (3 - 2 * w)
                lay = blend(tail, head, w)
            enc[0].stdin.write(to8(ascii_frame(lay)).tobytes())
            if args.raw:
                enc[1].stdin.write(to8(lay["img"]).tobytes())
            print(f"frame {k}/{nL} seg {q} {time.time() - t1:.1f}s", file=sys.stderr)
        for e in enc:
            e.stdin.close()
            e.wait()
        if args.raw:
            os.replace(part.replace(".mp4", "_raw.mp4"), segname(q, "_raw"))
        os.replace(part, segname(q))
    print(f"done in {(time.time() - t0) / 60:.1f} min", file=sys.stderr)


main()
