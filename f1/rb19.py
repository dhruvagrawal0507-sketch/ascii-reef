"""Loads a car shape from a Grand Prix 4 car file (ZModeler "GP4MESHBINM_07"
binary) and its .tex textures, for use in place of the hand-built car.

The model files are not part of this repository (they belong to their
author). Point RB19_DIR at a folder holding the .gp4 and .tex files; the
converted mesh and blurred colour maps are cached there as rb19_cache.npz.

GP4 frame: x to the car's right, y up, z forward; ground at y = -0.54.
Ours (car.py): x forward, y up, z to the car's left, ground at y = 0, the
middle of the wheelbase at x = 0.

Colours come from the livery texture after the white lettering is painted
out and the rest blurred hard, so the colour areas of the real car survive
but no names or logos can be read.
"""
import io
import os
import re
import struct

import numpy as np

GROUND = 0.54          # GP4 wheel centres are at y = -0.18, tyres 0.36 in radius
MID_Z = -0.68          # middle of the wheelbase in GP4 z (front 1.14, rear -2.50)
SKIP = ("brakeglow",)  # glowing brake discs: the game's effect, not bodywork


def _tex_dds_levels(path):
    d = open(path, "rb").read()
    out = []
    i = 0x114
    while i + 8 <= len(d):
        off, sz = struct.unpack_from("<II", d, i)
        if off == 0xFFFFFFFF or off + sz > len(d) or d[off:off + 4] != b"DDS ":
            break
        out.append(d[off:off + sz])
        i += 8
    return out


def load_texture(path, size=512):
    from PIL import Image
    levels = _tex_dds_levels(path)
    for lv in levels:
        im = Image.open(io.BytesIO(lv))
        if im.size[0] <= max(size, 1024):
            im.load()
            break
    a = np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR), np.float32) / 255.0
    return a


def clean_and_blur(rgb, sigma):
    """Paint out light, grey-ish pixels (lettering) with the dark body colour
    around them, then blur so no shapes of letters or logos are left."""
    from scipy.ndimage import gaussian_filter
    mx, mn = rgb.max(-1), rgb.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-3)
    light = (mx > 0.55) & (sat < 0.35)
    w = (~light).astype(np.float32)
    num = gaussian_filter(rgb * w[..., None], (sigma * 1.5, sigma * 1.5, 0))
    den = gaussian_filter(w, sigma * 1.5)[..., None]
    fill = num / np.maximum(den, 1e-3)
    clean = np.where(light[..., None], fill, rgb)
    return gaussian_filter(clean, (sigma, sigma, 0)).astype(np.float32)


def parse_gp4(path):
    d = open(path, "rb").read()
    assert d[:14] == b"GP4MESHBINM_07", "not a ZModeler GP4 binary mesh"
    # object names in file order (each object block begins with its quoted name)
    names = []
    for m in re.finditer(rb'\x18\x00\x00\x00"([^"]{1,64})"', d):
        names.append(m.group(1).decode())
    # texture names in material order
    tex = [m.group(1).decode().lower() for m in re.finditer(rb'"([A-Za-z0-9_]+\.t[gG][aA])"', d)]
    mats = []
    for t in tex:
        if t not in mats:
            mats.append(t)
    # vertex block: tag 0x28, then counts (vertices are 56 bytes: pos, normal, 3 uv sets, colour, specular)
    k = d.index(b"\x28\x00\x00\x00", d.rindex(b'CARLIGHTMAP'))
    hdr = re.compile(rb"\x28\x00\x00\x00(....)(....)(....)\x03\x00\x00\x00\x03\x00\x00\x00\x03\x00\x00\x00", re.S)
    m = hdr.search(d, k - 64)
    ntri, nv, _ = (struct.unpack("<I", g)[0] for g in m.groups())
    o = m.end()
    V = np.frombuffer(d[o:o + nv * 56], "<f4").reshape(nv, 14).copy()
    o += nv * 56
    I = np.frombuffer(d[o:o + (len(d) - o) // 4 * 4], "<u4")
    T = I[2:2 + 4 * ntri].reshape(ntri, 4)[:, :3].astype(np.int64)
    tr = I[2 + 4 * ntri:]
    nrec = int(tr[3])
    rec = tr[4:4 + 7 * nrec].reshape(nrec, 7)
    tri_obj = np.zeros(ntri, np.int64)
    tri_mat = np.zeros(ntri, np.int64)
    for s, c, ob, ma, _, _, _ in rec:
        tri_obj[s:s + c] = ob
        tri_mat[s:s + c] = ma
    return dict(V=V, T=T, tri_obj=tri_obj, tri_mat=tri_mat, names=names, mats=mats)


def build(folder, tex_size=512, sigma=5.0, sharp=False):
    """sharp: the livery exactly as painted (2048 px maps, kept as bytes);
    otherwise lettering painted out and blurred."""
    if sharp:
        tex_size = 2048
    cache = os.path.join(folder, "rb19_cache_sharp.npz" if sharp else "rb19_cache.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    gp4 = [f for f in sorted(os.listdir(folder)) if f.endswith(".gp4")][0]
    g = parse_gp4(os.path.join(folder, gp4))
    V = g["V"]
    pos = V[:, 0:3]
    nrm = V[:, 3:6]
    uv = V[:, 6:8]
    to_ours = lambda p, shift: np.stack([p[:, 2] - (MID_Z if shift else 0), p[:, 1] + (GROUND if shift else 0),
                                         p[:, 0]], 1)   # GP4 +x is the car's left (lettering reads right this way)
    P = to_ours(pos, True).astype(np.float32)
    N = to_ours(nrm, False).astype(np.float32)
    keep = np.array([not any(s in g["names"][o] for s in SKIP) if o < len(g["names"]) else True
                     for o in g["tri_obj"]])
    T = g["T"][keep]
    tri_obj = g["tri_obj"][keep]
    tri_mat = g["tri_mat"][keep]
    # colour maps, one per material, in a stack
    files = {f.lower(): f for f in os.listdir(folder)}
    maps = []
    for name in g["mats"]:
        stem = name.rsplit(".", 1)[0]
        f = files.get(f"hi_{stem}.tex") or files.get(f"{stem}.tex")
        if f is None:
            maps.append(np.full((tex_size, tex_size, 3), 0.05, np.float32))
            continue
        t = load_texture(os.path.join(folder, f), tex_size)
        maps.append(t if sharp else clean_and_blur(t, sigma))
    out = dict(P=P, N=N, UV=uv.astype(np.float32), T=T.astype(np.int32), tri_obj=tri_obj.astype(np.int32),
               tri_mat=tri_mat.astype(np.int32), names=np.array(g["names"]), mats=np.array(g["mats"]),
               maps=(np.clip(np.stack(maps), 0, 1) * 255 + 0.5).astype(np.uint8))
    np.savez_compressed(cache, **out)
    return out
