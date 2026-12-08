"""From the world to a picture: camera, ground, sky, car, the smoke marched
through, the particles on top, and everything put together in depth order."""
import math

import numpy as np
from numba import njit, prange

from fluid import tri


class Camera:
    def __init__(self, pos, target, hfov_deg, W, H):
        self.pos = np.asarray(pos, np.float32)
        f = np.asarray(target, np.float32) - self.pos
        f /= np.linalg.norm(f)
        r = np.cross(f, np.array([0, 1, 0], np.float32))
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        self.fwd, self.right, self.up = f.astype(np.float32), r.astype(np.float32), u.astype(np.float32)
        self.W, self.H = W, H
        self.focal = (W / 2) / math.tan(math.radians(hfov_deg) / 2)

    def rays(self, W, H):
        """Unit ray directions through pixel centres of a W x H picture (any scale of the full one)."""
        s = W / self.W
        f = self.focal * s
        xs = (np.arange(W, dtype=np.float32) + 0.5 - W / 2) / f
        ys = (np.arange(H, dtype=np.float32) + 0.5 - H / 2) / f
        d = (self.fwd[None, None, :] + xs[None, :, None] * self.right[None, None, :]
             - ys[:, None, None] * self.up[None, None, :])
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        return d.astype(np.float32)

    def project(self, p):
        d = np.asarray(p, np.float32) - self.pos
        z = d @ self.fwd
        x = self.W / 2 + (d @ self.right) * self.focal / z
        y = self.H / 2 - (d @ self.up) * self.focal / z
        return x, y, z


# ---------------------------------------------------------------- smoke march

@njit(fastmath=True, inline="always")
def _hash(x, y):
    h = (x * 374761393 + y * 668265263) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return (h & 0xFFFF) / 65536.0


def detail_noise(n=64, seed=7):
    """A tileable 3D noise of two scales, mean 1, for the fine texture the grid is too coarse to carry."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n, n, n), np.float32)
    k = np.fft.fftfreq(n) * n
    kk = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2)
    for band, amp in ((4.0, 1.0), (9.0, 0.55)):
        spec = np.fft.fftn(rng.normal(0, 1, (n, n, n)))
        spec *= np.exp(-((kk - band) / (0.35 * band)) ** 2)
        f = np.real(np.fft.ifftn(spec))
        out += amp * (f / f.std()).astype(np.float32)
    out /= out.std()
    # billows: |noise| makes rounded lumps with sharp creases between them
    # (1 - |noise| would make thin ridges instead, which reads as stringy)
    out = 0.25 + np.abs(out)
    out = np.clip(out, 0.0, None)
    return (out / out.mean()).astype(np.float32)


@njit(fastmath=True, inline="always")
def tri_wrap(f, x, y, z):
    n = f.shape[0]
    x = x - math.floor(x / n) * n
    y = y - math.floor(y / n) * n
    z = z - math.floor(z / n) * n
    i = int(x) % n
    j = int(y) % n
    k = int(z) % n
    i1 = (i + 1) % n
    j1 = (j + 1) % n
    k1 = (k + 1) % n
    fx = x - math.floor(x)
    fy = y - math.floor(y)
    fz = z - math.floor(z)
    c00 = f[i, j, k] * (1 - fx) + f[i1, j, k] * fx
    c10 = f[i, j1, k] * (1 - fx) + f[i1, j1, k] * fx
    c01 = f[i, j, k1] * (1 - fx) + f[i1, j, k1] * fx
    c11 = f[i, j1, k1] * (1 - fx) + f[i1, j1, k1] * fx
    return (c00 * (1 - fy) + c10 * fy) * (1 - fz) + (c01 * (1 - fy) + c11 * fy) * fz


@njit(parallel=True, fastmath=True)
def march(origin, dirs, t_surf, t_split, rho, light, ox, oy, oz, h, sigma, step, frame,
          Lf, Tf, Lb, Tb, noise, nscale, noff, namount):
    """Through the smoke box along each ray, up to the surface it hits. The
    light in front of t_split and what comes after it are kept apart, so the
    particles can be put in between."""
    H, W = dirs.shape[0], dirs.shape[1]
    nx, ny, nz = rho.shape
    bx0, by0, bz0 = ox, oy, oz
    bx1, by1, bz1 = ox + nx * h, oy + ny * h, oz + nz * h
    inv = 1.0 / h
    for r in prange(H):
        for c in range(W):
            dx = dirs[r, c, 0]
            dy = dirs[r, c, 1]
            dz = dirs[r, c, 2]
            t0 = 0.0
            t1 = t_surf[r, c]
            # into the box
            for a in range(3):
                o = origin[a]
                d = dx if a == 0 else (dy if a == 1 else dz)
                lo = bx0 if a == 0 else (by0 if a == 1 else bz0)
                hi = bx1 if a == 0 else (by1 if a == 1 else bz1)
                if abs(d) < 1e-9:
                    if o < lo or o > hi:
                        t1 = -1.0
                    continue
                ta = (lo - o) / d
                tb = (hi - o) / d
                if ta > tb:
                    ta, tb = tb, ta
                t0 = max(t0, ta)
                t1 = min(t1, tb)
            L0 = 0.0
            L1 = 0.0
            L2 = 0.0
            T = 1.0
            split = t_split[r, c]
            fL0 = 0.0
            fL1 = 0.0
            fL2 = 0.0
            fT = 1.0
            done = False
            if t1 > t0:
                t = t0 + step * _hash(r * 7919 + frame, c)
                while t < t1:
                    if not done and t >= split:
                        fL0, fL1, fL2, fT = L0, L1, L2, T
                        done = True
                    px = (origin[0] + dx * t - ox) * inv - 0.5
                    py = (origin[1] + dy * t - oy) * inv - 0.5
                    pz = (origin[2] + dz * t - oz) * inv - 0.5
                    dens = tri(rho, px, py, pz)
                    if dens > 1e-4 and namount > 0:
                        wx_ = origin[0] + dx * t
                        wy_ = origin[1] + dy * t
                        wz_ = origin[2] + dz * t
                        nz_ = tri_wrap(noise, wx_ * nscale + noff[0], wy_ * nscale + noff[1], wz_ * nscale + noff[2])
                        dens *= (1.0 - namount) + namount * nz_
                    if dens > 1e-4:
                        a = math.exp(-sigma * dens * step)
                        w = T * (1.0 - a)
                        # light: trilinear by hand on the three channels
                        x = min(max(px, 0.0), nx - 1.0001)
                        y = min(max(py, 0.0), ny - 1.0001)
                        z = min(max(pz, 0.0), nz - 1.0001)
                        i = int(x)
                        j = int(y)
                        k = int(z)
                        fx = x - i
                        fy = y - j
                        fz = z - k
                        for ch in range(3):
                            c00 = light[i, j, k, ch] * (1 - fx) + light[i + 1, j, k, ch] * fx
                            c10 = light[i, j + 1, k, ch] * (1 - fx) + light[i + 1, j + 1, k, ch] * fx
                            c01 = light[i, j, k + 1, ch] * (1 - fx) + light[i + 1, j, k + 1, ch] * fx
                            c11 = light[i, j + 1, k + 1, ch] * (1 - fx) + light[i + 1, j + 1, k + 1, ch] * fx
                            val = (c00 * (1 - fy) + c10 * fy) * (1 - fz) + (c01 * (1 - fy) + c11 * fy) * fz
                            if ch == 0:
                                L0 += w * val
                            elif ch == 1:
                                L1 += w * val
                            else:
                                L2 += w * val
                        T *= a
                        if T < 0.002:
                            break
                        t += step
                    else:
                        # thin air: bigger steps
                        t += step * 2.0
            if not done:
                fL0, fL1, fL2, fT = L0, L1, L2, T
            Lf[r, c, 0] = fL0
            Lf[r, c, 1] = fL1
            Lf[r, c, 2] = fL2
            Tf[r, c] = fT
            ft = max(fT, 1e-4)
            Lb[r, c, 0] = (L0 - fL0) / ft
            Lb[r, c, 1] = (L1 - fL1) / ft
            Lb[r, c, 2] = (L2 - fL2) / ft
            Tb[r, c] = T / ft


@njit(fastmath=True)
def sprites(pos, age, life, mass, mass0, alive, light, ox, oy, oz, h, sigma,
            cam_pos, fwd, right, up, focal, W, H, zsurf, D, Z, C):
    """Each live particle as a soft round puff in the picture, hidden where the
    car or the ground is nearer. D: optical depth, Z: depth weighted by it, C: light weighted by it."""
    inv = 1.0 / h
    for p in range(pos.shape[0]):
        if not alive[p] or mass[p] < 1e-7:
            continue
        dx = pos[p, 0] - cam_pos[0]
        dy = pos[p, 1] - cam_pos[1]
        dz = pos[p, 2] - cam_pos[2]
        zv = dx * fwd[0] + dy * fwd[1] + dz * fwd[2]
        if zv < 0.5:
            continue
        sx = W / 2 + (dx * right[0] + dy * right[1] + dz * right[2]) * focal / zv
        sy = H / 2 - (dx * up[0] + dy * up[1] + dz * up[2]) * focal / zv
        f = age[p] / life[p]
        rw = 0.05 + 0.30 * math.sqrt(f)
        rp = rw * focal / zv
        if rp < 0.7:
            rp = 0.7
        od = sigma * mass[p] / (math.pi * rw * rw) * 1.6
        # fade in over the first moments, so new puffs do not pop
        od *= min(age[p] / 0.04, 1.0)
        gx = (pos[p, 0] - ox) * inv - 0.5
        gy = (pos[p, 1] - oy) * inv - 0.5
        gz = (pos[p, 2] - oz) * inv - 0.5
        l0 = tri(light[:, :, :, 0], gx, gy, gz)
        l1 = tri(light[:, :, :, 1], gx, gy, gz)
        l2 = tri(light[:, :, :, 2], gx, gy, gz)
        R = int(rp * 2.0) + 1
        cx = int(sx)
        cy = int(sy)
        inv_r2 = 1.0 / (rp * rp)
        for yy in range(max(cy - R, 0), min(cy + R + 1, H)):
            for xx in range(max(cx - R, 0), min(cx + R + 1, W)):
                if zv > zsurf[yy, xx]:
                    continue
                ddx = xx + 0.5 - sx
                ddy = yy + 0.5 - sy
                g = math.exp(-(ddx * ddx + ddy * ddy) * inv_r2)
                if g < 0.01:
                    continue
                q = od * g
                D[yy, xx] += q
                Z[yy, xx] += q * zv
                C[yy, xx, 0] += q * l0
                C[yy, xx, 1] += q * l1
                C[yy, xx, 2] += q * l2


@njit(parallel=True, fastmath=True)
def upsample(lo, z_lo, z_hi, out, sharp):
    """Bilinear, but a low-resolution sample at a very different depth from the
    full-resolution pixel counts for little: no smoke halos round the car."""
    Hh, Wh = z_hi.shape
    Hl, Wl = z_lo.shape
    nc = lo.shape[2]
    sy = Hl / Hh
    sx = Wl / Wh
    for r in prange(Hh):
        fy = (r + 0.5) * sy - 0.5
        j0 = int(math.floor(fy))
        ay = fy - j0
        for c in range(Wh):
            fx = (c + 0.5) * sx - 0.5
            i0 = int(math.floor(fx))
            ax = fx - i0
            zh = z_hi[r, c]
            acc = np.zeros(8, np.float32)
            wsum = 0.0
            for dj in range(2):
                j = min(max(j0 + dj, 0), Hl - 1)
                wy = ay if dj else 1 - ay
                for di in range(2):
                    i = min(max(i0 + di, 0), Wl - 1)
                    wx = ax if di else 1 - ax
                    zl = z_lo[j, i]
                    rel = abs(min(zl, 200.0) - min(zh, 200.0)) / max(min(zh, 200.0), 1.0)
                    wgt = wx * wy * math.exp(-rel * sharp) + 1e-6
                    for k in range(nc):
                        acc[k] += wgt * lo[j, i, k]
                    wsum += wgt
            for k in range(nc):
                out[r, c, k] = acc[k] / wsum


def aces(x):
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0, 1)


def value_noise(x, y, seed=0):
    xi = np.floor(x).astype(np.int64)
    yi = np.floor(y).astype(np.int64)
    fx = x - xi
    fy = y - yi

    def hsh(a, b):
        h = (a * 374761393 + b * 668265263 + seed * 362437) & 0xFFFFFFFF
        h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
        return (h & 0xFFFF) / 65536.0

    u = fx * fx * (3 - 2 * fx)
    v = fy * fy * (3 - 2 * fy)
    a = hsh(xi, yi) * (1 - u) + hsh(xi + 1, yi) * u
    b = hsh(xi, yi + 1) * (1 - u) + hsh(xi + 1, yi + 1) * u
    return a * (1 - v) + b * v
