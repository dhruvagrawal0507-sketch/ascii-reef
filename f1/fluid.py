"""3D smoke: a stable-fluids solver (Stam 1999) on a collocated grid, with
vorticity confinement for curl, buoyancy from heat, a moving car as an
obstacle, and particles that carry fresh smoke off the tyres and hand it to
the grid.

Units are metres and seconds. y is up, the ground is y = 0.
A grid value f[i, j, k] sits at the centre of its cell:
world = origin + (index + 0.5) * h.
"""
import math

import numpy as np
from numba import njit, prange


@njit(fastmath=True, inline="always")
def tri(f, x, y, z):
    """Trilinear sample of f at grid coordinates, clamped to the grid."""
    nx, ny, nz = f.shape
    if x < 0.0:
        x = 0.0
    elif x > nx - 1.0001:
        x = nx - 1.0001
    if y < 0.0:
        y = 0.0
    elif y > ny - 1.0001:
        y = ny - 1.0001
    if z < 0.0:
        z = 0.0
    elif z > nz - 1.0001:
        z = nz - 1.0001
    i = int(x)
    j = int(y)
    k = int(z)
    fx = x - i
    fy = y - j
    fz = z - k
    c00 = f[i, j, k] * (1 - fx) + f[i + 1, j, k] * fx
    c10 = f[i, j + 1, k] * (1 - fx) + f[i + 1, j + 1, k] * fx
    c01 = f[i, j, k + 1] * (1 - fx) + f[i + 1, j, k + 1] * fx
    c11 = f[i, j + 1, k + 1] * (1 - fx) + f[i + 1, j + 1, k + 1] * fx
    c0 = c00 * (1 - fy) + c10 * fy
    c1 = c01 * (1 - fy) + c11 * fy
    return c0 * (1 - fz) + c1 * fz


@njit(parallel=True, fastmath=True)
def advect(src, dst, u, v, w, s):
    """Semi-Lagrangian: each cell takes what was upstream a step ago. s = dt / h."""
    nx, ny, nz = src.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                dst[i, j, k] = tri(src, i - s * u[i, j, k], j - s * v[i, j, k], k - s * w[i, j, k])


@njit(parallel=True, fastmath=True)
def maccormack(src, fwd, back, dst, u, v, w, s):
    """Second-order correction of an advection (Selle et al. 2008), clamped to
    the values around the departure point so it cannot overshoot."""
    nx, ny, nz = src.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                val = fwd[i, j, k] + 0.5 * (src[i, j, k] - back[i, j, k])
                x = i - s * u[i, j, k]
                y = j - s * v[i, j, k]
                z = k - s * w[i, j, k]
                x = min(max(x, 0.0), nx - 1.0001)
                y = min(max(y, 0.0), ny - 1.0001)
                z = min(max(z, 0.0), nz - 1.0001)
                a = int(x)
                b = int(y)
                c = int(z)
                lo = src[a, b, c]
                hi = lo
                for da in range(2):
                    for db in range(2):
                        for dc in range(2):
                            q = src[a + da, b + db, c + dc]
                            lo = min(lo, q)
                            hi = max(hi, q)
                dst[i, j, k] = min(max(val, lo), hi)


@njit(parallel=True, fastmath=True)
def curl(u, v, w, wx, wy, wz, mag, inv2h):
    nx, ny, nz = u.shape
    for i in prange(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                dwdy = (w[i, j + 1, k] - w[i, j - 1, k]) * inv2h
                dvdz = (v[i, j, k + 1] - v[i, j, k - 1]) * inv2h
                dudz = (u[i, j, k + 1] - u[i, j, k - 1]) * inv2h
                dwdx = (w[i + 1, j, k] - w[i - 1, j, k]) * inv2h
                dvdx = (v[i + 1, j, k] - v[i - 1, j, k]) * inv2h
                dudy = (u[i, j + 1, k] - u[i, j - 1, k]) * inv2h
                a = dwdy - dvdz
                b = dudz - dwdx
                c = dvdx - dudy
                wx[i, j, k] = a
                wy[i, j, k] = b
                wz[i, j, k] = c
                mag[i, j, k] = math.sqrt(a * a + b * b + c * c)


@njit(parallel=True, fastmath=True)
def confine(u, v, w, wx, wy, wz, mag, eps, h, dt, rho, gate):
    """Vorticity confinement (Fedkiw et al. 2001): puts back the small swirls
    the coarse grid smears out. Only where there is smoke (gate), so clear air
    does not churn on its own."""
    nx, ny, nz = u.shape
    inv2h = 0.5 / h
    for i in prange(2, nx - 2):
        for j in range(2, ny - 2):
            for k in range(2, nz - 2):
                gx = (mag[i + 1, j, k] - mag[i - 1, j, k]) * inv2h
                gy = (mag[i, j + 1, k] - mag[i, j - 1, k]) * inv2h
                gz = (mag[i, j, k + 1] - mag[i, j, k - 1]) * inv2h
                gl = math.sqrt(gx * gx + gy * gy + gz * gz) + 1e-6
                nxv = gx / gl
                nyv = gy / gl
                nzv = gz / gl
                a = wx[i, j, k]
                b = wy[i, j, k]
                c = wz[i, j, k]
                fx = nyv * c - nzv * b
                fy = nzv * a - nxv * c
                fz = nxv * b - nyv * a
                g = min(rho[i, j, k] / gate, 1.0) * 0.95 + 0.05
                k2 = eps * h * dt * g
                u[i, j, k] += k2 * fx
                v[i, j, k] += k2 * fy
                w[i, j, k] += k2 * fz


@njit(parallel=True, fastmath=True)
def forces(u, v, w, rho, temp, dt, alpha, beta, windx, windz, relax, cool, fade, vmax):
    nx, ny, nz = u.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                v[i, j, k] += dt * (alpha * temp[i, j, k] - beta * rho[i, j, k])
                u[i, j, k] += (windx - u[i, j, k]) * relax
                w[i, j, k] += (windz - w[i, j, k]) * relax
                temp[i, j, k] *= cool
                rho[i, j, k] *= fade
                # a safety net: nothing in this scene moves faster than the tyres spin
                sp = math.sqrt(u[i, j, k] ** 2 + v[i, j, k] ** 2 + w[i, j, k] ** 2)
                if sp > vmax:
                    q = vmax / sp
                    u[i, j, k] *= q
                    v[i, j, k] *= q
                    w[i, j, k] *= q


@njit(parallel=True, fastmath=True)
def edge_fade(rho, temp, margin, keep):
    """Smoke that drifts to the sides or the top of the box thins out there
    instead of piling up against a wall."""
    nx, ny, nz = rho.shape
    for i in prange(nx):
        di = min(i, nx - 1 - i)
        for j in range(ny):
            dj = ny - 1 - j
            for k in range(nz):
                dk = min(k, nz - 1 - k)
                d = min(di, min(dj, dk))
                if d < margin:
                    f = keep + (1 - keep) * d / margin
                    rho[i, j, k] *= f
                    temp[i, j, k] *= f


@njit(parallel=True, fastmath=True)
def divergence(u, v, w, div, inv2h):
    nx, ny, nz = u.shape
    for i in prange(nx):
        ip = min(i + 1, nx - 1)
        im = max(i - 1, 0)
        for j in range(ny):
            jp = min(j + 1, ny - 1)
            for k in range(nz):
                kp = min(k + 1, nz - 1)
                km = max(k - 1, 0)
                # the ground does not let air through: below it v mirrors
                vm = v[i, j - 1, k] if j > 0 else -v[i, 0, k]
                div[i, j, k] = (u[ip, j, k] - u[im, j, k] + v[i, jp, k] - vm + w[i, j, kp] - w[i, j, km]) * inv2h


@njit(parallel=True, fastmath=True)
def jacobi(p, pn, div, h2):
    """Open on the sides and the top (pressure 0 outside), closed at the ground."""
    nx, ny, nz = p.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                s = 0.0
                if i > 0:
                    s += p[i - 1, j, k]
                if i < nx - 1:
                    s += p[i + 1, j, k]
                s += p[i, j - 1, k] if j > 0 else p[i, j, k]
                if j < ny - 1:
                    s += p[i, j + 1, k]
                if k > 0:
                    s += p[i, j, k - 1]
                if k < nz - 1:
                    s += p[i, j, k + 1]
                pn[i, j, k] = (s - h2 * div[i, j, k]) / 6.0


@njit(parallel=True, fastmath=True)
def subtract_gradient(u, v, w, p, inv2h):
    nx, ny, nz = u.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                pxp = p[i + 1, j, k] if i < nx - 1 else 0.0
                pxm = p[i - 1, j, k] if i > 0 else 0.0
                pyp = p[i, j + 1, k] if j < ny - 1 else 0.0
                pym = p[i, j - 1, k] if j > 0 else p[i, j, k]
                pzp = p[i, j, k + 1] if k < nz - 1 else 0.0
                pzm = p[i, j, k - 1] if k > 0 else 0.0
                u[i, j, k] -= (pxp - pxm) * inv2h
                v[i, j, k] -= (pyp - pym) * inv2h
                w[i, j, k] -= (pzp - pzm) * inv2h
        for k in range(nz):
            if v[i, 0, k] < 0:
                v[i, 0, k] = 0.0


@njit(parallel=True, fastmath=True)
def car_obstacle(u, v, w, rho, ox, oy, oz, h, px, pz, omega, cx, cy, cz, cs, sn, hx, hy, hz, vx_lin, vz_lin):
    """Inside the car's box the air moves with the car: it turns about the
    pivot (px, pz) at omega and the pivot itself moves at (vx_lin, vz_lin).
    No smoke stays inside the body."""
    nx, ny, nz = u.shape
    for i in prange(nx):
        x = ox + (i + 0.5) * h
        for j in range(ny):
            y = oy + (j + 0.5) * h
            if abs(y - cy) > hy:
                continue
            for k in range(nz):
                z = oz + (k + 0.5) * h
                dx = x - cx
                dz = z - cz
                lx = dx * cs - dz * sn
                lz = dx * sn + dz * cs
                if abs(lx) < hx and abs(lz) < hz:
                    rx = x - px
                    rz = z - pz
                    tu = vx_lin + omega * rz
                    tw = vz_lin - omega * rx
                    u[i, j, k] = tu
                    w[i, j, k] = tw
                    v[i, j, k] = 0.0
                    rho[i, j, k] *= 0.6


@njit(fastmath=True)
def particles_step(pos, vel, age, life, mass, alive, u, v, w, rho, temp, ox, oy, oz, h, dt, tau_drag, tau_dep, heat, push):
    """Particles follow the air with a lag; as they go they hand their smoke
    (and their heat) to the grid. Serial: deposits from many particles land in
    the same cells."""
    n = pos.shape[0]
    nx, ny, nz = rho.shape
    inv = 1.0 / h
    kd = 1.0 - math.exp(-dt / tau_drag)
    kdep = 1.0 - math.exp(-dt / tau_dep)
    cell = h * h * h
    for p in range(n):
        if not alive[p]:
            continue
        gx = (pos[p, 0] - ox) * inv - 0.5
        gy = (pos[p, 1] - oy) * inv - 0.5
        gz = (pos[p, 2] - oz) * inv - 0.5
        au = tri(u, gx, gy, gz)
        av = tri(v, gx, gy, gz)
        aw = tri(w, gx, gy, gz)
        vel[p, 0] += (au - vel[p, 0]) * kd
        vel[p, 1] += (av - vel[p, 1]) * kd
        vel[p, 2] += (aw - vel[p, 2]) * kd
        pos[p, 0] += vel[p, 0] * dt
        pos[p, 1] += vel[p, 1] * dt
        pos[p, 2] += vel[p, 2] * dt
        if pos[p, 1] < 0.03:
            pos[p, 1] = 0.03
            if vel[p, 1] < 0:
                vel[p, 1] = -0.3 * vel[p, 1]
        age[p] += dt
        dm = mass[p] * kdep
        mass[p] -= dm
        # splat into the eight cells around
        gx = (pos[p, 0] - ox) * inv - 0.5
        gy = (pos[p, 1] - oy) * inv - 0.5
        gz = (pos[p, 2] - oz) * inv - 0.5
        if gx < 0 or gy < 0 or gz < 0 or gx >= nx - 1 or gy >= ny - 1 or gz >= nz - 1 or age[p] > life[p]:
            alive[p] = False
            continue
        i = int(gx)
        j = int(gy)
        k = int(gz)
        fx = gx - i
        fy = gy - j
        fz = gz - k
        d = dm / cell
        for a in range(2):
            wa = fx if a else 1 - fx
            for b in range(2):
                wb = fy if b else 1 - fy
                for c in range(2):
                    wc = fz if c else 1 - fz
                    q = d * wa * wb * wc
                    rho[i + a, j + b, k + c] += q
                    temp[i + a, j + b, k + c] += q * heat
                    # the spray pushes the air it goes into
                    s = wa * wb * wc * min(dm * push, 0.6)
                    u[i + a, j + b, k + c] += (vel[p, 0] - u[i + a, j + b, k + c]) * s
                    v[i + a, j + b, k + c] += (vel[p, 1] - v[i + a, j + b, k + c]) * s
                    w[i + a, j + b, k + c] += (vel[p, 2] - w[i + a, j + b, k + c]) * s


@njit(parallel=True, fastmath=True)
def light_volume(rho, out, sigma, h, key, fill, back, amb, tail_pos, tail_col, tail_r, ox, oy, oz, albedo):
    """Light each cell of smoke receives, per unit of smoke. Shadowing is done
    along the grid axes: the floodlights straight down from above, a fill from
    the camera's side (+z), and the red of the fireworks from behind (-z)."""
    nx, ny, nz = rho.shape
    s = sigma * h
    for i in prange(nx):
        # from above
        tk = np.empty(ny, np.float32)
        acc = 0.0
        for k in range(nz):
            acc = 0.0
            for j in range(ny - 1, -1, -1):
                acc += 0.5 * rho[i, j, k] * s
                tk[j] = math.exp(-acc)
                acc += 0.5 * rho[i, j, k] * s
            for j in range(ny):
                out[i, j, k, 0] = tk[j]
        # from the front (camera side, high z) and from behind (low z)
        for j in range(ny):
            acc = 0.0
            for k in range(nz - 1, -1, -1):
                acc += 0.5 * rho[i, j, k] * s
                out[i, j, k, 1] = math.exp(-acc)
                acc += 0.5 * rho[i, j, k] * s
            acc = 0.0
            for k in range(nz):
                acc += 0.5 * rho[i, j, k] * s
                out[i, j, k, 2] = math.exp(-acc)
                acc += 0.5 * rho[i, j, k] * s
        for j in range(ny):
            y = oy + (j + 0.5) * h
            x = ox + (i + 0.5) * h
            for k in range(nz):
                z = oz + (k + 0.5) * h
                t_key = out[i, j, k, 0]
                t_fill = out[i, j, k, 1]
                t_back = out[i, j, k, 2]
                dx = x - tail_pos[0]
                dy = y - tail_pos[1]
                dz = z - tail_pos[2]
                d2 = dx * dx + dy * dy + dz * dz
                tl = 1.0 / (1.0 + d2 / (tail_r * tail_r))
                # light that gets in from all round dims inside thick smoke
                inner = 0.35 + 0.65 * (t_key + t_fill + t_back) / 3.0
                for c in range(3):
                    out[i, j, k, c] = albedo * (key[c] * t_key + fill[c] * t_fill + back[c] * t_back
                                                + tail_col[c] * tl * (0.3 + 0.7 * t_back)
                                                + amb[c] * inner)


@njit(parallel=True, fastmath=True)
def turbulence(u, v, w, F, cs, ox, oy, oz, amp, dt):
    """Stirs the air with a smooth, swirling field F (periodic, n^3 x 3)
    that drifts through the box, so smoke keeps tumbling instead of settling
    into flat sheets. cs: noise texels per grid cell."""
    nx, ny, nz = u.shape
    n = F.shape[0]
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                x = i * cs + ox
                y = j * cs + oy
                z = k * cs + oz
                fx, fy, fz = math.floor(x), math.floor(y), math.floor(z)
                tx, ty, tz = x - fx, y - fy, z - fz
                x0 = int(fx) % n
                y0 = int(fy) % n
                z0 = int(fz) % n
                x1 = (x0 + 1) % n
                y1 = (y0 + 1) % n
                z1 = (z0 + 1) % n
                for c in range(3):
                    a = (F[x0, y0, z0, c] * (1 - tx) + F[x1, y0, z0, c] * tx) * (1 - ty) \
                        + (F[x0, y1, z0, c] * (1 - tx) + F[x1, y1, z0, c] * tx) * ty
                    b = (F[x0, y0, z1, c] * (1 - tx) + F[x1, y0, z1, c] * tx) * (1 - ty) \
                        + (F[x0, y1, z1, c] * (1 - tx) + F[x1, y1, z1, c] * tx) * ty
                    val = (a * (1 - tz) + b * tz) * amp * dt
                    if c == 0:
                        u[i, j, k] += val
                    elif c == 1:
                        v[i, j, k] += val
                    else:
                        w[i, j, k] += val


def swirl_field(n=32, seed=3):
    """Curl of a smooth random vector potential: a periodic, divergence-free
    field of eddies, unit rms."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(n) * n
    kx, ky, kz = np.meshgrid(k, k, k, indexing="ij")
    kk = np.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    filt = np.exp(-((kk - 3.0) / 1.5) ** 2)
    A = [np.real(np.fft.ifftn(np.fft.fftn(rng.normal(0, 1, (n, n, n))) * filt)) for _ in range(3)]
    d = lambda f, ax: (np.roll(f, -1, ax) - np.roll(f, 1, ax)) / 2
    F = np.stack([d(A[2], 1) - d(A[1], 2), d(A[0], 2) - d(A[2], 0), d(A[1], 0) - d(A[0], 1)], -1)
    F /= np.sqrt((F ** 2).mean() * 3)
    return F.astype(np.float32)
