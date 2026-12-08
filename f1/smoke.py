"""The smoke as a whole: the grid, the particles off the tyres, one step of it."""
import math

import numpy as np

from fluid import (advect, maccormack, curl, confine, forces, edge_fade, divergence, jacobi,
                   subtract_gradient, car_obstacle, particles_step, light_volume, turbulence, swirl_field)


class Smoke:
    def __init__(self, origin=(-9.6, 0.0, -7.2), size=(192, 96, 144), h=0.1, max_particles=40000, seed=1):
        self.o = np.array(origin, np.float32)
        self.h = h
        self.n = size
        z = lambda: np.zeros(size, np.float32)
        self.u, self.v, self.w = z(), z(), z()
        self.rho, self.temp = z(), z()
        self.t0, self.t1, self.t2 = z(), z(), z()
        self.wx, self.wy, self.wz, self.mag = z(), z(), z(), z()
        self.p, self.pn, self.div = z(), z(), z()
        self.light = np.zeros(size + (3,), np.float32)
        m = max_particles
        self.pos = np.zeros((m, 3), np.float32)
        self.vel = np.zeros((m, 3), np.float32)
        self.age = np.zeros(m, np.float32)
        self.life = np.ones(m, np.float32)
        self.mass = np.zeros(m, np.float32)
        self.mass0 = np.zeros(m, np.float32)
        self.alive = np.zeros(m, np.bool_)
        self.next = 0
        self.rng = np.random.default_rng(seed)
        # look
        self.sigma = 1.5          # extinction per unit density per metre
        self.vort = 6.0
        self.push = 3000.0
        self.heat = 8.0
        self.alpha = 1.8          # lift per unit of heat
        self.beta = 0.04
        self.wind = (0.5, -1.0)  # m/s, x and z
        self.swirl = swirl_field()
        self.swirl_amp = 1.1      # m/s^2 of stirring
        self.time = 0.0
        self.relax_tau = 5.0
        self.cool_tau = 3.0
        self.fade_tau = 3.5
        self.jacobi_iters = 40

    # ---- particles -------------------------------------------------------
    def emit(self, n, at, vel, spread, life, mass, radius):
        """n particles around `at` (n, 3 each or one point) with `vel` and random spread."""
        if n <= 0:
            return
        m = self.pos.shape[0]
        idx = (self.next + np.arange(n)) % m
        self.next = (self.next + n) % m
        r = self.rng
        self.pos[idx] = at + r.normal(0, 1, (n, 3)).astype(np.float32) * radius
        self.vel[idx] = vel + r.normal(0, 1, (n, 3)).astype(np.float32) * spread
        self.age[idx] = 0
        self.life[idx] = life * r.uniform(0.6, 1.4, n)
        mm = mass * r.uniform(0.5, 1.5, n)
        self.mass[idx] = mm
        self.mass0[idx] = mm
        self.alive[idx] = True

    # ---- one step ----------------------------------------------------------
    def step(self, dt, car=None):
        h = self.h
        o = self.o
        s = dt / h
        u, v, w = self.u, self.v, self.w
        particles_step(self.pos, self.vel, self.age, self.life, self.mass, self.alive, u, v, w,
                       self.rho, self.temp, o[0], o[1], o[2], h, dt, 0.12, 0.35, self.heat, self.push)
        if car is not None:
            self._obstacle(car)
        # velocity: advect (MacCormack), then forces, then make it divergence free
        # plain semi-Lagrangian for the velocity: stable at any step; the
        # sharper scheme is kept for the smoke itself
        u0, v0, w0 = u.copy(), v.copy(), w.copy()
        for f, f0 in ((u, u0), (v, v0), (w, w0)):
            advect(f0, f, u0, v0, w0, s)
        curl(u, v, w, self.wx, self.wy, self.wz, self.mag, 0.5 / h)
        confine(u, v, w, self.wx, self.wy, self.wz, self.mag, self.vort, h, dt, self.rho, 0.3)
        # eddies 1.5 m or so across, drifting up and downwind
        n = self.swirl.shape[0]
        cs = h / (9.0 / n)
        tt = self.time
        turbulence(u, v, w, self.swirl, cs, -self.wind[0] * tt / 9.0 * n, -0.5 * tt / 9.0 * n,
                   -self.wind[1] * tt / 9.0 * n, self.swirl_amp, dt)
        self.time += dt
        relax = 1 - math.exp(-dt / self.relax_tau)
        forces(u, v, w, self.rho, self.temp, dt, self.alpha, self.beta, self.wind[0], self.wind[1], relax,
               math.exp(-dt / self.cool_tau), math.exp(-dt / self.fade_tau), 25.0)
        if car is not None:
            self._obstacle(car)
        self.project()
        # smoke and heat ride on the new velocity
        for f in (self.rho, self.temp):
            f0 = f.copy()
            advect(f0, self.t0, u, v, w, s)
            advect(self.t0, self.t1, u, v, w, -s)
            maccormack(f0, self.t0, self.t1, f, u, v, w, s)
        np.maximum(self.rho, 0, out=self.rho)
        # smoke thins out faster high up, so it does not pile into a flat
        # sheet under the top of the grid
        if not hasattr(self, "_hdecay") or self._hdecay[0] != dt:
            y = self.o[1] + (np.arange(self.n[1]) + 0.5) * h
            rate = np.clip((y - 4.5) / (self.n[1] * h - 4.5), 0, 1) / 2.0
            self._hdecay = (dt, np.exp(-dt * rate).astype(np.float32)[None, :, None])
        self.rho *= self._hdecay[1]
        edge_fade(self.rho, self.temp, 6, 0.9)

    def project(self):
        h = self.h
        divergence(self.u, self.v, self.w, self.div, 0.5 / h)
        p, pn = self.p, self.pn
        for _ in range(self.jacobi_iters):
            jacobi(p, pn, self.div, h * h)
            p, pn = pn, p
        self.p, self.pn = p, pn
        subtract_gradient(self.u, self.v, self.w, p, 0.5 / h)

    def _obstacle(self, car):
        o = self.o
        cs, sn = math.cos(car.heading), math.sin(car.heading)
        c = car.box_center()
        car_obstacle(self.u, self.v, self.w, self.rho, o[0], o[1], o[2], self.h,
                     car.pivot[0], car.pivot[2], car.omega, c[0], c[1], c[2], cs, sn,
                     car.box_half[0], car.box_half[1], car.box_half[2], car.pivot_vel[0], car.pivot_vel[2])

    def lit(self, key, fill, back, amb, tail_pos, tail_col, tail_r):
        o = self.o
        f32 = lambda a: np.asarray(a, np.float32)
        # shadows are cast through a softened copy of the smoke, so single
        # columns of the grid do not show up as streaks of light and dark
        rb = self.rho
        for ax in (0, 2):
            rb = (np.roll(rb, -2, ax) + 2 * np.roll(rb, -1, ax) + 3 * rb + 2 * np.roll(rb, 1, ax) + np.roll(rb, 2, ax)) / 9
        light_volume(rb.astype(np.float32), self.light, self.sigma, self.h, f32(key), f32(fill), f32(back), f32(amb),
                     f32(tail_pos), f32(tail_col), tail_r, o[0], o[1], o[2], 0.9)
        return self.light
