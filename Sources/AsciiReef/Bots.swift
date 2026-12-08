import Foundation
import simd

// The Claude scene: a very large Claude spark turning slowly over the uneven sand, and small
// four-legged Claude bots in dive masks with air tanks on their backs around it. They walk about,
// turn in place on their legs, type at little computers, look around and throw their hands up,
// and breathe out bubbles that rise to the top.

extension Mat {
    static let spark: UInt8 = 15   // the big Claude spark
    static let bot: UInt8 = 16     // a bot: its body, arms and legs
    static let gear: UInt8 = 17    // a bot's air tank
    static let desk: UInt8 = 18    // a computer's desk, monitor and keyboard
    static let screen: UInt8 = 19  // the glass of a monitor
    static let crate: UInt8 = 20   // a cardboard box a bot carries about
    static let mug: UInt8 = 21     // a coffee mug
}

/// Claude orange, and the colours of what goes with it.
private let clay = rgb(217, 119, 87)
private let botClay = rgb(232, 136, 100)
private let tankTint = rgb(226, 190, 82)
private let maskTint = rgb(150, 205, 225)
private let deskTint = rgb(128, 134, 150)

/// One face of a box: four corners, its normal, and which face it is.
@inline(__always) private func lit(_ n: V3) -> Float { 0.28 + 0.72 * max(0, simd_dot(n, lightDir)) }

/// Draws a box with its middle at `c` and half extents along `ax`, `ay`, `az`. Faces turned away from the eye are left out.
/// Each face carries (u, v, face) in its material parameters, u and v from -1 to 1 across it.
/// Faces: 0 +x, 1 -x, 2 +y, 3 -y, 4 +z (front), 5 -z (back).
private func box(_ buf: CellBuffer, _ cam: Camera, _ c: V3, _ ax: V3, _ ay: V3, _ az: V3,
                 mat: UInt8, oid: UInt16, front: UInt8? = nil, glow: Float = 0) {
    let axes = [ax, ay, az]
    for f in 0..<6 {
        let k = f / 2, s: Float = f % 2 == 0 ? 1 : -1
        let n = axes[k] * s
        let mid = c + n
        let nn = norm(n)
        if simd_dot(nn, cam.pos - mid) <= 0 { continue }
        let a = axes[(k + 1) % 3], b = axes[(k + 2) % 3]
        let l = min(lit(nn) + glow, 1)
        func v(_ u: Float, _ w: Float) -> Vtx {
            let p = mid + a * u + b * w
            // u runs along the first of the other two axes, v along the second; for the front that is x and y
            return Vtx(s: cam.project(p), lum: l, p: V3(u, w, Float(f)))
        }
        let p00 = v(-1, -1), p10 = v(1, -1), p01 = v(-1, 1), p11 = v(1, 1)
        let m = f == 4 && front != nil ? front! : mat
        buf.tri(p00, p10, p11, mat: m, oid: oid)
        buf.tri(p00, p11, p01, mat: m, oid: oid)
    }
}

/// An upright cylinder with a rounded top: the air tank. `r`, `up`, `f` are the bot's axes.
private func cylinder(_ buf: CellBuffer, _ cam: Camera, _ c: V3, _ r: V3, _ up: V3, _ f: V3,
                      radius: Float, half: Float, oid: UInt16) {
    let n = 14
    func ring(_ k: Int, _ y: Float, _ rad: Float) -> (V3, V3) {
        let a = Float(k) / Float(n) * TAU
        let out = r * cos(a) + f * sin(a)
        return (c + up * y + out * rad, out)
    }
    for k in 0..<n {
        let (b0, n0) = ring(k, -half, radius), (b1, n1) = ring(k + 1, -half, radius)
        let (t0, _) = ring(k, half, radius), (t1, _) = ring(k + 1, half, radius)
        let mid = norm(n0 + n1)
        if simd_dot(mid, cam.pos - (b0 + t1) * 0.5) <= 0 { continue }
        let l0 = lit(n0), l1 = lit(n1)
        let u0 = Float(k) / Float(n), u1 = Float(k + 1) / Float(n)
        let vb0 = Vtx(s: cam.project(b0), lum: l0, p: V3(u0, -1, 0)), vb1 = Vtx(s: cam.project(b1), lum: l1, p: V3(u1, -1, 0))
        let vt0 = Vtx(s: cam.project(t0), lum: l0, p: V3(u0, 1, 0)), vt1 = Vtx(s: cam.project(t1), lum: l1, p: V3(u1, 1, 0))
        buf.tri(vb0, vb1, vt1, mat: Mat.gear, oid: oid)
        buf.tri(vb0, vt1, vt0, mat: Mat.gear, oid: oid)
        // the dome on top
        let apex = c + up * (half + radius * 0.55)
        let (d0, _) = ring(k, half + radius * 0.35, radius * 0.75), (d1, _) = ring(k + 1, half + radius * 0.35, radius * 0.75)
        let la = lit(up)
        let va = Vtx(s: cam.project(apex), lum: la, p: V3(u0, 2, 0))
        let vd0 = Vtx(s: cam.project(d0), lum: (l0 + la) / 2, p: V3(u0, 2, 0)), vd1 = Vtx(s: cam.project(d1), lum: (l1 + la) / 2, p: V3(u1, 2, 0))
        buf.tri(vt0, vt1, vd1, mat: Mat.gear, oid: oid)
        buf.tri(vt0, vd1, vd0, mat: Mat.gear, oid: oid)
        buf.tri(vd0, vd1, va, mat: Mat.gear, oid: oid)
    }
}

/// A box from one point to another, as thick as `w` across: a leg or an arm.
private func beam(_ buf: CellBuffer, _ cam: Camera, _ a: V3, _ b: V3, _ w: Float, side: V3, mat: UInt8, oid: UInt16) {
    let d = (b - a) * 0.5
    let len = simd_length(d)
    guard len > 1e-5 else { return }
    let dir = d / len
    var s = side - dir * simd_dot(side, dir)
    s = norm(s, norm(simd_cross(dir, V3(0, 0, 1)), V3(1, 0, 0)))
    let t = norm(simd_cross(dir, s))
    box(buf, cam, a + d, s * (w / 2), d, t * (w / 2), mat: mat, oid: oid)
}

// MARK: - the computers

/// A little computer on a block of a desk. The bot that uses it stands at `spot`, facing `face`.
final class Terminal {
    let pos: V3
    /// which way the screen looks
    let yaw: Float
    let oid: UInt16
    var user: Bot?
    /// how far the text on the screen has scrolled, in lines
    var scroll: Float = 0
    /// characters typed on the line now being written
    var typed: Float = 0
    let seed: Int
    /// seconds left of DONE on the screen
    var win: Float = 0
    /// the computer has gone wrong; the bot it belongs to bangs it until someone helps
    var broken = false
    /// how long the helper still has to work at it
    var mending: Float = 2.5
    var helper: Bot?
    /// a coffee mug left on the desk
    var mug = false

    static let width: Float = 0.22 * Workshop.unit
    static let height: Float = 0.12 * Workshop.unit
    static let depth: Float = 0.13 * Workshop.unit

    init(at p: V3, yaw: Float, oid: UInt16, seed: Int) {
        pos = p
        self.yaw = yaw
        self.oid = oid
        self.seed = seed
    }

    var out: V3 { V3(sin(yaw), 0, cos(yaw)) }
    var side: V3 { V3(cos(yaw), 0, -sin(yaw)) }
    /// where a bot stands to type, and which way it looks then
    var spot: V3 { pos + out * (0.25 * Workshop.unit) }
    var face: Float { wrapAngle(yaw + .pi) }

    /// where a second bot stands to help, beside the first
    var helpSpot: V3 { spot + side * (0.3 * Workshop.unit) }

    func step(_ dt: Float) {
        win = max(0, win - dt)
        clock += dt
        if broken, let h = helper, case .help = h.task {
            mending -= dt
            if mending <= 0 { broken = false }
        }
        guard let u = user, u.typing > 0.5, !broken else { return }
        typed += dt * 9 * u.typing
        if typed > 15 + Float(Int(scroll) % 4) * 3 {
            typed = 0
            scroll += 1
        }
    }

    func draw(_ buf: CellBuffer, _ cam: Camera) {
        let up = V3(0, 1, 0)
        let u = Workshop.unit
        let h = Terminal.height, w = Terminal.width, d = Terminal.depth
        let top: Float = 0.012 * u
        // a desk: a thin top on four slim legs
        box(buf, cam, pos + up * (h - top / 2), side * (w / 2), up * (top / 2), out * (d / 2), mat: Mat.desk, oid: oid)
        for (sx, sz) in [(Float(1), Float(1)), (-1, 1), (1, -1), (-1, -1)] {
            let foot = pos + side * (sx * (w / 2 - 0.012 * u)) + out * (sz * (d / 2 - 0.012 * u))
            beam(buf, cam, foot, foot + up * (h - top), 0.012 * u, side: out, mat: Mat.desk, oid: oid + 2)
        }
        // the monitor: a slim panel on a stand at the back of the desk, its glass towards the one who types
        let mh: Float = 0.13 * u, mw: Float = 0.2 * u, md: Float = 0.016 * u
        let back = pos + up * h - out * (d / 2 - 0.03 * u)
        box(buf, cam, back + up * (0.003 * u), side * (0.035 * u), up * (0.003 * u), out * (0.022 * u), mat: Mat.desk, oid: oid + 2)
        box(buf, cam, back + up * (0.02 * u), side * (0.007 * u), up * (0.017 * u), out * (0.005 * u), mat: Mat.desk, oid: oid + 2)
        let mc = back + up * (0.034 * u + mh / 2) + out * (0.006 * u)
        box(buf, cam, mc, side * (mw / 2), up * (mh / 2), out * (md / 2), mat: Mat.desk, oid: oid + 1, front: Mat.screen)
        // the keyboard in front of it
        let kc = pos + up * (h + 0.005 * u) + out * (d / 2 - 0.035 * u)
        box(buf, cam, kc, side * (0.075 * u), up * (0.005 * u), out * (0.022 * u), mat: Mat.desk, oid: oid + 2)
        if mug {
            drawMug(buf, cam, at: pos + up * h + side * (w / 2 - 0.03 * u) + out * (d / 2 - 0.04 * u), side: side, out: out, size: u, oid: oid + 2)
        }
    }

    /// The text on the screen at (u, v) of its glass.
    func glass(_ u: Float, _ v: Float) -> (UInt8, V3) {
        // a dark bezel round the edge
        if abs(u) > 0.9 || abs(v) > 0.84 { return (ch("|"), deskTint * 0.3) }
        let lines: Float = 6
        let row = (1 - (v + 0.84) / 1.68) * lines
        let col = Int((u + 0.9) / 1.8 * 18)
        if broken {
            // red, flashing, and nothing in it makes sense
            let on = Int(clock * 3) % 2 == 0
            let red = rgb(255, 70, 60)
            if Int(row) == 2 { return Terminal.banner("!! ERROR !!", col, on ? red : red * 0.5) }
            return hash01(col + Int(clock * 7), Int(row) + seed) < 0.22 ? (ch("!"), red * 0.6) : (0, .zero)
        }
        if win > 0 {
            let on = Int(win * 4) % 2 == 0
            let green = rgb(110, 255, 150)
            if Int(row) == 2 { return Terminal.banner("DONE  OK", col, on ? green : green * 0.55) }
            if Int(row) == 3 { return Terminal.banner("tests pass", col, green * 0.6) }
            return (0, .zero)
        }
        let line = Int(row + scroll)
        let last = Int(scroll) + Int(lines) - 1
        let length = line == last ? Int(typed) : 4 + Int(hash01(line, seed) * 12)
        let lit = V3(0.55, 0.85, 0.80)
        if col == 0 { return line % 3 == 0 ? (ch(">"), clay) : (0, .zero) }
        if col > length { return line == last && col == length + 1 ? (ch("_"), lit) : (0, .zero) }
        let indent = line % 3 == 0 ? 1 : 2 + Int(hash01(seed, line) * 2)
        if col < indent { return (0, .zero) }
        let set = Array("abcdefghijklmnopqrstuvwxyz{}()<>=+-*/;:.".utf8)
        let g = set[Int(hash01(line * 31 + col, seed) * Float(set.count)) % set.count]
        if hash01(col, line * 7 + seed) < 0.16 { return (0, .zero) }
        return (g, lit * (0.6 + 0.4 * hash01(line, col)))
    }

    /// A word in the middle of a line of the screen.
    static func banner(_ text: String, _ col: Int, _ tint: V3) -> (UInt8, V3) {
        let b = Array(text.utf8)
        let k = col - (18 - b.count) / 2
        guard k >= 0 && k < b.count && b[k] != 32 else { return (0, .zero) }
        return (b[k], tint)
    }

    var clock: Float = 0
}

/// A coffee mug: a short box with a handle.
private func drawMug(_ buf: CellBuffer, _ cam: Camera, at p: V3, side: V3, out: V3, size u: Float, oid: UInt16) {
    let up = V3(0, 1, 0)
    box(buf, cam, p + up * (0.018 * u), side * (0.014 * u), up * (0.018 * u), out * (0.014 * u), mat: Mat.mug, oid: oid)
    box(buf, cam, p + up * (0.02 * u) + side * (0.02 * u), side * (0.005 * u), up * (0.009 * u), out * (0.004 * u), mat: Mat.mug, oid: oid)
}

/// A cardboard box lying on the sand, or carried.
final class Crate {
    var pos: V3
    var yaw: Float
    var held = false
    var claimed = false
    init(pos: V3, yaw: Float) { self.pos = pos; self.yaw = yaw }
}

// MARK: - a bot

final class Bot {
    enum Task {
        case wander(V3)
        case goType(Terminal)
        case type(Terminal, Float)
        case look(Float)
        case cheer(Float)
        case turn(Float)
        case rest(Float)
        /// turn to face whoever looks at the screen and wave at them
        case wave(Float)
        /// go up to another bot to talk; the other waits for it
        case meet(Bot)
        case await(Bot, Float)
        /// talking face to face; the one that came over leads, and starts the high five
        case chat(Bot, Float, Bool)
        /// sat down, eyes shut, z's floating up
        case sleep(Float)
        /// its computer went wrong: it bangs on the side of the monitor
        case fix(Terminal)
        case goHelp(Terminal)
        case help(Terminal)
        /// turned towards something that caught its eye
        case notice(V3, Float)
        /// watching the fish go by
        case follow(Float)
        /// on its way to a box, to carry it somewhere else
        case fetch(Crate)
    }

    enum Load { case crate(Crate), mug }

    /// on its way to talk to this one, or talking to it: they may stand close
    func talks(to o: Bot) -> Bool {
        switch task {
        case .meet(let x), .await(let x, _), .chat(let x, _, _): return x === o
        default: return false
        }
    }

    /// free to be called away to something else
    var idle: Bool {
        switch task {
        case .look, .rest, .wander, .turn, .cheer: return true
        default: return false
        }
    }

    private struct Foot {
        /// where in the body's own frame it belongs (right, forward)
        var home: SIMD2<Float>
        var at: V3
        var from: V3 = .zero
        var to: V3 = .zero
        var t: Float = 1
        var stepping: Bool { t < 1 }
    }

    struct Bubble { var p: V3; var v: Float; var ph: Float; var size: Float; var delay: Float }
    struct Zed { var p: V3; var age: Float }

    var pos: V3
    var yaw: Float
    let s: Float
    let oid: UInt16
    var task: Task
    var bubbles: [Bubble] = []
    var zeds: [Zed] = []
    var load: Load?
    /// seconds left of standing still and gazing up at the spark
    var awe: Float = 0

    /// where its eyes look: -1...1 across and up
    var look = SIMD2<Float>(0, 0)
    private var lookTo = SIMD2<Float>(0, 0)
    private var lookIn: Float = 1
    var blink: Float = 0
    private var nextBlink: Float = 3
    /// 0...1: arms forward and tapping
    var typing: Float = 0
    /// 0...1: arms up in the air
    var cheering: Float = 0
    /// 0...1: one hand up, waving at the screen
    var waving: Float = 0
    /// 0...1: arms moving as it talks; nodding; one hand out for a high five; banging the monitor; sat down; carrying
    private var talking: Float = 0
    private var nodding: Float = 0
    private var fiving: Float = 0
    private var fiveSide: Float = 1
    private var banging: Float = 0
    private var sit: Float = 0
    private var carrying: Float = 0
    private var asleep = false
    private var nextZed: Float = 0
    private var hop: Float = 0
    private var hopV: Float = 0
    private var tilt: Float = 0
    private var feet: [Foot]
    private var vel = V3.zero
    private var nextBreath: Float
    private var group = 0
    private var clock: Float = 0
    private var ph: Float

    // the body, in world units at size 1
    static let halfW: Float = 0.11
    static let halfH: Float = 0.088
    static let halfD: Float = 0.075
    static let leg: Float = 0.085

    var bodyY: Float = 0

    init(at p: V3, yaw: Float, size: Float, oid: UInt16, rng: inout RNG) {
        pos = p
        self.yaw = yaw
        s = size
        self.oid = oid
        task = .rest(rng.range(0.5, 2))
        nextBreath = rng.range(0.5, 3.5)
        nextBlink = rng.range(1, 5)
        ph = rng.range(0, TAU)
        let hx = 0.072 * size, hz = 0.045 * size
        feet = [SIMD2(hx, hz), SIMD2(-hx, -hz), SIMD2(-hx, hz), SIMD2(hx, -hz)].map { Foot(home: $0, at: p) }
        for i in feet.indices { feet[i].at = homeOf(i, ground: nil) }
    }

    var fwd: V3 { V3(sin(yaw), 0, cos(yaw)) }
    var right: V3 { V3(cos(yaw), 0, -sin(yaw)) }

    private func homeOf(_ i: Int, ground: Seabed?, ahead: V3 = .zero) -> V3 {
        let h = feet[i].home
        var p = pos + right * h.x + fwd * h.y + ahead
        p.y = ground?.height(p.x, p.z) ?? pos.y
        return p
    }

    // MARK: what it does

    func update(dt: Float, t: Float, rng: inout RNG, place: Workshop) {
        clock += dt
        var speed: Float = 0
        var turnTo: Float? = nil
        var wantType: Float = 0, wantCheer: Float = 0, wantWave: Float = 0
        var wantTalk: Float = 0, wantNod: Float = 0, wantFive: Float = 0, wantBang: Float = 0, wantSit: Float = 0
        asleep = false

        if awe > 0 {
            // the spark has lit up: everyone stops where they are and looks up at it
            awe -= dt
            let head = V3(pos.x, bodyY, pos.z)
            let to = place.sparkMiddle - head
            lookTo = SIMD2(clampf(simd_dot(to, right) * 0.8, -1, 1), 1)
            if case .sleep = task { asleep = true; wantSit = 1 }
        } else {
        switch task {
        case .wander(let target):
            (speed, turnTo) = head(to: target, dt: dt)
            if speed < 0 {
                speed = 0
                task = .look(rng.range(2, 4))
                switch load {
                case .crate(let c):
                    // set the box down in front of it
                    c.pos = pos + fwd * (0.2 * s)
                    c.pos.y = place.seabed.height(c.pos.x, c.pos.z)
                    c.yaw = yaw
                    c.held = false
                    c.claimed = false
                    load = nil
                case .mug:
                    // the coffee is finished
                    load = nil
                case nil: break
                }
            }
        case .goType(let term):
            (speed, turnTo) = head(to: term.spot, dt: dt)
            if speed < 0 {
                speed = 0
                if case .mug = load { term.mug = true; load = nil }
                task = .type(term, rng.range(9, 20))
            }
        case .type(let term, var left):
            turnTo = term.face
            left -= dt
            // the last few degrees of the turn done, it types; now and then it stops to look at what it wrote
            let facing = abs(wrapAngle(term.face - yaw)) < 0.25
            let pause = sin(clock * 0.45 + ph) > 0.8
            wantType = facing && !pause ? 1 : 0
            if pause { glance(rng: &rng, up: true) } else { lookTo = SIMD2(0, -0.35) }
            if facing && rng.uni() < dt / 70 {
                // something went wrong
                term.broken = true
                term.mending = rng.range(2.5, 3.5)
                task = .fix(term)
                place.callHelp(term, rng: &rng)
            } else if left <= 0 {
                term.user = nil
                if rng.uni() < 0.5 {
                    // it worked: DONE on the screen, a cheer, and the others nearby look over
                    term.win = 3
                    task = .cheer(rng.range(2, 2.8))
                    place.showOff(term, by: self, rng: &rng)
                } else {
                    task = .look(rng.range(2, 4))
                }
                // sometimes it takes its mug with it
                if term.mug && rng.uni() < 0.4 { term.mug = false; load = .mug }
            } else {
                task = .type(term, left)
            }
        case .look(var left):
            left -= dt
            glance(rng: &rng, up: false)
            // now and then it turns a little on the spot to see further round
            if rng.uni() < dt * 0.25 { task = .turn(wrapAngle(yaw + rng.range(-1.2, 1.2))); break }
            task = left <= 0 ? pick(&rng, place) : .look(left)
        case .cheer(var left):
            left -= dt
            wantCheer = 1
            lookTo = SIMD2(0, 0.8)
            if hop <= 0 && hopV <= 0 && left > 0.4 { hopV = 0.55 * s }
            task = left <= 0 ? .look(rng.range(1, 2.5)) : .cheer(left)
        case .turn(let to):
            turnTo = to
            if abs(wrapAngle(to - yaw)) < 0.05 { task = .look(rng.range(1, 3)) }
        case .wave(var left):
            // face the eye first, on the spot; then the hand goes up and waves
            let eye = place.cam.pos
            let toEye = atan2(eye.x - pos.x, eye.z - pos.z)
            turnTo = toEye
            lookTo = SIMD2(0, 0.15)
            if abs(wrapAngle(toEye - yaw)) < 0.2 {
                wantWave = 1
                left -= dt
            }
            task = left <= 0 ? .look(rng.range(1, 2.5)) : .wave(left)
        case .rest(var left):
            left -= dt
            lookTo = SIMD2(0.4 * sin(clock * 0.3 + ph), 0)
            task = left <= 0 ? pick(&rng, place) : .rest(left)
        case .meet(let other):
            // it gives up if the other has gone off to do something else
            guard case .await(let me, _) = other.task, me === self else { task = .look(rng.range(1, 2)); break }
            var away = V3(pos.x - other.pos.x, 0, pos.z - other.pos.z)
            away = norm(away, V3(1, 0, 0))
            (speed, turnTo) = head(to: other.pos + away * (0.42 * s), dt: dt)
            if speed < 0 || simd_length(V3(pos.x - other.pos.x, 0, pos.z - other.pos.z)) < 0.46 * s {
                speed = 0
                let talk = rng.range(4.5, 7)
                task = .chat(other, talk, true)
                other.task = .chat(self, talk, false)
            }
        case .await(let other, var left):
            left -= dt
            turnTo = atan2(other.pos.x - pos.x, other.pos.z - pos.z)
            lookTo = SIMD2(0, 0.1)
            task = left <= 0 ? .look(rng.range(1, 2)) : .await(other, left)
        case .chat(let other, var left, let lead):
            left -= dt
            let d = V3(other.pos.x - pos.x, 0, other.pos.z - pos.z)
            turnTo = atan2(d.x, d.z)
            lookTo = SIMD2(0, 0.05)
            // they take turns: one talks with its hands while the other nods
            let mine = (sin(clock * 0.9 + (lead ? 0 : .pi)) > 0)
            if left > 1.1 {
                if mine { wantTalk = 1 } else { wantNod = 1 }
            } else {
                // and to finish, a high five with the hands nearest each other
                fiveSide = simd_dot(d, right) >= 0 ? 1 : -1
                wantFive = 1
                if lead && left > 0.45 && left - dt <= 0.45 {
                    let mid = (V3(pos.x, bodyY, pos.z) + V3(other.pos.x, other.bodyY, other.pos.z)) * 0.5 + V3(0, 0.16 * s, 0)
                    for _ in 0..<12 {
                        bubbles.append(Bubble(p: mid + V3(rng.range(-0.04, 0.04), rng.range(-0.02, 0.03), rng.range(-0.03, 0.03)),
                                              v: rng.range(0.2, 0.45), ph: rng.range(0, TAU), size: rng.range(0.1, 0.7), delay: rng.range(0, 0.15)))
                    }
                }
            }
            task = left <= 0 ? .cheer(rng.range(0.8, 1.3)) : .chat(other, left, lead)
        case .sleep(var left):
            left -= dt
            wantSit = 1
            asleep = true
            lookTo = SIMD2(0, -0.4)
            nextZed -= dt
            if nextZed <= 0 {
                nextZed = rng.range(1.1, 1.7)
                zeds.append(Zed(p: V3(pos.x, bodyY + Bot.halfH * s, pos.z) + fwd * (Bot.halfD * s) + right * (0.06 * s), age: 0))
            }
            // it wakes with a start and looks about
            if left <= 0 { task = .look(rng.range(2, 3)); hopV = 0.3 * s } else { task = .sleep(left) }
        case .fix(let term):
            turnTo = term.face
            lookTo = SIMD2(0.3 * sin(clock * 2), 0.1)
            wantBang = term.broken ? 1 : 0
            if !term.broken {
                term.user = nil
                term.win = 1.5
                task = .cheer(rng.range(1.4, 2))
            }
        case .goHelp(let term):
            (speed, turnTo) = head(to: term.helpSpot, dt: dt)
            if !term.broken { term.helper = nil; task = .look(rng.range(1, 2)); break }
            if speed < 0 { speed = 0; task = .help(term) }
        case .help(let term):
            let d = term.pos - pos
            turnTo = atan2(d.x, d.z)
            wantType = 1
            lookTo = SIMD2(-0.3, 0.1)
            if !term.broken {
                term.helper = nil
                task = .cheer(rng.range(1.4, 2))
            }
        case .notice(let at, var left):
            left -= dt
            let d = at - V3(pos.x, bodyY, pos.z)
            turnTo = atan2(d.x, d.z)
            lookTo = SIMD2(0, clampf(d.y * 2, -0.5, 0.8))
            task = left <= 0 ? .look(rng.range(1, 2)) : .notice(at, left)
        case .follow(var left):
            left -= dt
            if let fish = place.visitor {
                let d = fish.pos - V3(pos.x, bodyY, pos.z)
                turnTo = atan2(d.x, d.z)
                lookTo = SIMD2(clampf(simd_dot(d, right) * 1.5, -1, 1), clampf(d.y * 1.6, -0.5, 1))
            } else {
                left = 0
            }
            task = left <= 0 ? .look(rng.range(1, 2)) : .follow(left)
        case .fetch(let crate):
            // it walks up to the box, bends to it and picks it up
            (speed, turnTo) = head(to: crate.pos - norm(crate.pos - pos, V3(0, 0, 1)) * (0.2 * s), dt: dt)
            if speed < 0 {
                speed = 0
                crate.held = true
                load = .crate(crate)
                task = .wander(place.somewhere(&rng, from: self))
            }
        }
        }
        // with its arms full it walks, but does not type or throw its hands up
        if load != nil { wantCheer = 0; wantType = 0 }

        // turning: on the spot it goes slower and the legs walk it round
        if let to = turnTo {
            let d = wrapAngle(to - yaw)
            let rate: Float = speed > 0 ? 1.8 : 1.0
            yaw = wrapAngle(yaw + clampf(d, -rate * dt, rate * dt))
        }
        let v = fwd * speed
        vel = vel + (v - vel) * min(1, dt * 2.5)
        pos += vel * dt
        place.keepClear(self)

        typing += (wantType - typing) * min(1, dt * 5)
        cheering += (wantCheer - cheering) * min(1, dt * 6)
        waving += (wantWave - waving) * min(1, dt * 5)
        talking += (wantTalk - talking) * min(1, dt * 4)
        nodding += (wantNod - nodding) * min(1, dt * 4)
        fiving += (wantFive - fiving) * min(1, dt * 7)
        banging += (wantBang - banging) * min(1, dt * 6)
        sit += (wantSit - sit) * min(1, dt * 1.5)
        carrying += ((load != nil ? 1 : 0) - carrying) * min(1, dt * 5)

        // a hop when cheering: a little jump and down again
        if hopV != 0 || hop > 0 {
            hopV -= 2.6 * s * dt
            hop += hopV * dt
            if hop <= 0 { hop = 0; hopV = 0 }
        }

        // eyes go where they look, quickly; and they blink
        look += (lookTo - look) * min(1, dt * 9)
        nextBlink -= dt
        if nextBlink <= 0 {
            blink = 0.14
            nextBlink = rng.range(2.5, 6)
        }
        blink = max(0, blink - dt)
        // it leans back to look up
        var lean = 0.22 * max(look.y, 0) - 0.08 * max(-look.y, 0)
        // nodding along while the other talks; drooping forward asleep
        lean -= nodding * 0.09 * (0.5 + 0.5 * sin(clock * 5))
        if asleep { lean = -0.12 + 0.03 * sin(clock * 1.3) }
        tilt += (lean - tilt) * min(1, dt * 4)

        stepFeet(dt: dt, ground: place.seabed)
        let groundY = feet.reduce(Float(0)) { $0 + ($1.stepping ? $1.from.y : $1.at.y) } / 4
        pos.y = groundY
        bodyY = groundY + Bot.leg * s * (1 - 0.6 * sit) + Bot.halfH * s + hop + bob(dt)

        breathe(dt: dt, rng: &rng, top: place.topY)
    }

    /// Turn to the target, then walk to it. Negative speed: it is there.
    private func head(to target: V3, dt: Float) -> (Float, Float?) {
        let d = V3(target.x - pos.x, 0, target.z - pos.z)
        let dist = simd_length(d)
        if dist < 0.03 { return (-1, nil) }
        let want = atan2(d.x, d.z)
        let off = abs(wrapAngle(want - yaw))
        // far off its way: it turns on the spot first
        if off > 0.6 { return (0, want) }
        return (0.11 * s * min(1, dist / 0.12 + 0.3) * (1 - off), want)
    }

    private func glance(rng: inout RNG, up: Bool) {
        if clock > lookIn {
            lookIn = clock + rng.range(0.5, 1.4)
            let spots: [SIMD2<Float>] = up ? [SIMD2(0, 0.6), SIMD2(0.5, 0.7), SIMD2(-0.4, 0.5), SIMD2(0, -0.3)]
                : [SIMD2(-1, 0), SIMD2(1, 0), SIMD2(0, 1), SIMD2(0, -1), SIMD2(0.7, 0.7), SIMD2(-0.7, 0.6), SIMD2(0, 0)]
            lookTo = spots[rng.int(spots.count)]
        }
    }

    private func pick(_ rng: inout RNG, _ place: Workshop) -> Task {
        let r = rng.uni()
        if load == nil && rng.uni() < 0.05 { return .sleep(rng.range(8, 14)) }
        if load == nil && rng.uni() < 0.1, let c = place.looseCrate(near: pos) {
            c.claimed = true
            return .fetch(c)
        }
        if r < 0.4, let term = place.freeTerminal(near: pos, rng: &rng) {
            term.user = self
            // now and then it brings a coffee along
            if load == nil && !term.mug && rng.uni() < 0.35 { load = .mug }
            return .goType(term)
        }
        if r < 0.72 { return .wander(place.somewhere(&rng, from: self)) }
        if r < 0.85 { return .look(rng.range(2, 5)) }
        if r < 0.93 { return .cheer(rng.range(1.5, 2.4)) }
        return .turn(wrapAngle(yaw + (rng.uni() < 0.5 ? 1 : -1) * rng.range(1.6, 3.1)))
    }

    // MARK: legs

    /// Two diagonal pairs of legs take turns. A foot stays where it was put down until the body has
    /// gone far enough from it, by walking or by turning; then it is lifted and put down again ahead.
    private func stepFeet(dt: Float, ground: Seabed) {
        // slow, soft steps: the foot rises gently, swings over and settles
        let dur: Float = 0.42
        for i in feet.indices where feet[i].stepping {
            feet[i].t = min(1, feet[i].t + dt / dur)
            let k = feet[i].t
            let e = k * k * k * (k * (k * 6 - 15) + 10)
            var p = lerp(feet[i].from, feet[i].to, e)
            let lift = sin(.pi * k)
            p.y += 0.026 * s * lift * lift
            feet[i].at = p
            if k >= 1 { feet[i].at = feet[i].to }
        }
        // the next pair may set off once this one is over half way: an even, rolling walk
        if feet.contains(where: { $0.stepping && $0.t < 0.55 }) { return }
        let ahead = vel * 0.3
        func off(_ i: Int) -> Float {
            let h = homeOf(i, ground: ground, ahead: ahead)
            return simd_length(V3(h.x - feet[i].at.x, 0, h.z - feet[i].at.z))
        }
        let pairs = [[0, 1], [2, 3]]
        let busy = [feet[0].stepping || feet[1].stepping, feet[2].stepping || feet[3].stepping]
        let a: Float = busy[0] ? 0 : max(off(0), off(1)), b: Float = busy[1] ? 0 : max(off(2), off(3))
        let moving = simd_length(vel) > 0.01 * s
        let limit: Float = moving ? 0.045 * s : 0.022 * s
        var g = -1
        if group == 0 && a > limit { g = 0 } else if group == 1 && b > limit { g = 1 } else if a > limit { g = 0 } else if b > limit { g = 1 }
        guard g >= 0 else { return }
        group = 1 - g
        for i in pairs[g] {
            feet[i].from = feet[i].at
            feet[i].to = homeOf(i, ground: ground, ahead: ahead * 1.4)
            feet[i].t = 0
        }
    }

    /// The body goes up a little each time a pair of feet is lifted.
    private func bob(_ dt: Float) -> Float {
        var b: Float = 0
        for f in feet where f.stepping { b = max(b, sin(.pi * f.t)) }
        bobbed += (0.004 * s * b - bobbed) * min(1, dt * 6)
        return bobbed
    }
    private var bobbed: Float = 0

    // MARK: breath

    private func breathe(dt: Float, rng: inout RNG, top: Float) {
        nextBreath -= dt
        if nextBreath <= 0 {
            // breathing harder when it has just jumped about
            nextBreath = rng.range(2.6, 4.8) * (1 - 0.4 * cheering) * (asleep ? 1.6 : 1)
            let mouth = V3(pos.x, bodyY, pos.z) + fwd * (Bot.halfD * s + 0.015) + V3(0, -0.035 * s, 0)
            var delay: Float = 0
            for _ in 0..<(3 + rng.int(4)) {
                bubbles.append(Bubble(p: mouth + V3(rng.range(-0.01, 0.01), 0, rng.range(-0.01, 0.01)),
                                      v: rng.range(0.22, 0.38), ph: rng.range(0, TAU), size: rng.range(0.1, 0.45), delay: delay))
                delay += rng.range(0.08, 0.3)
            }
        }
        var k = 0
        while k < bubbles.count {
            if bubbles[k].delay > 0 {
                bubbles[k].delay -= dt
            } else {
                bubbles[k].p.y += bubbles[k].v * dt
                bubbles[k].p.x += 0.06 * sin(clock * 3.1 + bubbles[k].ph) * dt
                bubbles[k].size += 0.07 * dt
            }
            if bubbles[k].p.y > top + 0.3 { bubbles.remove(at: k) } else { k += 1 }
        }
        for i in zeds.indices {
            zeds[i].age += dt
            zeds[i].p += V3(0.025 * sin(zeds[i].age * 2 + ph), 0.07, 0) * dt
        }
        zeds.removeAll { $0.age > 3.2 }
    }

    // MARK: drawing

    /// The body's own axes now: across, up and forward, leaning back by `tilt`.
    private var frame: (V3, V3, V3) {
        let r = right, f0 = fwd
        let up = V3(0, cos(tilt), 0) - f0 * sin(tilt)
        let f = f0 * cos(tilt) + V3(0, sin(tilt), 0)
        return (r, up, f)
    }

    func draw(_ buf: CellBuffer, _ cam: Camera, time: Float) {
        let (r, up, f) = frame
        let c = V3(pos.x, bodyY, pos.z)
        let w = Bot.halfW * s, h = Bot.halfH * s, d = Bot.halfD * s
        box(buf, cam, c, r * w, up * h, f * d, mat: Mat.bot, oid: oid)

        // the air tank on its back, standing up, and the valve on top of it
        let tr = 0.042 * s, th = 0.08 * s
        let tc = c - f * (d + tr * 0.9) + up * (0.012 * s)
        cylinder(buf, cam, tc, r, up, f, radius: tr, half: th, oid: oid + 1)
        let valve = tc + up * (th + tr * 0.55 + 0.012 * s)
        box(buf, cam, valve, r * (0.016 * s), up * (0.014 * s), f * (0.016 * s), mat: Mat.desk, oid: oid + 10)
        box(buf, cam, valve + r * (0.02 * s), r * (0.01 * s), up * (0.006 * s), f * (0.006 * s), mat: Mat.desk, oid: oid + 10)
        // the hose: from the valve, over its shoulder, round to the mouthpiece
        let mouth = c + f * (d + 0.004) - up * (0.03 * s)
        let p0 = valve + up * (0.01 * s), p3 = mouth
        let p1 = p0 + up * (0.05 * s) + r * (0.03 * s)
        let p2 = c + r * (w + 0.03 * s) + up * (0.02 * s) + f * (d + 0.02 * s)
        var last = cam.project(p0)
        let hose = rgb(70, 78, 92)
        for j in 1...10 {
            let t = Float(j) / 10, u = 1 - t
            let q = p0 * (u * u * u) + p1 * (3 * u * u * t) + p2 * (3 * u * t * t) + p3 * (t * t * t)
            let pq = cam.project(q)
            buf.stroke(last, pq, hose * 1.6)
            last = pq
        }

        // legs: from under the corners of the body to where each foot is
        for (i, foot) in feet.enumerated() {
            let hip = c - up * h + r * foot.home.x + f * foot.home.y
            beam(buf, cam, hip, foot.at + V3(0, 0.004, 0), 0.034 * s, side: f, mat: Mat.bot, oid: oid + 2 + UInt16(i))
        }

        // what it carries, held in front
        let held = c + f * (d + 0.045 * s) - up * (0.01 * s)
        switch load {
        case .crate(let cr):
            cr.pos = held - up * (0.035 * s)
            cr.yaw = yaw
            box(buf, cam, held, r * (0.06 * s), up * (0.045 * s), f * (0.04 * s), mat: Mat.crate, oid: oid + 11)
        case .mug:
            drawMug(buf, cam, at: held - up * (0.02 * s), side: r, out: f, size: s, oid: oid + 11)
        case nil: break
        }

        // arms: short stubs at the sides; forward and tapping to type, up in the air to cheer
        for side in [Float(1), -1] {
            let shoulder = c + r * (side * (w + 0.01 * s)) + up * (0.01 * s) + f * (0.015 * s)
            let rest = r * side + up * -0.25 + f * 0.1
            let tap = sin(time * 17 + (side > 0 ? 0 : .pi) + ph)
            let typeDir = r * (side * 0.3) + up * (-0.55 + 0.3 * tap) + f * 1
            let wave = sin(time * 9 + (side > 0 ? 0 : 1.3))
            let upDir = r * (side * (0.55 + 0.25 * wave)) + up * 1
            var dir = lerp(rest, typeDir, typing)
            dir = norm(lerp(dir, upDir, cheering))
            // talking: hands out in front, moving as it speaks
            let gest = sin(time * 4.3 + (side > 0 ? 0 : 2.1) + ph)
            dir = norm(lerp(dir, r * (side * 0.6) + up * (0.15 + 0.45 * gest) + f * 0.8, talking))
            // holding something out in front with both hands
            dir = norm(lerp(dir, r * (side * 0.12) + up * -0.15 + f * 1, carrying))
            // a high five: the near hand up and out towards the other
            if side == fiveSide { dir = norm(lerp(dir, r * (side * 0.9) + up * 0.9 + f * 0.3, fiving)) }
            // banging on the side of the monitor
            if side > 0 {
                let bang = max(0, sin(time * 11))
                dir = norm(lerp(dir, r * 0.25 + up * (0.1 + 0.6 * bang) + f * 1, banging))
            }
            if side > 0 {
                // the waving hand: up beside the head, swinging from side to side
                let sway = sin(time * 8 + ph)
                dir = norm(lerp(dir, r * (0.35 + 0.45 * sway) + up * 1 + f * 0.25, waving))
            }
            let reach: Float = (0.085 + 0.015 * typing) * s
            let hand = shoulder + dir * reach
            beam(buf, cam, shoulder, hand, 0.048 * s, side: f, mat: Mat.bot, oid: oid + 6 + (side > 0 ? 0 : 1))
            // a mitten of a hand at its end
            box(buf, cam, hand + dir * (0.012 * s), r * (0.032 * s), up * (0.032 * s), f * (0.03 * s), mat: Mat.bot, oid: oid + 8 + (side > 0 ? 0 : 1))
        }
    }

    /// The character of a cell of the front of the body: eyes behind a dive mask, or the body.
    /// `u`, `v` across the front, -1...1. Nil where it is just the body.
    func face(_ u: Float, _ v: Float, _ fill: (UInt8, V3)) -> (UInt8, V3)? {
        let my: Float = 0.22
        let fx = abs(u), fy = abs(v - my)
        // the mouthpiece of the regulator under the mask, where the bubbles come out
        if abs(u - 0.0) < 0.07 && abs(v - (my - 0.56)) < 0.13 { return (ch("o"), maskTint * 0.75) }
        // the mask: a thin pale frame round both eyes, and glass inside it
        let outW: Float = 0.76, outH: Float = 0.54, inW: Float = 0.66, inH: Float = 0.34
        guard fx < outW && fy < outH else { return nil }
        if fx >= inW { return (u > 0 ? ch("]") : ch("["), maskTint * 0.85) }
        if fy >= inH { return (v > my ? ch("-") : ch("="), maskTint * 0.75) }
        // the eyes: two tall dark bars, moved to where it looks
        let shut = blink > 0 || asleep
        let eh: Float = shut ? 0.04 : 0.3
        let cx = look.x * 0.2, cy = my + look.y * 0.06
        for e: Float in [-0.3, 0.3] {
            if abs(u - (e + cx)) < 0.14 && abs(v - cy) < eh {
                return shut ? (ch("-"), rgb(60, 30, 24)) : (0, .zero)
            }
        }
        // the body seen through the glass: the same, a little paler and bluer
        return (fill.0, lerp(fill.1, maskTint * 0.8, 0.35))
    }
}

// MARK: - the scene

final class Workshop: Habitat {
    let seabed: Seabed
    private(set) var ground: CrabGround
    var bounds: SwimBounds
    private(set) var cam = Camera()
    var school: [Fish] = []
    var crabs: [Crab] = []
    var drifters: [Jellyfish] = []
    let crabStart = V3.zero
    let fishStart: V3
    /// no crab: the bots have the sand
    let walkable = false

    private(set) var bots: [Bot] = []
    private(set) var terminals: [Terminal] = []
    private struct Snow { var p: V3; var ph: Float; var sp: Float; var drift: Float }
    private var snow: [Snow] = []

    private let grid: Grid
    private let visW: Float
    private let visH: Float
    let topY: Float
    private let zFront: Float

    /// the spark: where its middle is, how far its rays reach, and its rays (angle, length, width)
    private let sparkAt: V3
    private let sparkR: Float
    private var rays: [(a: Float, len: Float, w: Float)] = []
    private var spin: Float = 0
    private var sway: Float = 0
    private var bobY: Float = 0
    private var nextWave: Float = 600
    private var nextMeet: Float = 12
    private var nextPulse: Float = 70
    /// seconds into the spark's glow, 0 when it is not glowing
    private var pulse: Float = 0
    private var nextFish: Float = 45
    private var fishY: Float = 0.7
    private(set) var visitor: Fish?
    private var crates: [Crate] = []
    /// the middle of the spark, where they look when it glows
    var sparkMiddle: V3 { sparkAt }

    /// how big the bots and their computers are next to the reef's crab
    static let unit: Float = 1.15
    static let botOid: UInt16 = 2000
    static let botOids: UInt16 = 12
    static let termOid: UInt16 = 1900
    static let sparkOid: UInt16 = 1800
    static let crateOid: UInt16 = 1850

    init(grid: Grid, seed: UInt64, rng: inout RNG) {
        self.grid = grid
        let gridAspect = grid.aspect
        let landscape = gridAspect >= 2.5 / 2.35
        if landscape {
            visH = 2.35
            visW = visH * gridAspect
        } else {
            visW = 2.5
            visH = visW / gridAspect
        }
        let horizon: Float = landscape ? 0.56 : 0.64
        cam.aspect = grid.cellAspect
        cam.focal = Float(grid.rows) * cam.pos.z / visH
        cam.cx = Float(grid.cols) / 2
        cam.cy = Float(grid.rows) * horizon
        topY = cam.pos.y + horizon * visH

        // the same uneven sand as the reef, without the anemone's rise
        seabed = Seabed(rx: 0.9, rz: 0.7, seed: seed, bare: true, level: false)
        bounds = SwimBounds(seabed: seabed, halfW: min(visW * 0.5, 3.8), top: min(topY, 3.6), eye: cam.pos,
                            yLo: 0.3, zLo: -0.7, zHi: 1.1, home: 0.9, homeZ: 0.7)
        let rowsBelow = max(Float(grid.rows) - cam.cy - 0.5, 1)
        // as near as a bot comes, its feet are still a little above the bottom of the picture
        zFront = clampf(cam.pos.z - cam.pos.y * cam.focal / (rowsBelow - 2) - 0.3, 0.9, 2.8)
        ground = CrabGround(seabed: seabed, halfW: min(visW * 0.5, 3.8), eye: cam.pos, zBack: -1, zFront: zFront, home: 0.9, homeZ: 0.7)
        fishStart = V3(0, 1.5, 0.6)

        // the spark stands in the middle, as tall as most of the picture
        let depth: Float = -1.0
        let k = (cam.pos.z - depth) / cam.pos.z
        sparkR = min(0.36 * visH * k, 0.44 * visW * k)
        sparkAt = V3(0, cam.pos.y + (horizon - 0.41) * visH * k, depth)
        // twelve rays, not quite even: some longer, some thinner, as in the drawn mark
        let lens: [Float] = [1.0, 0.86, 0.95, 0.8, 0.97, 0.84, 0.92, 0.78, 1.0, 0.83, 0.9, 0.8]
        let wids: [Float] = [1.0, 0.85, 0.95, 0.8, 1.0, 0.9, 0.85, 0.8, 1.0, 0.82, 0.92, 0.85]
        for i in 0..<12 {
            let a = Float(i) / 12 * TAU + 0.09 * sin(Float(i) * 2.3)
            rays.append((a, lens[i], wids[i]))
        }

        // the computers: a few, round the spark, their screens turned this way and that
        let spots: [(Float, Float, Float)] = landscape
            ? [(-0.34, 1.5, 0.9), (0.36, 0.3, -2.2), (-0.14, -0.35, -0.5)]
            : [(-0.25, 0.4, 0.85), (0.25, 0.9, -2.3), (0, 1.5, 0.6)]
        for (i, sp) in spots.enumerated() {
            let z = sp.1
            let x = sp.0 * visW * (cam.pos.z - z) / cam.pos.z
            let p = V3(x, seabed.height(x, z), z)
            terminals.append(Terminal(at: p, yaw: sp.2, oid: Workshop.termOid + UInt16(i * 3), seed: Int(seed % 1000) + i * 17))
        }

        // the bots, scattered over the sand clear of each other
        // anywhere from one to seven of them, different each time
        let n = 1 + rng.int(7)
        for i in 0..<n {
            var p = V3.zero, room: Float = -1
            for _ in 0..<24 {
                let q = place(&rng)
                let near = (bots.map(\.pos) + terminals.map(\.pos)).map { o -> Float in
                    let dx = q.x - o.x, dz = (q.z - o.z) * 0.6
                    return (dx * dx + dz * dz).squareRoot()
                }.min() ?? 9
                if near > room { room = near; p = q }
            }
            let b = Bot(at: p, yaw: rng.range(-1.2, 1.2), size: Workshop.unit * rng.range(0.94, 1.08),
                        oid: Workshop.botOid + UInt16(i) * Workshop.botOids, rng: &rng)
            bots.append(b)
        }

        // a box or two lying about, for them to carry from place to place
        for _ in 0..<(1 + rng.int(2)) {
            let p = place(&rng)
            crates.append(Crate(pos: p, yaw: rng.range(0, TAU)))
        }

        for _ in 0..<Int(40 * max(visW, visH) / 2.7) {
            snow.append(Snow(p: V3(rng.range(-visW, visW), rng.range(0.05, topY + 0.3), rng.range(-3, 3.2)),
                             ph: rng.range(0, TAU), sp: rng.range(0.4, 1.6), drift: rng.range(0.6, 1.4)))
        }
    }

    /// A place on the sand in view, for a bot to go to.
    private func place(_ rng: inout RNG) -> V3 {
        let z = rng.range(-0.45, zFront - 0.6)
        let half = max(visW * 0.5 * (cam.pos.z - z) / cam.pos.z - 0.32, 0.3)
        let x = rng.range(-half, half)
        return V3(x, seabed.height(x, z), z)
    }

    func somewhere(_ rng: inout RNG, from b: Bot) -> V3 {
        // of a few places, the one furthest from the others and from where they are going
        var taken: [V3] = terminals.map(\.pos)
        for o in bots where o !== b {
            taken.append(o.pos)
            if case .wander(let to) = o.task { taken.append(to) }
            if case .goType(let t) = o.task { taken.append(t.spot) }
        }
        var best = place(&rng), room: Float = -1
        for _ in 0..<10 {
            let p = place(&rng)
            let far = simd_length(p - b.pos)
            if far < 0.4 || far > 2.6 { continue }
            // a place further back counts as closer to the others: things there look closer together
            let near = taken.map { o -> Float in
                let dx = p.x - o.x, dz = (p.z - o.z) * 0.6
                return (dx * dx + dz * dz).squareRoot()
            }.min() ?? 9
            if near > room { room = near; best = p }
        }
        return best
    }

    /// A computer went wrong: the nearest bot with nothing to do comes over to help.
    func callHelp(_ term: Terminal, rng: inout RNG) {
        let free = bots.filter { $0.idle && $0.load == nil && $0 !== term.user }
        guard let h = free.min(by: { simd_length($0.pos - term.pos) < simd_length($1.pos - term.pos) }) else {
            // nobody to help: banging on it works in the end
            term.helper = nil
            term.mending = 6
            term.broken = true
            fixAlone.append((term, 6))
            return
        }
        term.helper = h
        h.task = .goHelp(term)
    }
    private var fixAlone: [(Terminal, Float)] = []

    /// It worked: the others close by turn to look.
    func showOff(_ term: Terminal, by b: Bot, rng: inout RNG) {
        for o in bots where o !== b && o.idle && o.load == nil && simd_length(o.pos - term.pos) < 2.2 {
            o.task = .notice(term.pos + V3(0, 0.2 * Workshop.unit, 0), rng.range(2, 3))
        }
    }

    /// A box on the sand that nobody is after.
    func looseCrate(near p: V3) -> Crate? {
        crates.filter { !$0.held && !$0.claimed }.min { simd_length($0.pos - p) < simd_length($1.pos - p) }
    }

    func freeTerminal(near p: V3, rng: inout RNG) -> Terminal? {
        let free = terminals.filter { $0.user == nil }
        guard !free.isEmpty else { return nil }
        return free.min { simd_length($0.pos - p) + rng.range(0, 1) < simd_length($1.pos - p) + rng.range(0, 1) }
    }

    /// Bots do not walk through each other or through the desks.
    func keepClear(_ b: Bot) {
        for o in bots where o !== b && !b.talks(to: o) {
            // one in front of another hides it, so depth counts for less than side to side
            let d = V3(b.pos.x - o.pos.x, 0, (b.pos.z - o.pos.z) * 0.45)
            let dist = simd_length(d), room = 0.55 * (b.s + o.s) / 2
            if dist < room && dist > 1e-4 {
                let push = d / dist * (room - dist) * 0.25
                b.pos += V3(push.x, 0, push.z / 0.45 * 0.5)
            }
        }
        for t in terminals {
            var d = b.pos - t.pos
            d.y = 0
            let dist = simd_length(d), room: Float = 0.24 * Workshop.unit
            if dist < room && dist > 1e-4 { b.pos += d / dist * (room - dist) }
        }
        // and stay in view
        let half = max(visW * 0.5 * (cam.pos.z - b.pos.z) / cam.pos.z - 0.2, 0.3)
        b.pos.x = clampf(b.pos.x, -half - 0.1, half + 0.1)
        b.pos.z = clampf(b.pos.z, -0.7, zFront - 0.4)
    }

    func step(dt: Float, t: Float, rng: inout RNG) {
        // the spark turns very slowly and sways a little, on its own
        spin = t * 0.06
        sway = 0.22 * sin(t * 0.17)
        bobY = 0.025 * sin(t * 0.29)
        nextWave -= dt
        if nextWave <= 0 {
            // once every ten minutes, by one bot
            nextWave = 600
            let free = bots.filter { $0.idle && $0.awe <= 0 }
            if !free.isEmpty { free[rng.int(free.count)].task = .wave(rng.range(2.5, 4)) }
        }
        // two of them get together for a chat
        nextMeet -= dt
        if nextMeet <= 0 {
            nextMeet = rng.range(25, 55)
            let free = bots.filter { $0.idle && $0.load == nil && $0.awe <= 0 }
            if free.count >= 2 {
                let a = free[rng.int(free.count)]
                let b = free.filter { $0 !== a }.min { simd_length($0.pos - a.pos) < simd_length($1.pos - a.pos) }!
                a.task = .meet(b)
                b.task = .await(a, 14)
            }
        }
        // every few minutes the spark glows, and everyone stops to look up at it
        nextPulse -= dt
        if nextPulse <= 0 {
            nextPulse = rng.range(150, 300)
            pulse = 0.001
            for b in bots { b.awe = rng.range(2.8, 3.6) }
        }
        if pulse > 0 { pulse += dt; if pulse > 3 { pulse = 0 } }
        // now and then a small fish swims through
        if let fish = visitor {
            fish.phase += TAU * 1.7 * dt
            fish.pos += fish.F * (0.32 * dt)
            fish.pos.y = fishY + 0.05 * sin(fish.phase * 0.12)
            if abs(fish.pos.x) > visW * 0.75 { visitor = nil }
        } else {
            nextFish -= dt
            if nextFish <= 0 {
                nextFish = rng.range(120, 240)
                let fish = Fish(size: 0.42, oid: 1)
                let dir: Float = rng.uni() < 0.5 ? 1 : -1
                fishY = rng.range(0.55, 0.95)
                fish.pos = V3(-dir * visW * 0.72, fishY, rng.range(-0.1, 0.7))
                fish.yaw = dir > 0 ? 0 : .pi
                fish.F = V3(dir, 0, 0)
                fish.U = V3(0, 1, 0)
                fish.S = simd_cross(fish.F, fish.U)
                fish.effort = 0.45
                visitor = fish
                // some of them turn to watch it go by
                for b in bots where b.idle && b.load == nil && rng.uni() < 0.6 { b.task = .follow(rng.range(6, 10)) }
            }
        }
        for b in bots { b.update(dt: dt, t: t, rng: &rng, place: self) }
        for term in terminals { term.step(dt) }
        for k in fixAlone.indices.reversed() {
            fixAlone[k].1 -= dt
            if fixAlone[k].1 <= 0 { fixAlone[k].0.broken = false; fixAlone.remove(at: k) }
        }
        for i in 0..<snow.count {
            var s = snow[i]
            s.p.x += (0.03 * s.drift + 0.015 * sin(t * 0.2 + s.ph)) * dt
            s.p.y += (-0.012 + 0.01 * sin(t * 0.31 + s.ph * 2)) * dt
            if s.p.x > visW { s.p.x -= 2 * visW }
            if s.p.y < 0.03 { s.p.y = topY + 0.3 }
            snow[i] = s
        }
    }

    func current(_ t: Float) -> V3 { V3(0.008 + 0.005 * sin(t * 0.2), 0, 0) }

    func look(_ t: Float) {
        cam.pos.x = 0.2 * sin(t * 0.045)
        cam.pos.y = 0.45 + 0.03 * sin(t * 0.037)
    }

    // MARK: drawing

    func draw(_ buf: CellBuffer, t: Float, cast: (Camera) -> Void, silt: (Camera) -> Void) {
        drawSeabed(buf)
        drawSpark(buf, t)
        for term in terminals { term.draw(buf, cam) }
        for c in crates where !c.held {
            let f = V3(sin(c.yaw), 0, cos(c.yaw)), r = V3(cos(c.yaw), 0, -sin(c.yaw)), u = Workshop.unit
            box(buf, cam, c.pos + V3(0, 0.045 * u, 0), r * (0.06 * u), V3(0, 0.045 * u, 0), f * (0.04 * u), mat: Mat.crate, oid: Workshop.crateOid)
        }
        for b in bots { b.draw(buf, cam, time: t) }
        visitor?.draw(buf, cam, time: t)
        drawSnow(buf, t)
        drawBubbles(buf)
        drawZeds(buf)
    }

    private func drawZeds(_ buf: CellBuffer) {
        for bot in bots {
            for z in bot.zeds {
                let p = cam.project(z.p)
                if p.z < 0.6 { continue }
                let fade = 1 - smooth(2.2, 3.2, z.age)
                buf.plot(V3(p.x, p.y, p.z - 0.05), z.age < 1 ? ch("z") : ch("Z"), rgb(200, 215, 255) * (0.85 * fade))
            }
        }
    }

    /// A point of the spark, from its own plane (x right, y up, z out of it) into the water.
    @inline(__always) private func sparkPoint(_ p: V3) -> V3 {
        let cs = cos(spin), sn = sin(spin)
        let q = V3(p.x * cs - p.y * sn, p.x * sn + p.y * cs, p.z)
        let cy = cos(sway), sy = sin(sway)
        let r = V3(q.x * cy + q.z * sy, q.y, -q.x * sy + q.z * cy)
        return sparkAt + V3(0, bobY, 0) + r
    }

    private func drawSpark(_ buf: CellBuffer, _ t: Float) {
        let R = sparkR
        let thick: Float = 0.05 * R
        let cy = cos(sway), sy = sin(sway)
        let normal = V3(sy, 0, cy)
        let lf = 0.45 + 0.55 * max(0, simd_dot(normal, norm(V3(-0.3, 0.5, 0.8))))
        let oid = Workshop.sparkOid
        func vtx(_ x: Float, _ y: Float, _ z: Float, _ rr: Float, _ ray: Float, _ l: Float) -> Vtx {
            Vtx(s: cam.project(sparkPoint(V3(x, y, z))), lum: l, p: V3(rr, ray, 0))
        }
        let core: Float = 0.2
        // the middle: a disc the rays grow out of
        let n = 36
        let mid = vtx(0, 0, thick, 0, -1, lf)
        for i in 0..<n {
            let a0 = Float(i) / Float(n) * TAU, a1 = Float(i + 1) / Float(n) * TAU
            buf.tri(mid, vtx(core * R * cos(a0), core * R * sin(a0), thick, core, -1, lf),
                    vtx(core * R * cos(a1), core * R * sin(a1), thick, core, -1, lf), mat: Mat.spark, oid: oid)
        }
        for (k, ray) in rays.enumerated() {
            let dir = SIMD2<Float>(cos(ray.a), sin(ray.a)), side = SIMD2<Float>(-dir.y, dir.x)
            let len = ray.len * R
            let wb = 0.085 * R * ray.w, wt = 0.062 * R * ray.w
            let r0 = 0.12 * R
            // the outline of a ray: up one side, round its end, down the other
            var pts: [SIMD2<Float>] = [dir * r0 + side * wb]
            let shaft = len - wt
            pts.append(dir * shaft + side * wt)
            for j in 1..<8 {
                let a = Float(j) / 8 * .pi
                pts.append(dir * shaft + (side * cos(a) + dir * sin(a)) * wt)
            }
            pts.append(dir * shaft - side * wt)
            pts.append(dir * r0 - side * wb)
            let ri = Float(k)
            let o = vtx(0, 0, thick, 0, ri, lf)
            for j in 0..<(pts.count - 1) {
                let a = pts[j], b = pts[j + 1]
                let ra = simd_length(a) / R, rb = simd_length(b) / R
                buf.tri(o, vtx(a.x, a.y, thick, ra, ri, lf), vtx(b.x, b.y, thick, rb, ri, lf), mat: Mat.spark, oid: oid)
                // its edge, seen when the spark is turned a little away
                let e = norm(simd_cross(V3(b.x - a.x, b.y - a.y, 0), V3(0, 0, 1)))
                let ew = sparkPoint(V3(e.x, e.y, 0)) - sparkPoint(.zero)
                let le = 0.25 + 0.45 * max(0, simd_dot(norm(ew), lightDir))
                let a0 = vtx(a.x, a.y, thick, ra, ri, le), b0 = vtx(b.x, b.y, thick, rb, ri, le)
                let a1 = vtx(a.x, a.y, -thick, ra, ri, le), b1 = vtx(b.x, b.y, -thick, rb, ri, le)
                buf.tri(a0, b0, b1, mat: Mat.spark, oid: oid)
                buf.tri(a0, b1, a1, mat: Mat.spark, oid: oid)
            }
        }
    }

    private func sparkCell(_ buf: CellBuffer, _ c: Int, _ r: Int, _ i: Int, _ t: Float) -> (UInt8, V3) {
        let p = buf.par[i]
        var l = buf.lum[i]
        // light that slides slowly over its face, as through water
        let ripple = vnoise(Float(c) * 0.11 + t * 0.12, Float(r) * 0.2 - t * 0.07)
        l *= 0.78 + 0.42 * ripple
        l *= 0.85 + 0.2 * smooth(1, 0, p.x)
        // the glow: a wave of light from the middle outwards, and back
        var glow: Float = 0
        if pulse > 0 {
            let front = pulse * 0.9
            glow = 1.2 * exp(-pow((p.x - front) * 3, 2)) * smooth(3, 2, pulse) + 0.8 * sin(.pi * min(pulse / 3, 1))
        }
        let hot = lerp(clay, rgb(255, 222, 180), 0.75 * min(glow, 1))
        l = min(1, l * (1 + 0.6 * glow))
        let e = buf.rim(c, r)
        if e.edge { return (rimGlyph(e.gx, e.gy, round: true), hot * min(1.3, (0.55 + 0.4 * l) * (1 + 0.4 * glow))) }
        let ramp = Workshop.sparkRamp
        let k = min(Int(pow(clamp01(l), 0.9) * Float(ramp.count)), ramp.count - 1)
        return (ramp[k], hot * min(1.3, (0.42 + 0.68 * l) * (1 + 0.5 * glow)))
    }

    static let sparkRamp: [UInt8] = Array(":=+*x#%&@".utf8)
    static let botRamp: [UInt8] = Array(":=+x#%@".utf8)
    static let tankRamp: [UInt8] = Array(":|I#H@".utf8)

    private func botCell(_ buf: CellBuffer, _ c: Int, _ r: Int, _ i: Int) -> (UInt8, V3) {
        let p = buf.par[i]
        let id = buf.oid[i]
        // lighter towards the top of each upright face
        let face = Int(p.z.rounded())
        let upright: Float = face >= 4 ? p.y : (face <= 1 ? p.x : 1)
        let l = buf.lum[i] * (0.78 + 0.14 * (upright + 1))
        let k = Int((id - Workshop.botOid) / Workshop.botOids)
        let part = (id - Workshop.botOid) % Workshop.botOids
        let e = buf.rim(c, r)
        if e.edge { return (rimGlyph(e.gx, e.gy, round: true), botClay * (0.45 + 0.5 * l)) }
        let ramp = Workshop.botRamp
        let g = ramp[min(Int(pow(l, 0.85) * Float(ramp.count)), ramp.count - 1)]
        let fill = (g, botClay * (0.42 + 0.7 * l))
        if part == 0 && face == 4, k < bots.count, let f = bots[k].face(p.x, p.y, fill) { return f }
        return fill
    }

    private func drawSnow(_ buf: CellBuffer, _ time: Float) {
        let blue = rgb(104, 160, 250)
        for s in snow {
            let p = cam.project(s.p)
            if p.z < 0.6 { continue }
            let w = 0.5 + 0.5 * sin(time * s.sp + s.ph)
            let b = 0.3 + 0.7 * w * w
            let g: UInt8 = b < 0.5 ? ch(".") : (b < 0.8 ? ch("+") : ch("*"))
            buf.plot(p, g, blue * (b * (0.4 + 0.5 * cam.fog(p.z))))
        }
    }

    private func drawBubbles(_ buf: CellBuffer) {
        let pale = rgb(170, 214, 255)
        for bot in bots {
            for b in bot.bubbles where b.delay <= 0 {
                let p = cam.project(b.p)
                if p.z < 0.6 { continue }
                let g: UInt8 = b.size < 0.3 ? ch(".") : (b.size < 0.6 ? ch("o") : ch("O"))
                buf.plot(V3(p.x, p.y, p.z - 0.05), g, pale * (0.85 * cam.fog(p.z)))
            }
        }
    }

    /// The seabed, column by column from the eye outwards, as on the reef.
    private func drawSeabed(_ buf: CellBuffer) {
        let cols = grid.cols, rows = grid.rows
        let k = 1 / (cam.focal * cam.aspect)
        for c in 0..<cols {
            let dx = (Float(c) + 0.5 - cam.cx) * k
            var top = rows
            var d: Float = 1.2
            while d < 13 && top > 0 {
                let wx = cam.pos.x + dx * d, wz = cam.pos.z - d
                let h = seabed.height(wx, wz)
                let row = cam.cy - (h - cam.pos.y) * cam.focal / d
                let first = max(Int((row - 0.5).rounded(.up)), 0)
                if first < top {
                    for r in first..<top {
                        let i = r * cols + c
                        buf.depth[i] = d
                        buf.mat[i] = Mat.sand
                        buf.par[i] = V3(wx, h, wz)
                    }
                    top = first
                }
                d += max(0.03, d * 0.015)
            }
        }
    }

    private func sand(_ buf: CellBuffer, _ c: Int, _ r: Int, _ i: Int, _ time: Float) -> (UInt8, V3) {
        let cols = grid.cols
        let p = buf.par[i], zd = buf.depth[i]
        let (sx, sz) = seabed.slope(p.x, p.z)
        let fade = smooth(12.5, 7.5, zd)
        if fade <= 0 { return (0, .zero) }
        let down = Float(r) + 0.5 - cam.cy
        let lip = r > 0 && down > 1.6 && zd < 7 && buf.mat[i - cols] == Mat.sand
            && buf.depth[i - cols] > zd * down / (down - 1) * 1.25 + 0.3
        guard c & 1 == 0 || lip else { return (0, .zero) }
        var b = 0.4 + 0.6 * vnoise(p.x * 1.25 + time * 0.07, p.z * 1.25 - time * 0.05)
        b *= clampf(0.62 + 4.5 * (0.7 * sx - 0.45 * sz), 0.12, 1.5)
        if lip { b = max(b, 0.7) * 1.25 }
        b *= 1 + 0.35 * sin(p.z * 11 + 4 * vnoise(p.x * 0.7, p.z * 0.7)) * smooth(6.5, 3.5, zd)
        b *= fade
        // dark under each bot and each desk
        for bot in bots {
            let dx = p.x - bot.pos.x, dz = (p.z - bot.pos.z) * 1.3
            b *= 0.25 + 0.75 * smooth(0.1 * bot.s, 0.3 * bot.s, (dx * dx + dz * dz).squareRoot())
        }
        for t in terminals {
            let dx = p.x - t.pos.x, dz = (p.z - t.pos.z) * 1.3
            b *= 0.3 + 0.7 * smooth(0.12, 0.3, (dx * dx + dz * dz).squareRoot())
        }
        if b <= 0.1 { return (0, .zero) }
        // warmer near the spark
        let dx = p.x - sparkAt.x, dz = p.z - sparkAt.z
        let warm = 0.35 * exp(-(dx * dx + dz * dz) / 2.2)
        let base = lerp(V3(0.56, 0.58, 0.68), V3(0.80, 0.56, 0.46), warm)
        return (b > 0.52 ? ch(":") : ch("."), base * (0.3 + 0.55 * min(b, 1.3)))
    }

    /// Light falls through the water in slanted lanes, as on the reef.
    @inline(__always) private func background(_ c: Int, _ r: Int, _ time: Float) -> (UInt8, V3) {
        let lane = c + r
        if lane % 3 == 0 {
            let density = grid.density
            let band = vnoise(Float(lane) * 0.042 / density + time * 0.025, 3.7)
            var inten = max(0, band - 0.56) / 0.44
            inten *= smooth(cam.cy + 8 * density, cam.cy - 14 * density, Float(r))
            if inten > 0.04 {
                let shift = Int(time * 1.3 * density)
                if hash01(lane, floorDiv(r - shift, max(Int((4 * density).rounded()), 1))) < 0.5 {
                    return (ch("/"), V3(0.30, 0.37, 0.52) * (0.18 + 0.6 * inten))
                }
            }
        }
        return (0, .zero)
    }

    func resolve(_ buf: CellBuffer, _ c: Int, _ r: Int, t time: Float) -> Bool {
        let i = r * grid.cols + c
        switch buf.mat[i] {
        case Mat.empty:
            (buf.glyph[i], buf.color[i]) = background(c, r, time)
            return false
        case Mat.sand:
            var (g, col) = sand(buf, c, r, i, time)
            if g == 0 { (g, col) = background(c, r, time) }
            buf.glyph[i] = g
            buf.color[i] = col
            return false
        case Mat.spark:
            (buf.glyph[i], buf.color[i]) = sparkCell(buf, c, r, i, time)
            return true
        case Mat.bot:
            (buf.glyph[i], buf.color[i]) = botCell(buf, c, r, i)
            return true
        case Mat.gear:
            let l = buf.lum[i]
            let e = buf.rim(c, r)
            let v = buf.par[i].y
            if e.edge {
                buf.glyph[i] = rimGlyph(e.gx, e.gy, round: true)
                buf.color[i] = tankTint * (0.45 + 0.5 * l)
            } else if v > 0.45 && v < 0.75 {
                // a dark band round the neck of the tank
                buf.glyph[i] = ch("=")
                buf.color[i] = rgb(60, 66, 80) * (0.8 + 0.6 * l)
            } else {
                let ramp = Workshop.tankRamp
                buf.glyph[i] = ramp[min(Int(pow(l, 0.85) * Float(ramp.count)), ramp.count - 1)]
                buf.color[i] = tankTint * (0.4 + 0.65 * l)
            }
            return true
        case Mat.desk:
            let l = buf.lum[i]
            let e = buf.rim(c, r)
            // drawn in outline, faintly, so the bots stand out in front of them
            buf.glyph[i] = e.edge ? rimGlyph(e.gx, e.gy, round: false) : (l > 0.7 ? ch("=") : ch(":"))
            buf.color[i] = deskTint * (e.edge ? 0.4 + 0.5 * l : 0.25 + 0.35 * l)
            return true
        case Mat.crate:
            let l = buf.lum[i]
            let e = buf.rim(c, r)
            let brown = rgb(176, 128, 78)
            // a strip of tape across the top
            let tape = abs(buf.par[i].x) < 0.15 && Int(buf.par[i].z.rounded()) == 2
            buf.glyph[i] = e.edge ? rimGlyph(e.gx, e.gy, round: false) : (tape ? ch("=") : (l > 0.6 ? ch("#") : ch("+")))
            buf.color[i] = (tape ? rgb(210, 190, 150) : brown) * (0.4 + 0.6 * l)
            return true
        case Mat.mug:
            let l = buf.lum[i]
            let e = buf.rim(c, r)
            buf.glyph[i] = e.edge ? rimGlyph(e.gx, e.gy, round: true) : ch("U")
            buf.color[i] = rgb(235, 235, 240) * (0.45 + 0.55 * l)
            return true
        case Mat.screen:
            let id = buf.oid[i]
            let k = Int((id - Workshop.termOid) / 3)
            let p = buf.par[i]
            if k < terminals.count { (buf.glyph[i], buf.color[i]) = terminals[k].glass(p.x, p.y) }
            return true
        default:
            return false
        }
    }

    /// The screens light the water just in front of them a little.
    func finish(_ buf: CellBuffer, backdrop: inout [V3], t: Float) {
        for i in 0..<buf.count where buf.mat[i] == Mat.screen {
            backdrop[i] += V3(0.02, 0.06, 0.06)
        }
    }
}
