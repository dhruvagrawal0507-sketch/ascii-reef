import Foundation
import simd
#if canImport(IOKit)
import IOKit.ps
#endif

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
    static let clamShell: UInt8 = 22  // the little clam that hides the pearl
    static let bigBubble: UInt8 = 23  // the big bubble a tank burps out
    static let pearl: UInt8 = 24   // the pearl, glowing
    static let bottle: UInt8 = 25  // the bottle with a message in it, and the note
    static let flood: UInt8 = 26   // a floodlight on its pole, at night
    static let clock: UInt8 = 27   // the clock screen at the top, drawn as it is to be seen
}

/// Whether the Mac is running on its battery, or in Low Power Mode: then one bot does the gardening.
enum PowerCheck {
    static func onBattery() -> Bool {
        #if canImport(IOKit)
        if ProcessInfo.processInfo.isLowPowerModeEnabled { return true }
        guard let info = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
              let kind = IOPSGetProvidingPowerSourceType(info)?.takeUnretainedValue() else { return false }
        return (kind as String) == "Battery Power"
        #else
        return false
        #endif
    }
}

/// A flat round disc that always faces the eye: a bubble, a pearl. Its cells carry (u, v, 0), -1...1 across it.
private func disc(_ buf: CellBuffer, _ cam: Camera, _ c: V3, radius: Float, mat: UInt8, oid: UInt16) {
    let n = 18
    let mid = Vtx(s: cam.project(c), lum: 1, p: V3(0, 0, 0))
    for k in 0..<n {
        let a0 = Float(k) / Float(n) * TAU, a1 = Float(k + 1) / Float(n) * TAU
        let p0 = c + V3(cos(a0), sin(a0), 0) * radius, p1 = c + V3(cos(a1), sin(a1), 0) * radius
        buf.tri(mid, Vtx(s: cam.project(p0), lum: 1, p: V3(cos(a0), sin(a0), 0)),
                Vtx(s: cam.project(p1), lum: 1, p: V3(cos(a1), sin(a1), 0)), mat: mat, oid: oid)
    }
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
    /// a pearl on a little stand, brought here from a clam
    var trophy = false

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
        if trophy {
            let foot = trophyAt - up * (0.026 * u)
            box(buf, cam, foot, side * (0.016 * u), up * (0.007 * u), out * (0.016 * u), mat: Mat.desk, oid: oid + 2)
            disc(buf, cam, trophyAt, radius: 0.016 * u, mat: Mat.pearl, oid: Workshop.pearlOid + 1 + (oid - Workshop.termOid) / 3)
        }
    }

    /// where the pearl sits on the desk
    var trophyAt: V3 {
        let u = Workshop.unit
        return pos + V3(0, Terminal.height + 0.04 * u, 0) - side * (Terminal.width / 2 - 0.03 * u) + out * (Terminal.depth / 2 - 0.035 * u)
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
        /// in the morning: out of sight for a while, then walking in from the side
        case offstage(Float, V3)
        case enter(V3)
        /// at night: off to the pile, to sleep there till morning
        case goSleep(V3)
        /// on battery: off to the sea grass, then trimming it and planting more
        case goGarden(V3)
        case tend(Float, Float)
        /// after the big bubble its tank burped out
        case chase
        /// sweeping a metal detector over the sand on its way somewhere; then it has found the clam
        case detect(V3, Float)
        case found
        /// coming over to see the pearl
        case gather(V3)
        /// taking the pearl to a desk
        case deliver(Terminal)
        /// to the bottle that sank, then holding up the note that was in it
        case goBottle
        case read(Float)
        /// walking into the kelp; caught in it; pulling another one out of it from one side or the other
        case toKelp(V3)
        case tangled(Float)
        case rescue(Bot, Float)
    }

    enum Load { case crate(Crate), mug, pearl, bottle }

    /// on its way to talk to this one, or talking to it: they may stand close
    func talks(to o: Bot) -> Bool {
        switch task {
        case .meet(let x), .await(let x, _), .chat(let x, _, _), .rescue(let x, _): return x === o
        case .tangled: if case .rescue(let x, _) = o.task { return x === self } else { return false }
        // helping at a computer, side by side with the one it belongs to
        case .goHelp(let t), .help(let t): return t.user === o
        case .fix(let t): return t.helper === o
        case .sleep, .goSleep:
            // asleep in a heap, close together
            switch o.task { case .sleep, .goSleep: return true; default: return false }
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

    /// on its way to somewhere
    var onItsWay: Bool {
        switch task {
        case .goType, .goHelp, .toKelp, .goBottle, .deliver, .goSleep, .goGarden, .wander, .fetch, .gather, .meet: return true
        default: return false
        }
    }

    /// out of sight, or walking in: it may be outside the picture
    var arriving: Bool {
        switch task { case .offstage, .enter: return true; default: return false }
    }

    /// pulling another out of the kelp, and in place to do it
    var pullingNow: Bool { pulling > 0.6 }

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
    /// this time round, it is one of those that stop to watch the fish
    var watchesFish = false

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
    /// metal detector out; snipping grass; patting a sprout in; holding a note up; pulling; flailing in the kelp; reaching up
    private var detecting: Float = 0
    private var snipping: Float = 0
    private var planting: Float = 0
    private var reading: Float = 0
    private var pulling: Float = 0
    private var flailing: Float = 0
    private var reaching: Float = 0
    /// which it does at the sea grass now: 0 snips, 1 plants
    private var gardenMove = 0
    private var gardenMoves = 0
    /// its body twisted on its legs, as it struggles
    private var twist: Float = 0
    private var asleep = false
    private var nextZed: Float = 0
    private var hop: Float = 0
    private var hopV: Float = 0
    private var tilt: Float = 0
    private var feet: [Foot]
    private(set) var vel = V3.zero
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

    /// Puts it somewhere else at once, feet and all.
    func move(to p: V3, yaw y: Float, ground: Seabed) {
        pos = p
        yaw = y
        vel = .zero
        for i in feet.indices {
            feet[i].at = homeOf(i, ground: ground)
            feet[i].t = 1
        }
    }

    /// Lets go of whatever it has: its computer, what it carries. For when night falls.
    func dropAll(place: Workshop) {
        for term in place.terminals {
            if term.user === self { term.user = nil }
            if term.helper === self { term.helper = nil }
        }
        if case .crate(let c) = load {
            c.pos = pos + fwd * (0.2 * s)
            c.pos.y = place.seabed.height(c.pos.x, c.pos.z)
            c.held = false
            c.claimed = false
        }
        if case .pearl = load, let term = place.terminals.first(where: { !$0.trophy }) { term.trophy = true }
        load = nil
    }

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
        var wantDetect: Float = 0, wantSnip: Float = 0, wantPlant: Float = 0, wantRead: Float = 0
        var wantPull: Float = 0, wantFlail: Float = 0, wantReach: Float = 0, wantTwist: Float = 0
        var slow: Float = 1
        asleep = false

        if awe > 0 {
            // the spark has lit up: everyone stops where they are and looks up at it
            awe -= dt
            let head = V3(pos.x, bodyY, pos.z)
            let to = place.sparkMiddle - head
            lookTo = SIMD2(clampf(simd_dot(to, right) * 1.5, -1, 1), clampf(to.y * 2, -0.5, 1))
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
                default: break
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
            if hop <= 0 && hopV <= 0 && left > 1.2 { hopV = 0.16 * s }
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
            if left <= 0 { task = .look(rng.range(2, 3)); hopV = 0.14 * s } else { task = .sleep(left) }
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
            if let fish = place.visitor, place.fishInView {
                let d = fish.pos - V3(pos.x, bodyY, pos.z)
                turnTo = atan2(d.x, d.z)
                lookTo = SIMD2(clampf(simd_dot(d, right) * 1.5, -1, 1), clampf(d.y * 1.6, -0.5, 1))
            } else {
                left = 0
            }
            task = left <= 0 ? .look(rng.range(1, 2)) : .follow(left)
        case .offstage(var left, let to):
            left -= dt
            task = left <= 0 ? .enter(to) : .offstage(left, to)
        case .enter(let to):
            (speed, turnTo) = head(to: to, dt: dt)
            if speed < 0 { speed = 0; task = .look(rng.range(1.5, 3)) }
        case .goSleep(let to):
            (speed, turnTo) = head(to: to, dt: dt, near: 0.1)
            if speed < 0 { speed = 0; task = .sleep(1e9) }
        case .goGarden(let to):
            (speed, turnTo) = head(to: to, dt: dt, near: 0.04)
            if speed < 0 { speed = 0; task = .tend(rng.range(30, 50), 0.6) }
        case .tend(var left, var act):
            left -= dt
            act -= dt
            let g = place.gardenAt
            turnTo = atan2(g.x - pos.x, g.z - pos.z)
            lookTo = SIMD2(0.25 * sin(clock * 0.7), -0.7)
            if act <= 0 {
                act = rng.range(2.2, 3)
                gardenMoves += 1
                // trims the tallest blade it can reach, or plants a new one
                gardenMove = rng.uni() < 0.6 && place.snip(by: self, rng: &rng) ? 0 : (place.sow(by: self, rng: &rng) ? 1 : 2)
            }
            if gardenMove == 0 { wantSnip = 1 } else if gardenMove == 1 { wantPlant = 1; wantSit = 0.6 }
            if !place.battery || left <= 0 {
                task = .look(rng.range(1.5, 3))
            } else if gardenMoves >= 4 && act > 2 {
                // round to another side of the patch
                gardenMoves = 0
                task = .goGarden(place.gardenSpot(&rng))
            } else {
                task = .tend(left, act)
            }
        case .chase:
            guard let bb = place.big, bb.chaser === self else { task = .look(rng.range(1, 2)); break }
            let d = V3(bb.p.x - pos.x, 0, bb.p.z - pos.z)
            let up = bb.p.y - bodyY
            lookTo = SIMD2(clampf(simd_dot(d, right) * 3, -1, 1), clampf(up * 3, -0.3, 1))
            if bb.falling {
                // it is coming down: stand still under it, looking up
                turnTo = atan2(d.x, d.z)
            } else {
                let far = simd_length(d)
                (speed, turnTo) = head(to: bb.p - norm(d, fwd) * (0.1 * s), dt: dt, near: 0.06)
                if speed < 0 { speed = 0 }
                speed *= 1.5
                // little hops after it, arms up, when it is close
                if far < 0.45 * s && hop <= 0 && hopV <= 0 && rng.uni() < dt * 1.6 { hopV = 0.2 * s }
                wantReach = hop > 0.005 * s || far < 0.3 * s ? 1 : 0.3
            }
        case .detect(let to, var left):
            left -= dt
            wantDetect = 1
            slow = 0.55
            lookTo = SIMD2(0.25 * sin(clock * 1.3), -0.65)
            (speed, turnTo) = head(to: to, dt: dt, near: 0.05)
            // time's up: it finds the clam where it is, whether or not it got to the spot
            if speed < 0 || left <= 0 {
                speed = 0
                if left <= 0 {
                    task = .found
                    place.clamFound(by: self, rng: &rng)
                } else {
                    task = .detect(place.somewhere(&rng, from: self), left)
                }
            } else {
                task = .detect(to, left)
            }
        case .found:
            guard let h = place.hunt else { task = .look(rng.range(1, 2)); break }
            wantDetect = h.stage < 2 ? 1 : 0
            let d = h.at - pos
            turnTo = atan2(d.x, d.z)
            lookTo = SIMD2(0, -0.6)
            // the pearl! arms up
            if h.stage == 2 && h.t < 1.6 { wantCheer = 1; lookTo = SIMD2(0, 0.3) }
        case .gather(let to):
            (speed, turnTo) = head(to: to, dt: dt, near: 0.05)
            if speed < 0 {
                speed = 0
                task = .notice(place.hunt.map { $0.at + V3(0, 0.03, 0) } ?? to, rng.range(4, 6))
            }
        case .deliver(let term):
            let spot = term.user === self ? term.spot : term.helpSpot
            (speed, turnTo) = head(to: spot, dt: dt)
            if speed < 0 {
                speed = 0
                term.trophy = true
                if term.user === self { term.user = nil }
                load = nil
                task = .cheer(rng.range(1.6, 2.2))
            }
        case .goBottle:
            guard let bt = place.bottle, bt.landed, !bt.rising else { task = .look(rng.range(1, 2)); break }
            (speed, turnTo) = head(to: bt.p - norm(V3(bt.p.x - pos.x, 0, bt.p.z - pos.z), fwd) * (0.2 * s), dt: dt, near: 0.05)
            if speed < 0 {
                speed = 0
                bt.open = true
                load = .bottle
                task = .read(rng.range(6, 7.5))
            }
        case .read(var left):
            // turns to the eye and holds the note up for it to read
            let eye = place.cam.pos
            let toEye = atan2(eye.x - pos.x, eye.z - pos.z)
            turnTo = toEye
            lookTo = SIMD2(0, 0.1)
            if abs(wrapAngle(toEye - yaw)) < 0.3 {
                wantRead = 1
                left -= dt
            }
            if left <= 0 {
                load = nil
                place.bottle?.rising = true
                task = .cheer(rng.range(1, 1.5))
            } else {
                task = .read(left)
            }
        case .toKelp(let to):
            (speed, turnTo) = head(to: to, dt: dt, near: 0.12)
            if speed < 0 {
                speed = 0
                task = .tangled(rng.range(8, 9.5))
                place.callRescue(self, rng: &rng)
            }
        case .tangled(var left):
            // caught: it twists and flails, eyes darting
            left -= dt
            wantFlail = 1
            wantTwist = 0.3 * sin(clock * 5.5) + 0.12 * sin(clock * 9.1)
            glance(rng: &rng, up: false)
            // helpers pulling get it out sooner
            let pullers = place.bots.filter { if case .rescue(let x, _) = $0.task { return x === self && $0.pullingNow } else { return false } }.count
            left -= dt * 1.2 * Float(pullers)
            if left <= 0 {
                // free! a hop away from the kelp and a cheer
                hopV = 0.2 * s
                vel = norm(V3(pos.x - place.kelpAt.x, 0, pos.z - place.kelpAt.z), V3(1, 0, 0)) * (0.25 * s)
                task = .cheer(rng.range(1.6, 2.2))
            } else {
                task = .tangled(left)
            }
        case .rescue(let other, let side):
            guard case .tangled = other.task else { task = .cheer(rng.range(1, 1.6)); break }
            // stand off to one side of it, away from the kelp, and pull
            let away = norm(V3(other.pos.x - place.kelpAt.x, 0, other.pos.z - place.kelpAt.z), V3(1, 0, 0))
            let a = side * 0.6
            let dir = V3(away.x * cos(a) - away.z * sin(a), 0, away.x * sin(a) + away.z * cos(a))
            let spot = other.pos + dir * (0.4 * s)
            let d = V3(other.pos.x - pos.x, 0, other.pos.z - pos.z)
            if simd_length(V3(spot.x - pos.x, 0, spot.z - pos.z)) > 0.06 {
                (speed, turnTo) = head(to: spot, dt: dt, near: 0.06)
                if speed < 0 { speed = 0 }
            } else {
                turnTo = atan2(d.x, d.z)
                if abs(wrapAngle(atan2(d.x, d.z) - yaw)) < 0.35 { wantPull = 1 }
            }
            lookTo = SIMD2(0, 0)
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
        // a fish going by: those of them that care, typing or walking, turn their heads to watch it
        if awe <= 0, watchesFish, let fish = place.visitor, place.fishInView {
            switch task {
            case .type, .goType, .wander, .fetch:
                let d = fish.pos - V3(pos.x, bodyY, pos.z)
                lookTo = SIMD2(clampf(simd_dot(d, right) * 1.5, -1, 1), clampf(d.y * 1.6, -0.5, 1))
            default: break
            }
        }
        // with its arms full it walks, but does not type or throw its hands up
        if load != nil { wantCheer = 0; wantType = 0 }
        speed *= slow
        // a long time walking and not there yet: something is in the way, so it does without
        // counted while it is on its way somewhere, turning or stepping: stuck turning back and forth counts too
        walking = onItsWay ? walking + dt : 0
        if walking > 35 {
            walking = 0
            giveUp(&rng)
        }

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
        let holding: Float
        switch load { case .crate, .mug, .pearl: holding = 1; default: holding = 0 }
        carrying += (holding - carrying) * min(1, dt * 5)
        detecting += (wantDetect - detecting) * min(1, dt * 4)
        snipping += (wantSnip - snipping) * min(1, dt * 5)
        planting += (wantPlant - planting) * min(1, dt * 4)
        reading += (wantRead - reading) * min(1, dt * 4)
        pulling += (wantPull - pulling) * min(1, dt * 5)
        flailing += (wantFlail - flailing) * min(1, dt * 6)
        reaching += (wantReach - reaching) * min(1, dt * 6)
        twist += (wantTwist - twist) * min(1, dt * 8)

        // a hop when cheering: a little jump and down again
        if hopV != 0 || hop > 0 {
            hopV -= 0.25 * s * dt   // in water: a slow rise and a slow, floating fall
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
        // leaning back to pull, with a tug now and then; bending to the sand to plant
        lean += pulling * (0.2 + 0.06 * sin(clock * 6))
        lean -= planting * 0.15
        lean += reaching * 0.12
        tilt += (lean - tilt) * min(1, dt * 4)

        stepFeet(dt: dt, ground: place.seabed)
        let groundY = feet.reduce(Float(0)) { $0 + ($1.stepping ? $1.from.y : $1.at.y) } / 4
        pos.y = groundY
        bodyY = groundY + Bot.leg * s * (1 - 0.6 * sit) + Bot.halfH * s + hop + bob(dt)

        breathe(dt: dt, rng: &rng, top: place.topY)
    }

    private var walking: Float = 0

    private func giveUp(_ rng: inout RNG) {
        switch task {
        case .goType(let term):
            if term.user === self { term.user = nil }
            task = .look(rng.range(1, 2))
        case .deliver(let term):
            term.trophy = true
            if term.user === self { term.user = nil }
            load = nil
            task = .cheer(rng.range(1.2, 1.8))
        case .goSleep: task = .sleep(1e9)
        case .goGarden: task = .tend(rng.range(20, 35), 0.5)
        case .gather(let at): task = .notice(at, rng.range(3, 5))
        case .toKelp: task = .look(rng.range(1, 2))
        case .enter, .offstage, .chase, .detect: break
        default: task = .look(rng.range(1, 2))
        }
    }

    /// Turn to the target, then walk to it. Negative speed: it is there.
    private func head(to target: V3, dt: Float, near: Float = 0.03) -> (Float, Float?) {
        let d = V3(target.x - pos.x, 0, target.z - pos.z)
        let dist = simd_length(d)
        if dist < near { return (-1, nil) }
        let want = atan2(d.x, d.z)
        let off = abs(wrapAngle(want - yaw))
        // as good as there, but past it: it does not turn round to walk the last step (it would circle the spot)
        if dist < max(near * 2.5, 0.08) && off > 0.6 { return (-1, nil) }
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
        // the one up at night works on under the floodlights, and stays on its own side
        if place.owl === self, let desk = place.litDesk {
            if rng.uni() < 0.75 && (desk.user == nil || desk.user === self) { desk.user = self; return .goType(desk) }
            if rng.uni() < 0.5 { return .look(rng.range(2, 4)) }
            let a = rng.range(0, TAU)
            var p = desk.spot + V3(cos(a), 0, 0.6 * sin(a)) * rng.range(0.15, 0.35)
            p.y = place.seabed.height(p.x, p.z)
            return .wander(p)
        }
        // on battery one of them sees to the garden
        if place.gardener === self && place.battery && load == nil && rng.uni() < 0.6 { return .goGarden(place.gardenSpot(&rng)) }
        // in the afternoon they are busiest: more typing, no naps
        let busy = place.dayPart == .afternoon
        let r = rng.uni() * (busy ? 0.62 : 1)
        if load == nil && !busy && rng.uni() < 0.05 { return .sleep(rng.range(8, 14)) }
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
        let a = yaw + twist
        let r = V3(cos(a), 0, -sin(a)), f0 = V3(sin(a), 0, cos(a))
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
            // in a jump the feet come up off the sand with the body: legs keep their length
            beam(buf, cam, hip, foot.at + V3(0, 0.004 + hop, 0), 0.034 * s, side: f, mat: Mat.bot, oid: oid + 2 + UInt16(i))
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
        case .pearl:
            disc(buf, cam, held + up * (0.01 * s), radius: 0.02 * s, mat: Mat.pearl, oid: oid + 11)
        default: break
        }

        // arms: an upper arm from the shoulder to the elbow, and a thinner forearm from there to the hand.
        // Both joints turn freely: each pose says where the upper arm points and where the forearm points.
        let stride = min(simd_length(vel) / (0.11 * s), 1)
        var hands: [V3] = []
        for side in [Float(1), -1] {
            let rs = r * side
            let shoulder = c + rs * (w + 0.008 * s) + up * (0.028 * s) + f * (0.01 * s)
            // hanging at its sides, elbows bent, swinging as it walks; the forearm swings a beat behind the upper arm,
            // and standing still the elbows drift on their own, so the joint is always seen to work
            let swing = stride * sin(clock * 7.5 + (side > 0 ? 0 : .pi))
            let lag = stride * sin(clock * 7.5 + (side > 0 ? 0 : .pi) - 0.6)
            var ua = norm(rs * 0.12 + up * -1 + f * (0.2 * swing))
            var fa = norm(rs * 0.08 + up * -1 + f * (0.06 + 0.4 * max(lag, 0) + 0.15 * stride))
            func pose(_ k: Float, _ a: V3, _ b: V3) {
                guard k > 0.002 else { return }
                ua = norm(lerp(ua, norm(a), k))
                fa = norm(lerp(fa, norm(b), k))
            }
            // typing: elbows in, forearms out over the keys, tapping
            let tap = sin(time * 17 + (side > 0 ? 0 : .pi) + ph)
            pose(typing, rs * 0.12 + up * -1 + f * 0.22, rs * -0.22 + up * (-0.02 + 0.08 * tap) + f * 1)
            // carrying: both hands under what it holds
            pose(carrying, rs * 0.2 + up * -0.7 + f * 0.5, rs * -0.45 + up * 0.05 + f * 1)
            // talking with its hands
            let gest = sin(time * 4.3 + (side > 0 ? 0 : 2.1) + ph)
            pose(talking, rs * 0.45 + up * -0.6 + f * 0.35, rs * (0.2 * gest) + up * (0.15 + 0.5 * gest) + f * 0.9)
            // hands in the air
            let shake = sin(time * 9 + (side > 0 ? 0 : 1.3))
            pose(cheering, rs * 0.35 + up * 1 + f * 0.05, rs * (0.2 + 0.15 * shake) + up * 1)
            // a high five: the near arm up and out to the other
            if side == fiveSide { pose(fiving, rs * 0.8 + up * 0.5 + f * 0.35, rs * 0.25 + up * 1 + f * 0.25) }
            // holding the note up over its head
            pose(reading, rs * 0.6 + up * 0.7 + f * 0.35, rs * -0.25 + up * 1 + f * 0.1)
            // both arms out in front, pulling
            pose(pulling, rs * -0.1 + up * 0.05 + f * 1, rs * -0.15 + up * 0.12 + f * 1)
            // flailing in the kelp
            let fl = sin(time * 10 + side * 1.7), fl2 = sin(time * 13 + side)
            pose(flailing, rs * 1 + up * (0.2 + 0.8 * fl) + f * 0.2, rs * (0.3 + 0.5 * fl2) + up * (0.6 + 0.6 * fl) + f * 0.3)
            // reaching up for the bubble
            pose(reaching, rs * 0.35 + up * 1 + f * 0.35, rs * 0.1 + up * 1 + f * 0.45)
            // patting a sprout into the sand
            let pat = sin(time * 8 + (side > 0 ? 0 : .pi))
            pose(planting, rs * 0.15 + up * -0.4 + f * 0.9, rs * -0.1 + up * (-1 + 0.25 * pat) + f * 0.3)
            if side > 0 {
                // banging on the side of the monitor
                let bang = max(0, sin(time * 11))
                pose(banging, r * 0.3 + up * -0.1 + f * 1, r * 0.15 + up * (-0.5 + 1.3 * bang) + f * 0.7)
                // the wave: elbow out at its shoulder, the forearm up and swinging from side to side
                let sway = sin(time * 8 + ph)
                pose(waving, r * 1 + up * 0.25 + f * 0.15, r * (0.5 * sway) + up * 1 + f * 0.2)
                // the metal detector held out low in front
                pose(detecting, r * 0.35 + up * -0.6 + f * 0.6, r * 0.1 + up * -0.4 + f * 1)
                // snipping
                let snip = sin(time * 14)
                pose(snipping, r * 0.2 + up * -0.55 + f * 0.75, r * (-0.3 + 0.25 * snip) + up * -0.8 + f * 0.6)
            } else {
                // the other hand holds the blade being cut
                pose(snipping, rs * 0.2 + up * -0.6 + f * 0.7, rs * -0.25 + up * -0.9 + f * 0.5)
            }
            // long enough, and the forearm thin enough, that the bend at the elbow shows in characters
            let upper: Float = 0.074 * s, fore: Float = 0.07 * s
            let elbow = shoulder + ua * upper
            let hand = elbow + fa * fore
            let k: UInt16 = side > 0 ? 0 : 1
            beam(buf, cam, shoulder, elbow, 0.046 * s, side: f, mat: Mat.bot, oid: oid + 6 + k)
            // the elbow: a round knuckle where the two meet
            box(buf, cam, elbow, r * (0.025 * s), up * (0.025 * s), f * (0.025 * s), mat: Mat.bot, oid: oid + 6 + k)
            beam(buf, cam, elbow, hand, 0.026 * s, side: f, mat: Mat.bot, oid: oid + 12 + k)
            // a slim hand: a little wider than the wrist, no bigger than the forearm is thick
            beam(buf, cam, hand, hand + fa * (0.03 * s), 0.03 * s, side: f, mat: Mat.bot, oid: oid + 8 + k)
            hands.append(hand + fa * (0.015 * s))
        }

        // the metal detector: a stick from its hand to a flat disc swept over the sand
        if detecting > 0.3 {
            let ground = V3(pos.x, pos.y, pos.z)
            let sweep = sin(clock * 2.4)
            let plate = ground + fwd * (0.21 * s) + right * (0.09 * s * sweep) + V3(0, 0.012 * s, 0)
            beam(buf, cam, hands[0], plate + V3(0, 0.006 * s, 0), 0.012 * s, side: f, mat: Mat.desk, oid: oid + 14)
            box(buf, cam, plate, right * (0.032 * s), V3(0, 0.004 * s, 0), fwd * (0.026 * s), mat: Mat.desk, oid: oid + 15)
        }
        // the note, held up between both hands
        if reading > 0.35 {
            let mid = (hands[0] + hands[1]) * 0.5 + up * (0.03 * s)
            box(buf, cam, mid, r * (0.07 * s), up * (0.045 * s), f * (0.004 * s), mat: Mat.bottle, oid: oid + 11)
        }
    }

    /// the valve on top of its tank, where the big bubble comes out
    var tankTop: V3 { V3(pos.x, bodyY + Bot.halfH * s + 0.07 * s, pos.z) - fwd * (Bot.halfD * s + 0.04 * s) }
    /// the front of its mask
    var nose: V3 { V3(pos.x, bodyY + 0.03 * s, pos.z) + fwd * (Bot.halfD * s + 0.012 * s) }

    /// The big bubble popped on its nose: a start, a blink, and a burst of little bubbles.
    func popped(rng: inout RNG) {
        hopV = 0.14 * s
        blink = 0.4
        for _ in 0..<10 {
            bubbles.append(Bubble(p: nose + V3(rng.range(-0.03, 0.03), rng.range(-0.01, 0.03), rng.range(-0.02, 0.02)),
                                  v: rng.range(0.15, 0.4), ph: rng.range(0, TAU), size: rng.range(0.1, 0.6), delay: rng.range(0, 0.1)))
        }
        task = .cheer(rng.range(1.2, 1.8))
    }

    /// Where the note it holds up is now, for the words over it.
    var noteAt: V3? {
        guard reading > 0.6 else { return nil }
        return V3(pos.x, bodyY + 0.22 * s, pos.z)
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

    /// the spark: a bot of its own now, half again as tall as the others, rolling about the sand like a wheel
    private let sparkR: Float
    /// where it stands on the sand, and how it is going
    private var spk = V3.zero, spkVel = V3.zero
    private var spkJob: SparkJob = .rest(4)
    private var spkGoing: Float = 0
    private var spkSide: Float = 0  // which way round a desk on this trip: picked at the first one in the way and kept, so it does not dither
    private var rollDir: Float = 1
    private var nextIdea: Float = 45
    /// where its face is turned: 0 is towards us
    private var spkFace: Float = 0, spkFaceTo: Float = 0
    /// a quick bob up and down: leaning in to look
    private var spkNod: Float = 0
    private var lastPeek: Terminal?
    enum SparkJob {
        case rest(Float)
        case roam(V3)
        /// rolling up to a computer, then peering at its screen
        case goPeek(Terminal)
        case peek(Terminal, Float)
        /// rolling up to one that is typing, then giving it an idea
        case goIdea(Bot)
        case idea(Bot, Float)
        /// after the fish
        case chase
        /// rolling over under the clock, then looking up at the time
        case goClock
        case clock(Float)
        /// at night, by the heap of sleepers, glowing softly
        case goSleep(V3)
        case sleep
    }
    var sparkAt: V3 {
        V3(spk.x, seabed.height(spk.x, spk.z) + sparkR * 0.97 + bobY, spk.z)
    }
    /// The outline of the Claude mark, traced from the logo itself: twelve uneven rays with blunt ends.
    /// Round its middle, x right and y up, the longest ray reaching 1.
    static let outline: [(Float, Float)] = [
        (-0.0448, 0.2203), (-0.0552, 0.2300), (-0.0778, 0.3064), (-0.2273, 0.6001), (-0.3402, 0.8527),
        (-0.3743, 0.8817), (-0.4255, 0.8920), (-0.4540, 0.8910), (-0.4837, 0.8726), (-0.5290, 0.8069),
        (-0.5266, 0.7662), (-0.5127, 0.7188), (-0.2451, 0.2516), (-0.2548, 0.2418), (-0.2621, 0.2444),
        (-0.6500, 0.5406), (-0.6837, 0.5586), (-0.7419, 0.5642), (-0.7611, 0.5581), (-0.7645, 0.5453),
        (-0.7977, 0.5131), (-0.7930, 0.4578), (-0.7843, 0.4303), (-0.7651, 0.4068), (-0.5582, 0.2603),
        (-0.2487, 0.0574), (-0.2349, 0.0435), (-0.2363, 0.0353), (-0.2393, 0.0304), (-0.8909, 0.0819),
        (-0.9280, 0.0568), (-0.9339, 0.0326), (-0.8967, -0.0196), (-0.8449, -0.0295), (-0.5345, -0.0444),
        (-0.2768, -0.0488), (-0.2759, -0.0536), (-0.2472, -0.0537), (-0.2411, -0.0590), (-0.2403, -0.0712),
        (-0.2595, -0.0881), (-0.5955, -0.2745), (-0.7319, -0.3689), (-0.7458, -0.3882), (-0.7506, -0.4422),
        (-0.7168, -0.4700), (-0.6462, -0.4652), (-0.6214, -0.4556), (-0.1840, -0.1701), (-0.1647, -0.1632),
        (-0.1652, -0.1726), (-0.2598, -0.2860), (-0.5361, -0.6446), (-0.5453, -0.6734), (-0.5448, -0.7037),
        (-0.5001, -0.7276), (-0.4624, -0.7189), (-0.3361, -0.5821), (-0.0803, -0.2299), (-0.0642, -0.2203),
        (-0.1708, -0.7705), (-0.1519, -0.8198), (-0.1125, -0.8545), (-0.0978, -0.8586), (-0.0513, -0.8392),
        (-0.0284, -0.8122), (0.0210, -0.2826), (0.0340, -0.2766), (0.0686, -0.3374), (0.1109, -0.4140),
        (0.2002, -0.5502), (0.3232, -0.7175), (0.3806, -0.7233), (0.3815, -0.7175), (0.4079, -0.7137),
        (0.4222, -0.6889), (0.4191, -0.6213), (0.4139, -0.6022), (0.2122, -0.2974), (0.2144, -0.2871),
        (0.4388, -0.4746), (0.5779, -0.5779), (0.6082, -0.5873), (0.6345, -0.5516), (0.6253, -0.5154),
        (0.2675, -0.1855), (0.2113, -0.1257), (0.2342, -0.1232), (0.7196, -0.2408), (0.8121, -0.1987),
        (0.8161, -0.1586), (0.7787, -0.1129), (0.7263, -0.0795), (0.2725, -0.0286), (0.3911, 0.0017),
        (0.6719, 0.0588), (0.7842, 0.0893), (0.8118, 0.1431), (0.8078, 0.1644), (0.7949, 0.1799),
        (0.7510, 0.2012), (0.7334, 0.2034), (0.4480, 0.1521), (0.2796, 0.1144), (0.2674, 0.1191),
        (0.3193, 0.2134), (0.5640, 0.5352), (0.5862, 0.6124), (0.5408, 0.6860), (0.5349, 0.6847),
        (0.5287, 0.6953), (0.4558, 0.6953), (0.4170, 0.6673), (0.3078, 0.5497), (0.1758, 0.3857),
        (0.1120, 0.2957), (0.0871, 0.2721), (0.0745, 0.2734), (0.1660, 0.7811), (0.1634, 0.8032),
        (0.1270, 0.8500), (0.0908, 0.8641), (0.0363, 0.8306), (0.0100, 0.7657), (-0.0163, 0.4681),
        (-0.0257, 0.4208), (-0.0306, 0.3335), (-0.0350, 0.3331), (-0.0394, 0.2237)
    ]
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
    private var fishSeen = false
    /// the fish is inside the picture, not still out at the side
    var fishInView: Bool {
        guard let f = visitor else { return false }
        return abs(f.pos.x) < visW * 0.5 * (cam.pos.z - f.pos.z) / cam.pos.z - 0.1
    }
    private var crates: [Crate] = []
    /// the middle of the spark, where they look when it glows
    var sparkMiddle: V3 { sparkAt }

    // the time of day: they keep the hours of whoever's Mac this is
    enum DayPart { case morning, day, afternoon, evening, night }
    private(set) var dayPart: DayPart = .day
    /// for trying it out: the hour it is when the scene starts, instead of the clock's
    var hourOverride: Float?
    private var started = false
    private var nextClock: Float = 0
    /// 0 by day, 1 at night: how far the lights are down
    private var dark: Float = 0
    /// the one that stays up at night
    private(set) var owl: Bot?
    /// the computer it works at, with the floodlights on it
    private(set) var litDesk: Terminal?
    private var lightsOn = false
    private var pileAt = V3.zero

    /// What can be switched on and off in the options. The saver and the options window set it before a scene is made.
    /// shortcut: one for the whole process, written on the main thread and read on the drawing one; fine for a few flags.
    struct Config: Equatable {
        /// 0: anywhere from one to four, different each time
        var count = 0
        /// the clock screen hanging at the top, and what is on it besides the time
        var screen = true, graph = true, readouts = true, sway = true
        /// the spark rolls over now and then to look up at the time
        var sparkClock = true
    }
    static var config = Config()

    // the clock: an old curved monitor hanging on an arm at the top, the time on it in orange
    private var clockText = ""
    private var nextTick: Float = 0
    private let clockZ: Float = -1.7
    /// the timeline under the time: one bright line for the workshop, and a strand off it for each job a bot takes on,
    /// out while the job lasts and back in when it is done. A second is one cell across.
    private struct Strand { let bot: Int; let from: Float; var to: Float? }
    private var strands: [Strand] = []
    private var busyFor: [Float] = [], idleFor: [Float] = []
    private var nextCheck: Float = 50
    /// where the screen is in cells this frame: its glass, from the top left
    private var glass = (x: 0, y: 0, w: 0, h: 0)
    static let clockOid: UInt16 = 1880
    static let floodOid: UInt16 = 1890

    // the sea grass, and the bot that sees to it while the Mac runs on its battery
    /// for trying it out: on battery or not, instead of asking the Mac
    var batteryOverride: Bool?
    private(set) var battery = false
    private var nextPower: Float = 0
    private(set) var gardener: Bot?
    let gardenAt: V3
    private struct Blade { var root: V3; var h: Float; var full: Float; var ph: Float; var lean: Float; var grow: Float }
    private var blades: [Blade] = []
    private struct Clip { var p: V3; var v: V3; var age: Float }
    private var clips: [Clip] = []

    // the big bubble one of them chases
    final class BigBubble {
        var p: V3
        var age: Float = 0
        let chaser: Bot
        var heading: Float
        var falling = false
        let fallAt: Float
        init(p: V3, chaser: Bot, heading: Float, fallAt: Float) { self.p = p; self.chaser = chaser; self.heading = heading; self.fallAt = fallAt }
    }
    private(set) var big: BigBubble?
    var nextChase: Float = 40
    /// a word that shows for a moment where something happened: beep, pop
    private var words: [(p: V3, age: Float, text: String)] = []

    // the clam with the pearl
    final class Hunt {
        let finder: Bot
        var at = V3.zero
        /// 0 searching, 1 coming up out of the sand, 2 open, 3 closing and going down again
        var stage = 0
        var t: Float = 0
        var rise: Float = 0
        var open: Float = 0
        var pearl = true
        init(finder: Bot) { self.finder = finder }
    }
    private(set) var hunt: Hunt?
    /// where the clam is in the picture, for the ribs of its shell
    private var clamMid = V3.zero
    var nextClam: Float = 150

    // the bottle with a message in it
    final class Bottle {
        var p: V3
        var tilt: Float = 0
        var landed = false
        var open = false
        var rising = false
        let words: String
        var wait: Float = 0
        init(p: V3, words: String) { self.p = p; self.words = words }
    }
    private(set) var bottle: Bottle?
    var nextBottle: Float = 240
    static let notes = ["ship it", "drink water", "take a break", "you got this", "stretch!", "hi Dhruv :)", "go outside", "nice work", "sleep early"]

    // kelp near one side, that a bot can get caught in
    private let kelp: Kelp
    let kelpAt: V3
    private var kelpSpot: V3
    var nextKelp: Float = 100

    /// how big the bots and their computers are next to the reef's crab
    static let unit: Float = 1.15
    static let botOid: UInt16 = 2000
    static let botOids: UInt16 = 16
    static let termOid: UInt16 = 1900
    static let sparkOid: UInt16 = 1800
    static let crateOid: UInt16 = 1850
    static let clamOid: UInt16 = 1860
    static let bubbleOid: UInt16 = 1865
    static let bottleOid: UInt16 = 1870
    static let pearlOid: UInt16 = 1875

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

        // the spark: half again as tall as a bot, starting out in the middle of the sand
        sparkR = 0.75 * (Bot.leg + 2 * Bot.halfH) * Workshop.unit
        spk = V3(0, 0, 0.4)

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

        // where they sleep at night, where the sea grass grows, and the kelp at one side
        let vw = visW, cz = cam.pos.z, sb = seabed
        func spot(_ xf: Float, _ z: Float) -> V3 {
            let x = xf * vw * (cz - z) / cz
            return V3(x, sb.height(x, z), z)
        }
        gardenAt = landscape ? spot(0.3, 1.25) : spot(0.22, 1.2)
        kelp = Kelp(on: seabed)
        // the kelp goes on the side where no desk stands in the way of the spot a bot walks into it from
        let desks = terminals.map(\.pos), wide = landscape
        func kelpOn(_ side: Float) -> (at: V3, spot: V3, room: Float) {
            let at = wide ? spot(0.41 * side, 0.1) : spot(0.36 * side, 0.2)
            let sp = at + V3(-side * 0.24, 0, 0.12)
            return (at, sp, desks.map { simd_length(V3($0.x - sp.x, 0, $0.z - sp.z)) }.min() ?? 9)
        }
        let first: Float = rng.uni() < 0.5 ? -1 : 1
        var kl = kelpOn(first)
        if kl.room < 0.5 { let o = kelpOn(-first); if o.room > kl.room { kl = o } }
        kelpAt = kl.at
        kelpSpot = kl.spot
        kelpSpot.y = sb.height(kelpSpot.x, kelpSpot.z)
        for k in 0..<3 {
            let a = Float(k) * 2.1 + rng.range(0, 0.5), r = rng.range(0.03, 0.09)
            let x = kelpAt.x + r * cos(a), z = kelpAt.z + r * sin(a)
            kelp.plant(at: x, z, top: topY + rng.range(0.3, 0.7), kind: [0, 2, 3][rng.int(3)], from: sb.height(x, z) + rng.range(0.12, 0.25), rng: &rng)
        }
        for _ in 0..<16 {
            let a = rng.range(0, TAU), r = 0.2 * Workshop.unit * rng.uni().squareRoot()
            let root = V3(gardenAt.x + r * cos(a), 0, gardenAt.z + 0.6 * r * sin(a))
            let full = rng.range(0.1, 0.2) * Workshop.unit
            blades.append(Blade(root: V3(root.x, sb.height(root.x, root.z), root.z), h: full * rng.range(0.6, 1), full: full,
                                ph: rng.range(0, TAU), lean: rng.range(-0.25, 0.25), grow: 0.003))
        }

        // the bots, scattered over the sand clear of each other
        // anywhere from one to four of them, different each time
        let n = Workshop.config.count > 0 ? min(Workshop.config.count, 4) : 1 + rng.int(4)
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

    // MARK: the time of day

    /// The hour now, 0...24.
    private func hourNow(_ t: Float) -> Float {
        if let h = hourOverride { return (h + t / 3600).truncatingRemainder(dividingBy: 24) }
        let d = Calendar.current.dateComponents([.hour, .minute], from: Date())
        return Float(d.hour ?? 12) + Float(d.minute ?? 0) / 60
    }

    /// Bedtime is midnight; they are up again at dawn (the sun 6° below the horizon), worked out for today.
    private func part(_ h: Float) -> DayPart {
        if h < Workshop.darkHours(Date()).dawn { return .night }
        if h < 10 { return .morning }
        if h >= 12 && h < 18 { return .afternoon }
        if h >= 18 { return .evening }
        return .day
    }

    /// Dawn and dusk today, in local hours.
    // shortcut: assumes the Mac sits on its time zone's middle meridian at 23°N (right for India, off by up to an hour elsewhere); read the Mac's location if others use this.
    static func darkHours(_ date: Date) -> (dawn: Float, dusk: Float) {
        let day = Float(Calendar.current.ordinality(of: .day, in: .year, for: date) ?? 1)
        let rad = Float.pi / 180
        let decl = -23.44 * rad * cos(2 * Float.pi / 365 * (day + 10))
        let b = 2 * Float.pi * (day - 81) / 364
        let eot = 9.87 * sin(2 * b) - 7.53 * cos(b) - 1.5 * sin(b)  // minutes the sun runs ahead of the clock
        let dst = Float(TimeZone.current.daylightSavingTimeOffset(for: date)) / 3600
        let noon = 12 + dst - eot / 60
        let lat = 23 * rad
        let cosH = (sin(-6 * rad) - sin(lat) * sin(decl)) / (cos(lat) * cos(decl))
        let half = acos(clampf(cosH, -1, 1)) / rad / 15
        return (noon - half, noon + half)
    }

    /// A place on the sand, `xf` of the way across the picture from the middle at depth `z`.
    private func ground(_ xf: Float, _ z: Float) -> V3 {
        let x = xf * visW * (cam.pos.z - z) / cam.pos.z
        return V3(x, seabed.height(x, z), z)
    }

    /// Night falls: one stays up working under floodlights on one side; the rest sleep in a heap on the other.
    private func nightFalls(_ rng: inout RNG, atOnce: Bool) {
        let desk = litDesk ?? floodDesk()
        litDesk = desk
        let up = desk.user ?? bots.min { simd_length($0.pos - desk.spot) < simd_length($1.pos - desk.spot) }!
        owl = up
        for b in bots { b.dropAll(place: self) }
        desk.user = up
        if atOnce {
            up.move(to: desk.spot, yaw: desk.face, ground: seabed)
            up.task = .type(desk, rng.range(10, 20))
        } else {
            up.task = .goType(desk)
        }
        // the heap: on the other side of the picture
        let side: Float = desk.pos.x > 0 ? -1 : 1
        pileAt = ground(side * 0.3, 0.75)
        var k = 0
        for b in bots where b !== up {
            let ring = max(bots.count - 2, 1)
            let a = Float(k - 1) / Float(ring) * TAU + 0.4, r: Float = k == 0 ? 0 : 0.25 * Workshop.unit
            let p = pileAt + V3(r * cos(a), 0, 0.7 * r * sin(a))
            let at = V3(p.x, seabed.height(p.x, p.z), p.z)
            if atOnce {
                b.move(to: at, yaw: rng.range(-1.4, 1.4), ground: seabed)
                b.task = .sleep(1e9)
            } else {
                b.task = .goSleep(at)
            }
            k += 1
        }
        gardener = nil
    }

    /// Morning: the one that was up is free again; the others wake, one by one. The floodlights fade with the dark.
    private func dayBreaks(_ rng: inout RNG) {
        owl = nil
        for b in bots {
            switch b.task {
            case .sleep, .goSleep: b.task = .sleep(rng.range(1, 25))
            default: break
            }
        }
    }

    /// The computer furthest from the kelp: the floodlights go there, and the night owl works at it.
    private func floodDesk() -> Terminal {
        let away: Float = kelpAt.x > 0 ? -1 : 1
        return terminals.max { $0.pos.x * away < $1.pos.x * away }!
    }

    /// The two floodlights: where each pole stands, where its lamp is, and what it shines on.
    func floods(_ desk: Terminal) -> [(foot: V3, head: V3, at: V3)] {
        let u = Workshop.unit
        let target = (desk.pos + desk.spot) * 0.5 + V3(0, 0.1 * u, 0)
        var out: [(V3, V3, V3)] = []
        // one out to the side in front, one just behind the desk: apart on screen, both clear of the spark and in view
        let outer: Float = desk.pos.x >= 0 ? 1 : -1
        for (base, dx, dz) in [(desk.spot, Float(0.4), Float(0.3)), (desk.pos, -0.15, -0.5)] {
            var foot = base + V3(outer * dx * u, 0, dz * u)
            let half = visW * 0.5 * (cam.pos.z - foot.z) / cam.pos.z - 0.3
            foot.x = clampf(foot.x, -half, half)
            foot.y = seabed.height(foot.x, foot.z)
            out.append((foot, foot + V3(0, 0.78 * u, 0), target))
        }
        return out
    }

    /// The first morning: nobody here yet, and they come in from the sides one after another.
    private func arrive(_ rng: inout RNG) {
        var wait: Float = rng.range(1, 3)
        for b in bots {
            let to = b.pos
            let side: Float = to.x > 0 ? 1 : -1
            let half = visW * 0.5 * (cam.pos.z - to.z) / cam.pos.z
            let from = V3(side * (half + 0.45), 0, to.z)
            b.move(to: V3(from.x, seabed.height(from.x, from.z), from.z), yaw: side > 0 ? -.pi / 2 : .pi / 2, ground: seabed)
            b.task = .offstage(wait, to)
            wait += rng.range(3, 8)
        }
    }

    // MARK: the sea grass

    /// A place at the edge of the patch, for the gardener to stand.
    func gardenSpot(_ rng: inout RNG) -> V3 {
        // round the side of the patch away from the eye, so it is seen working
        let a = rng.range(-2.4, -0.7)
        let r = 0.33 * Workshop.unit
        let p = gardenAt + V3(r * cos(a), 0, 0.8 * r * sin(a))
        return V3(p.x, seabed.height(p.x, p.z), p.z)
    }

    /// The gardener cuts the tallest blade in reach. False if none is worth cutting.
    func snip(by b: Bot, rng: inout RNG) -> Bool {
        var best = -1, tallest: Float = 0.07 * Workshop.unit
        for (k, bl) in blades.enumerated() where simd_length(V3(bl.root.x - b.pos.x, 0, bl.root.z - b.pos.z)) < 0.42 * Workshop.unit && bl.h > tallest {
            best = k
            tallest = bl.h
        }
        guard best >= 0 else { return false }
        let cut = blades[best].h * rng.range(0.45, 0.6)
        // the clippings float away
        for _ in 0..<3 {
            let at = blades[best].root + V3(0, cut + rng.range(0, blades[best].h - cut), 0)
            clips.append(Clip(p: at, v: V3(rng.range(-0.03, 0.03), rng.range(0.02, 0.05), rng.range(-0.02, 0.02)), age: 0))
        }
        blades[best].h = cut
        return true
    }

    /// The gardener plants a sprout just in front of it.
    func sow(by b: Bot, rng: inout RNG) -> Bool {
        guard blades.count < 26 else { return false }
        var at = b.pos + b.fwd * (0.16 * b.s) + b.right * rng.range(-0.06, 0.06)
        // only in the patch
        let d = V3(at.x - gardenAt.x, 0, at.z - gardenAt.z)
        if simd_length(d) > 0.3 * Workshop.unit { at = gardenAt + d * (0.3 * Workshop.unit / simd_length(d)) }
        at.y = seabed.height(at.x, at.z)
        blades.append(Blade(root: at, h: 0.004, full: rng.range(0.08, 0.14) * Workshop.unit, ph: rng.range(0, TAU), lean: rng.range(-0.2, 0.2), grow: 0.02))
        return true
    }

    // MARK: the clam, the bottle and the kelp

    /// The detector beeps: there is a clam under the sand just in front of it.
    func clamFound(by b: Bot, rng: inout RNG) {
        guard let h = hunt, h.finder === b else { return }
        var at = b.pos + b.fwd * (0.24 * b.s)
        at.y = seabed.height(at.x, at.z)
        h.at = at
        h.stage = 1
        h.t = 0
        words.append((at + V3(0, 0.1 * Workshop.unit, 0), 0, "beep!"))
    }

    /// One is caught in the kelp: the nearest one or two with nothing to do come to pull it out.
    func callRescue(_ b: Bot, rng: inout RNG) {
        let free = bots.filter { $0 !== b && $0.idle && $0.load == nil && $0 !== owl }
            .sorted { simd_length($0.pos - b.pos) < simd_length($1.pos - b.pos) }
        for (k, o) in free.prefix(2).enumerated() { o.task = .rescue(b, k == 0 ? 1 : -1) }
    }

    /// For trying it out: look at the clock again, as when the scene starts.
    func rethinkDay() { started = false; nextClock = 0 }

    /// Bots do not walk through each other or through the desks.
    func keepClear(_ b: Bot) {
        if b.arriving { return }
        // the one heading into the kelp is not pushed back by whoever stands there: they make way for it instead
        switch b.task { case .toKelp, .tangled: return; default: break }
        // and for the spark, rolling about
        var ds = V3(b.pos.x - spk.x, 0, (b.pos.z - spk.z) * 0.6)
        let dsl = simd_length(ds), roomS = sparkR * 0.9 + 0.1 * b.s
        if dsl < roomS && dsl > 1e-4 { ds.z /= 0.6; b.pos += ds / dsl * (roomS - dsl) * 0.12 }
        for o in bots where o !== b && !b.talks(to: o) && !o.arriving && !(owl != nil && (b === owl || o === owl)) {
            // one in front of another hides it, so depth counts for less than side to side
            let d = V3(b.pos.x - o.pos.x, 0, (b.pos.z - o.pos.z) * 0.45)
            let dist = simd_length(d), room = 0.44 * (b.s + o.s) / 2
            if dist < room && dist > 1e-4 {
                let push = d / dist * (room - dist) * 0.08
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

    /// Dark outside: from dusk to dawn. The floodlights are on and the water dims, whether or not they are in bed.
    private func isDark(_ h: Float) -> Bool {
        let (dawn, dusk) = Workshop.darkHours(Date())
        return h >= dusk || h < dawn
    }

    func step(dt: Float, t: Float, rng: inout RNG) {
        // what time it is: after midnight one stays up and the rest sleep; in the morning they come in
        if !started {
            started = true
            dayPart = part(hourNow(t))
            lightsOn = isDark(hourNow(t))
            if dayPart == .night {
                nightFalls(&rng, atOnce: true)
            } else {
                dayBreaks(&rng)  // a new time picked in Options may follow a night: wake whoever was in bed
                if dayPart == .morning { arrive(&rng) }
            }
            if lightsOn { dark = 1 }
        }
        nextClock -= dt
        if nextClock <= 0 {
            nextClock = 10
            let now = part(hourNow(t))
            lightsOn = isDark(hourNow(t))
            if now != dayPart {
                if now == .night { nightFalls(&rng, atOnce: false) } else if dayPart == .night { dayBreaks(&rng) }
                dayPart = now
            }
        }
        let night = dayPart == .night
        // the floodlights go up at dusk, at the desk where the night owl will work after midnight
        if lightsOn && litDesk == nil { litDesk = floodDesk() }
        dark += ((lightsOn ? 1 : 0) - dark) * min(1, dt * 0.2)
        if !lightsOn && dark < 0.02 { litDesk = nil }
        // the time on the clock, as the Mac shows it: 12 or 24 hours
        nextTick -= dt
        if busyFor.count != bots.count { busyFor = Array(repeating: 0, count: bots.count); idleFor = busyFor; strands = [] }
        for (k, b) in bots.enumerated() {
            var busy = !b.idle
            switch b.task { case .sleep, .goSleep, .offstage, .enter: busy = false; default: break }
            if busy { busyFor[k] += dt; idleFor[k] = 0 } else { idleFor[k] += dt; busyFor[k] = 0 }
            // a pause between two jobs keeps the strand out, so it runs long and smooth; a glance away does not start one
            let open = strands.lastIndex { $0.bot == k && $0.to == nil }
            if open == nil && busyFor[k] > 1 { strands.append(Strand(bot: k, from: t - 1)) }
            if let i = open, idleFor[k] > 5 { strands[i].to = t - 5 }
        }
        strands.removeAll { ($0.to ?? t) < t - 300 }
        if nextTick <= 0 {
            nextTick = 1
            let f = DateFormatter()
            let twelve = DateFormatter.dateFormat(fromTemplate: "j", options: 0, locale: Locale.current)?.contains("a") ?? true
            f.dateFormat = twelve ? "h:mm" : "HH:mm"
            clockText = f.string(from: Date())
        }
        // on battery, one of them goes off to see to the sea grass
        nextPower -= dt
        if nextPower <= 0 {
            nextPower = 30
            battery = batteryOverride ?? PowerCheck.onBattery()
            if !battery {
                gardener = nil
            } else if gardener == nil && !night {
                let free = bots.filter { $0.idle && $0.load == nil }
                if free.isEmpty {
                    // all busy: ask again soon
                    nextPower = 6
                } else {
                    let g = free.min { simd_length($0.pos - gardenAt) < simd_length($1.pos - gardenAt) }!
                    gardener = g
                    g.task = .goGarden(gardenSpot(&rng))
                }
            }
        }
        stepGarden(dt)
        stepEvents(dt, night, &rng)
        kelp.step(dt: dt, t: t, movers: bots.map { $0 as Mover })
        for k in words.indices { words[k].age += dt }
        words.removeAll { $0.age > 1.6 }

        stepSpark(dt, t, night, &rng)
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
            // once it is in sight, the ones with nothing in hand turn round to watch it go by
            if fishInView && !fishSeen {
                fishSeen = true
                for b in bots {
                    b.watchesFish = rng.uni() < 0.5
                    if b.watchesFish && b.idle && b.load == nil && b.awe <= 0 { b.task = .follow(60) }
                }
            }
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
                fishSeen = false
            }
        }
        for b in bots { b.update(dt: dt, t: t, rng: &rng, place: self) }
        for term in terminals { term.step(dt) }
        // a helper that never came (it gave up on the way, or was called off): banging on it works in the end
        for term in terminals where term.broken && !fixAlone.contains(where: { $0.0 === term }) {
            var helping = false
            if let h = term.helper {
                switch h.task {
                case .goHelp(let x), .help(let x): helping = x === term
                default: break
                }
            }
            if !helping { term.helper = nil; fixAlone.append((term, 6)) }
        }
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

    // MARK: what happens now and then

    // MARK: the spark, rolling about

    /// Rolls towards a place on the sand; true once it is there.
    private func sparkGo(_ goal: V3, _ dt: Float, near: Float = 0.06) -> Bool {
        let to = inSparkRoom(goal)
        let d = V3(to.x - spk.x, 0, to.z - spk.z)
        let dist = simd_length(d)
        spkGoing += dt
        // there, or stuck behind a desk long enough: call it there
        if dist < near || spkGoing > 20 { spkVel *= max(0, 1 - dt * 3); spkGoing = 0; spkSide = 0; return true }
        var want = d / dist * min(0.17 * Workshop.unit, dist * 0.7 + 0.03)
        // a desk in the way: the part that would roll into it turns sideways, so it goes round instead of stopping
        for term in terminals {
            var n = spk - term.pos; n.y = 0
            let nl = simd_length(n)
            if nl > sparkR + 0.3 * Workshop.unit || nl < 1e-4 { continue }
            n /= nl
            let into = simd_dot(want, n)
            if into >= 0 { continue }
            let side = V3(-n.z, 0, n.x)
            if spkSide == 0 {
                spkSide = simd_dot(side, d) < 0 ? -1 : 1
                // not round the back of a desk that stands against the back wall, or round the front at the glass
                let z = spk.z + spkSide * side.z * 0.5
                if z < -0.6 || z > zFront - 0.55 { spkSide = -spkSide }
            }
            want += (side * spkSide + n) * -into
        }
        spkVel += (want - spkVel) * min(1, dt * 1.4)
        return false
    }

    /// Where the spark may be: not in a desk, fully on screen, and not up against the glass.
    private func inSparkRoom(_ p: V3) -> V3 {
        var p = p
        for term in terminals {
            var d = p - term.pos; d.y = 0
            let dist = simd_length(d), room = sparkR + 0.16 * Workshop.unit
            if dist < room && dist > 1e-4 { p += d / dist * (room - dist) }
        }
        let z = clampf(p.z, -0.6, zFront - 0.55)
        let half = max(visW * 0.5 * (cam.pos.z - z) / cam.pos.z - sparkR * 1.3 - 0.25, 0.3)
        return V3(clampf(p.x, -half, half), p.y, z)
    }

    private func stepSpark(_ dt: Float, _ t: Float, _ night: Bool, _ rng: inout RNG) {
        let u = Workshop.unit
        var look: V3? = nil
        // after midnight it goes to lie by the sleepers; a fish in sight, it is off after it
        if night {
            switch spkJob { case .goSleep, .sleep: break
            default:
                let away: Float = pileAt.x > 0 ? 1 : -1
                spkJob = .goSleep(pileAt + V3(away * 0.55 * u, 0, -0.15 * u))
                spkGoing = 0; spkSide = 0
            }
        } else if case .goSleep = spkJob { spkJob = .rest(2) } else if case .sleep = spkJob { spkJob = .rest(2) }
        if !night, fishInView {
            switch spkJob { case .chase, .idea: break; default: spkJob = .chase }
        }
        nextIdea -= dt
        nextCheck -= dt
        switch spkJob {
        case .rest(var left):
            left -= dt
            _ = sparkGo(spk, dt)
            if left > 0 { spkJob = .rest(left); break }
            // what next: an idea for one who is typing, now and then; otherwise a look at a screen, or a roll somewhere
            let typing = bots.filter { if case .type = $0.task { return true } else { return false } }
            if nextCheck <= 0, Workshop.config.screen, Workshop.config.sparkClock {
                nextCheck = rng.range(90, 180)
                spkJob = .goClock
            } else if nextIdea <= 0, !typing.isEmpty {
                nextIdea = rng.range(40, 80)
                spkJob = .goIdea(typing.min { simd_length($0.pos - spk) < simd_length($1.pos - spk) }!)
            } else if rng.uni() < 0.7, case let others = terminals.filter({ $0 !== lastPeek }), !others.isEmpty {
                spkJob = .goPeek(others[rng.int(others.count)])
            } else {
                spkJob = .roam(place(&rng))
            }
        case .roam(let to):
            if sparkGo(to, dt) { spkJob = .rest(rng.range(2, 4)) }
        case .goPeek(let term):
            // to the side of the one who types, in front of the screen
            let at = term.spot - term.side * (0.42 * u)
            if sparkGo(at, dt) { spkJob = .peek(term, rng.range(3.5, 5)); lastPeek = term; peeked(term, &rng) }
        case .peek(let term, var left):
            left -= dt
            look = term.pos + V3(0, 0.2 * u, 0)
            // leaning in, a little bob now and then, as if to see better
            spkNod = 0.012 * u * max(0, sin(left * 4.5))
            spkJob = left <= 0 ? .rest(rng.range(1.5, 3)) : .peek(term, left)
        case .goIdea(let b):
            // they stopped typing before it got there: it tries someone else soon
            guard case .type(let term, _) = b.task else { spkJob = .rest(1); nextIdea = 0; break }
            let at = term.spot - term.side * (0.42 * u) + term.out * (0.12 * u)
            look = b.pos + V3(0, 0.2 * u, 0)
            if sparkGo(at, dt) {
                // it lights up; the one typing turns to look
                spkJob = .idea(b, 2.2)
                pulse = 0.001
                b.awe = 1.6
            }
        case .idea(let b, var left):
            left -= dt
            look = b.pos + V3(0, 0.2 * u, 0)
            if left <= 0 {
                // and with that it works: DONE on the screen, and a cheer
                if case .type(let term, _) = b.task {
                    term.user = nil
                    term.win = 3
                    b.task = .cheer(rng.range(2, 2.8))
                    showOff(term, by: b, rng: &rng)
                }
                spkJob = .rest(rng.range(2, 3))
            } else {
                spkJob = .idea(b, left)
            }
        case .chase:
            guard let fish = visitor, fishInView else { spkJob = .rest(rng.range(1, 2)); break }
            // along the sand under it, a little behind
            _ = sparkGo(V3(fish.pos.x - fish.F.x * 0.3 * u, 0, clampf(fish.pos.z, -0.3, zFront - 0.6)), dt, near: 0.02)
            look = fish.pos
        case .goClock:
            // across to under the middle of the screen, staying as far back as it is
            let zc = spk.z, mid = Float(glass.x) + Float(glass.w) / 2
            let x = cam.pos.x + (mid - cam.cx) * (cam.pos.z - zc) / (cam.focal * cam.aspect)
            if glass.w == 0 { spkJob = .rest(1); break }
            if sparkGo(V3(x, 0, zc), dt) { spkJob = .clock(rng.range(3.5, 5)) }
        case .clock(var left):
            left -= dt
            // it faces us and gives a little bounce now and then: so that is the time
            spkNod = 0.016 * u * max(0, sin(left * 3.2))
            spkJob = left <= 0 ? .rest(rng.range(1.5, 3)) : .clock(left)
        case .goSleep(let at):
            look = nil
            if sparkGo(at, dt) { spkJob = .sleep }
        case .sleep:
            _ = sparkGo(spk, dt)
        }
        let before = spk
        spk = inSparkRoom(spk + spkVel * dt)
        // every bit of sand it covers turns it, whichever way it goes, the way a wheel turns;
        // rolling towards us or away it keeps the way it was turning, so it never jerks round the other way
        let moved = V3(spk.x - before.x, 0, spk.z - before.z)
        if abs(moved.x) > 0.5 * abs(moved.z) && abs(moved.x) > 1e-6 { rollDir = moved.x > 0 ? 1 : -1 }
        spin -= rollDir * simd_length(moved) / sparkR
        // its face turns to what it looks at, or a little towards where it rolls; never round to its back
        if let at = look {
            spkFaceTo = clampf(atan2(at.x - spk.x, at.z - spk.z), -1.0, 1.0)
        } else {
            spkFaceTo = clampf(spkVel.x * 3, -0.5, 0.5)
        }
        spkFace += (spkFaceTo - spkFace) * min(1, dt * 1.5)
        sway = spkFace
        switch spkJob { case .peek, .clock: break; default: spkNod *= max(0, 1 - dt * 4) }
        // asleep it breathes, slowly; awake it bobs a little as it rolls
        if case .sleep = spkJob {
            bobY = 0.006 * u * sin(t * 0.9)
        } else {
            bobY = spkNod + 0.006 * u * abs(sin(spin * 2))
        }
    }

    /// What the options window can make happen at once, to see it without waiting.
    enum Event: Int, CaseIterable { case fish, idea, glow, checkTime, chase, clam, bottle, kelp, wave }

    func happen(_ e: Event) {
        let sparkFree: Bool
        switch spkJob { case .rest, .roam, .goPeek, .peek: sparkFree = true; default: sparkFree = false }
        switch e {
        case .fish: if visitor == nil { nextFish = 0 }
        case .idea: nextIdea = 0; if sparkFree { spkJob = .rest(0) }
        case .checkTime: nextCheck = 0; if sparkFree { spkJob = .rest(0) }
        case .glow: nextPulse = 0
        case .chase: nextChase = 0
        case .clam: nextClam = 0
        case .bottle: nextBottle = 0
        case .kelp: nextKelp = 0
        case .wave: nextWave = 0
        }
    }

    /// For trying it out: another hour of the day, or on battery, from now on (nil: as the Mac says).
    func pretend(hour: Float?, battery: Bool?) {
        hourOverride = hour
        batteryOverride = battery
        nextPower = 0
        rethinkDay()
    }

    /// The spark has come to look at a screen: the one typing there looks round at it, and those near turn to see.
    private func peeked(_ term: Terminal, _ rng: inout RNG) {
        for b in bots where b.awe <= 0 {
            if case .type(let x, _) = b.task, x === term { b.awe = rng.range(1.5, 2.5); continue }
            if b.idle && b.load == nil && simd_length(b.pos - term.pos) < 1.2 * Workshop.unit {
                b.task = .notice(sparkAt, rng.range(2, 3))
            }
        }
    }

    private func stepGarden(_ dt: Float) {
        for k in blades.indices {
            // they grow slowly; a sprout quickly, at first
            let g = blades[k].h < blades[k].full * 0.5 ? max(blades[k].grow, 0.003) : 0.003
            blades[k].h = min(blades[k].full, blades[k].h + g * dt)
        }
        for k in clips.indices {
            clips[k].age += dt
            clips[k].p += clips[k].v * dt
            clips[k].v *= 1 - min(1, dt * 0.5)
        }
        clips.removeAll { $0.age > 4 }
    }

    private func stepEvents(_ dt: Float, _ night: Bool, _ rng: inout RNG) {
        func free() -> [Bot] { bots.filter { $0.idle && $0.load == nil && $0.awe <= 0 && $0 !== gardener && $0 !== owl } }
        // a tank burps out a big bubble, and its bot goes after it
        if let bb = big {
            stepBubble(bb, dt, &rng)
        } else if !night {
            nextChase -= dt
            if nextChase <= 0 {
                let f = free()
                nextChase = f.isEmpty ? 5 : rng.range(60, 120)
                if !f.isEmpty {
                    let b = f[rng.int(f.count)]
                    big = BigBubble(p: b.tankTop, chaser: b, heading: b.yaw + .pi + rng.range(-1, 1), fallAt: rng.range(6, 9))
                    b.task = .chase
                }
            }
        }
        // a metal detector, a clam, a pearl
        if let h = hunt {
            stepHunt(h, dt, &rng)
        } else if !night {
            nextClam -= dt
            if nextClam <= 0 {
                let f = free()
                // nobody free right now: try again in a few seconds
                nextClam = f.isEmpty ? 5 : rng.range(240, 420)
                if !f.isEmpty {
                    let b = f[rng.int(f.count)]
                    hunt = Hunt(finder: b)
                    b.task = .detect(somewhere(&rng, from: b), rng.range(7, 11))
                }
            }
        }
        // a bottle comes down with a note in it
        if let bt = bottle {
            stepBottle(bt, dt, &rng)
        } else if !night {
            nextBottle -= dt
            if nextBottle <= 0 {
                nextBottle = rng.range(360, 600)
                var p = place(&rng)
                p.z = min(p.z, zFront - 1.0)
                p.y = topY + 0.25
                bottle = Bottle(p: p, words: Workshop.notes[rng.int(Workshop.notes.count)])
            }
        }
        // one wanders into the kelp and gets caught
        let caught = bots.contains { b in
            switch b.task { case .toKelp, .tangled, .rescue: return true; default: return false }
        }
        if !night && !caught {
            nextKelp -= dt
            if nextKelp <= 0 {
                if let b = free().min(by: { simd_length($0.pos - kelpSpot) < simd_length($1.pos - kelpSpot) }) {
                    b.task = .toKelp(kelpSpot)
                    nextKelp = rng.range(180, 300)
                } else {
                    nextKelp = 5
                }
            }
        }
    }

    private func stepBubble(_ bb: BigBubble, _ dt: Float, _ rng: inout RNG) {
        bb.age += dt
        let b = bb.chaser
        guard case .chase = b.task else { big = nil; return }
        if bb.age < 1.2 {
            // out of the valve and up over its head
            bb.p.y += 0.17 * dt
            bb.p.x += 0.04 * sin(bb.age * 5) * dt
        } else if !bb.falling {
            // drifting about, just too high to reach
            bb.heading += 1.6 * sin(bb.age * 0.9 + 1.3 * sin(bb.age * 0.37)) * dt
            let half = max(visW * 0.5 * (cam.pos.z - bb.p.z) / cam.pos.z - 0.45, 0.3)
            if abs(bb.p.x) > half || bb.p.z < -0.4 || bb.p.z > zFront - 0.8 {
                let back = atan2(-bb.p.x, 0.4 - bb.p.z)
                bb.heading += clampf(wrapAngle(back - bb.heading), -2.5 * dt, 2.5 * dt)
            }
            bb.p += V3(sin(bb.heading), 0, cos(bb.heading)) * (0.085 * dt)
            let hover = b.bodyY + 0.27 * b.s + 0.03 * sin(bb.age * 2.1)
            bb.p.y += (hover - bb.p.y) * min(1, dt * 1.5)
            let near = simd_length(V3(bb.p.x - b.pos.x, 0, bb.p.z - b.pos.z))
            if (bb.age > bb.fallAt && near < 0.3 * b.s) || bb.age > bb.fallAt + 6 { bb.falling = true }
        } else {
            // it comes down, slowly, right onto its nose, and pops
            let d = b.nose - bb.p
            let dist = simd_length(d)
            if dist < 0.015 {
                words.append((b.nose + V3(0, 0.05, 0), 0, "pop!"))
                b.popped(rng: &rng)
                big = nil
                return
            }
            bb.p += d / dist * min(dist, 0.16 * dt)
        }
    }

    private func stepHunt(_ h: Hunt, _ dt: Float, _ rng: inout RNG) {
        h.t += dt
        switch h.stage {
        case 0:
            // still looking; it gives up if it was called away
            if case .detect = h.finder.task {} else { hunt = nil }
        case 1:
            // the clam comes up out of the sand
            h.rise = min(1, h.t / 1.6)
            if rng.uni() < dt * 8 {
                h.finder.bubbles.append(Bot.Bubble(p: h.at + V3(rng.range(-0.05, 0.05), 0.02, rng.range(-0.03, 0.03)),
                                                   v: rng.range(0.15, 0.3), ph: rng.range(0, TAU), size: rng.range(0.1, 0.4), delay: 0))
            }
            if h.t >= 1.6 {
                h.stage = 2
                h.t = 0
                // the others come to see, round the back of it so the eye can see too
                let f = bots.filter { $0 !== h.finder && $0.idle && $0.load == nil && $0 !== owl && $0 !== gardener }
                    .sorted { simd_length($0.pos - h.at) < simd_length($1.pos - h.at) }.prefix(4)
                for (k, o) in f.enumerated() {
                    let a = Float.pi + (Float(k) - Float(f.count - 1) / 2) * 0.8
                    let r = 0.4 * Workshop.unit
                    let p = h.at + V3(sin(a) * r, 0, cos(a) * r * 0.8)
                    o.task = .gather(V3(p.x, seabed.height(p.x, p.z), p.z))
                }
            }
        case 2:
            // it opens: the pearl
            h.open = min(1, h.t / 1.2)
            if h.t > 7.5 {
                h.stage = 3
                h.t = 0
                h.pearl = false
                // the finder takes it to a desk, as a trophy
                let b = h.finder
                b.load = .pearl
                let term = terminals.filter { !$0.trophy && $0.user == nil }.min { simd_length($0.pos - b.pos) < simd_length($1.pos - b.pos) }
                    ?? terminals.min { simd_length($0.pos - b.pos) < simd_length($1.pos - b.pos) }!
                if term.user == nil { term.user = b }
                b.task = .deliver(term)
            }
        default:
            // it shuts, and goes back under the sand
            h.open = max(0, 1 - h.t / 1.2)
            h.rise = h.t < 1.2 ? 1 : max(0, 1 - (h.t - 1.2) / 2)
            if h.t > 3.4 { hunt = nil }
        }
    }

    private func stepBottle(_ bt: Bottle, _ dt: Float, _ rng: inout RNG) {
        let floor = seabed.height(bt.p.x, bt.p.z)
        if bt.rising {
            // empty, it floats up and away
            bt.p.y += 0.2 * dt
            bt.p.x += 0.03 * sin(bt.p.y * 4) * dt
            bt.tilt += (0.3 * sin(bt.p.y * 3) - bt.tilt) * min(1, dt)
            if bt.p.y > topY + 0.4 { bottle = nil }
        } else if !bt.landed {
            bt.p.y -= 0.15 * dt
            bt.tilt = 0.45 * sin(bt.p.y * 5)
            if bt.p.y <= floor + 0.025 {
                bt.p.y = floor + 0.025
                bt.landed = true
                words.append((bt.p + V3(0, 0.08, 0), 0, "thud"))
            }
        } else {
            // it tips over onto its side, and the nearest one comes to see
            bt.tilt += (1.4 - bt.tilt) * min(1, dt * 3)
            bt.wait += dt
            let coming = bots.contains { b in
                switch b.task { case .goBottle, .read: return true; default: return false }
            }
            if !coming && !bt.open {
                let f = bots.filter { $0.idle && $0.load == nil && $0.awe <= 0 && $0 !== owl && $0 !== gardener }
                if let b = f.min(by: { simd_length($0.pos - bt.p) < simd_length($1.pos - bt.p) }) { b.task = .goBottle }
            }
            // nobody came: it floats off again
            if bt.wait > 50 && !coming { bt.rising = true }
        }
    }

    func current(_ t: Float) -> V3 { V3(0.008 + 0.005 * sin(t * 0.2), 0, 0) }

    /// The reef's deep blue, lighter, so the scene never reads as black.
    var water: (top: V3, deep: V3) { (V3(0.036, 0.058, 0.11), V3(0.01, 0.016, 0.03)) }

    func look(_ t: Float) {
        cam.pos.x = 0.2 * sin(t * 0.045)
        cam.pos.y = 0.45 + 0.03 * sin(t * 0.037)
    }

    // MARK: drawing

    func draw(_ buf: CellBuffer, t: Float, cast: (Camera) -> Void, silt: (Camera) -> Void) {
        drawSeabed(buf)
        drawClock(buf, t)
        drawSpark(buf, t)
        if let desk = litDesk, dark > 0.03 { drawFloods(buf, desk) }
        kelp.draw(buf, cam, lamp: topY, time: t)
        for term in terminals { term.draw(buf, cam) }
        drawGarden(buf, t)
        if let h = hunt { drawClam(buf, h, t) }
        if let bt = bottle { drawBottle(buf, bt) }
        for c in crates where !c.held {
            let f = V3(sin(c.yaw), 0, cos(c.yaw)), r = V3(cos(c.yaw), 0, -sin(c.yaw)), u = Workshop.unit
            box(buf, cam, c.pos + V3(0, 0.045 * u, 0), r * (0.06 * u), V3(0, 0.045 * u, 0), f * (0.04 * u), mat: Mat.crate, oid: Workshop.crateOid)
        }
        for b in bots { b.draw(buf, cam, time: t) }
        drawTangles(buf, t)
        visitor?.draw(buf, cam, time: t)
        drawSnow(buf, t)
        drawBubbles(buf)
        if let bb = big {
            let r = 0.045 * Workshop.unit * min(1, 0.4 + bb.age)
            disc(buf, cam, bb.p, radius: r, mat: Mat.bigBubble, oid: Workshop.bubbleOid)
        }
        drawZeds(buf)
        drawWords(buf)
    }

    /// Digits five wide and seven high, for the clock.
    static let digits: [Character: [String]] = [
        "0": [".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
        "1": ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."],
        "2": [".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"],
        "3": [".###.", "#...#", "....#", "..##.", "....#", "#...#", ".###."],
        "4": ["...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."],
        "5": ["#####", "#....", "####.", "....#", "....#", "#...#", ".###."],
        "6": ["..##.", ".#...", "#....", "####.", "#...#", "#...#", ".###."],
        "7": ["#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."],
        "8": [".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."],
        "9": [".###.", "#...#", "#...#", ".####", "....#", "...#.", ".##.."],
        ":": [".", ".", "#", ".", "#", ".", "."],
    ]

    /// The clock on an old curved monitor hanging from an arm out of sight above: the time big and orange, a line of
    /// readouts over it and a graph under it. Drawn straight into the cells, so the figures stay sharp, and further back
    /// than everything else, so whatever swims by passes in front of it.
    private func drawClock(_ buf: CellBuffer, _ t: Float) {
        let cfg = Workshop.config
        glass = (0, 0, 0, 0)
        guard cfg.screen else { return }
        let cols = grid.cols, rows = grid.rows
        let z = cam.project(V3(0, topY, clockZ)).z
        func put(_ x: Int, _ y: Int, _ g: UInt8, _ c: V3) {
            guard x >= 0, y >= 0, x < cols, y < rows else { return }
            let i = y * cols + x
            // what comes later at the same depth goes over it: the glass first, then what is on it
            if z > buf.depth[i] { return }
            buf.depth[i] = z
            buf.mat[i] = Mat.clock
            buf.oid[i] = Workshop.clockOid
            buf.glyph[i] = g
            buf.color[i] = c
        }
        func text(_ x: Int, _ y: Int, _ s: String, _ c: V3) {
            for (k, b) in s.utf8.enumerated() where b != 32 { put(x + k, y, b, c) }
        }
        // a square of a figure is a whole number of rows, so the figures stay sharp
        let pr = max(1, Int((Float(rows) * 0.105 / 7).rounded()))
        let pc = max(1, Int((Float(pr) * grid.cellAspect).rounded()))
        let graphH = cfg.graph ? 11 * pr : 0
        // room for "88:88" and a margin each side
        let gw = 31 * pc
        let gh = (cfg.readouts ? 2 : 1) + 7 * pr + (cfg.graph ? 2 + graphH : 0) + 1
        // it swings a little in the water, slowly
        let swing = cfg.sway ? 1.6 * Float(pc) * sin(t * TAU / 26) : 0
        let gx = (cols - gw) / 2 + Int(swing.rounded()), gy = max(6, Int(Float(rows) * 0.1))
        glass = (gx, gy, gw, gh)
        let orange = rgb(255, 150, 60), casing = deskTint * 0.5, edge = rgb(150, 90, 50) * 0.55
        // the casing, round at the corners, with the glass bulging out of it
        let l = gx - 3, r = gx + gw + 2, top = gy - 2, bottom = gy + gh + 2
        for y in top...bottom {
            for x in l...r {
                let side = x == l || x == r, end = y == top || y == bottom
                if side && end { continue }
                if end { put(x, y, x == l + 1 || x == r - 1 ? ch(y == top ? "." : "'") : ch("-"), casing); continue }
                if side { put(x, y, ch("|"), casing); continue }
                if y >= gy && y < gy + gh && (x == gx - 1 || x == gx + gw) { put(x, y, ch(x < gx ? "(" : ")"), edge); continue }
                if (y == gy - 1 || y == gy + gh) && x >= gx && x < gx + gw { put(x, y, ch(y < gy ? "_" : "-"), edge * 0.6); continue }
                put(x, y, 0, .zero)
            }
        }
        // the chin under the glass: a light, a name and two knobs
        let chin = gy + gh + 1
        put(gx + 1, chin, ch("*"), rgb(120, 255, 140) * 0.7)
        text(gx + 3, chin, "CLAUDE-1", casing * 1.3)
        text(gx + gw - 5, chin, "o  o", casing * 1.4)
        // the arm it hangs from, out of sight above, with a joint half way
        let ax = cols / 2, bx = gx + gw / 2, by = top - 1
        if by >= 0 {
            for y in 0...by {
                let f = Float(y + 1) / Float(by + 1)
                let x = Int((Float(ax) + Float(bx - ax) * f).rounded())
                put(x, y, y == by / 2 ? ch("o") : strokeGlyph(Float(bx - ax), Float(by + 1) * 2), casing * 1.2)
            }
            text(bx - 2, by, "_|=|_", casing * 1.2)
        }
        // the readouts
        var y = gy
        if cfg.readouts {
            let dim = orange * 0.6
            text(gx + 2, y, "BOTS \(bots.count)", dim)
            let mid: String
            if case .clock = spkJob { mid = "HI CLAUDE" } else { mid = "DEPTH 40M" }
            text(gx + (gw - mid.count) / 2, y, mid, dim)
            let air = "AIR \(100 - Int(t / 60) % 50)%"
            text(gx + gw - 2 - air.count, y, air, dim)
            y += 2
        } else {
            y += 1
        }
        // the time, the colon blinking with the seconds
        let glyphs = clockText.compactMap { c -> [String]? in c == ":" && Int(t) % 2 == 1 ? [".", ".", ".", ".", ".", ".", "."] : Workshop.digits[c] }
        let tw = (glyphs.reduce(0) { $0 + $1[0].count + 1 } - 1) * pc
        var x0 = gx + (gw - tw) / 2
        for g in glyphs {
            for (row, line) in g.enumerated() {
                for (col, c) in line.enumerated() where c == "#" {
                    for dy in 0..<pr {
                        let yy = y + row * pr + dy
                        // every other line a little dimmer: the scan lines
                        for dx in 0..<pc { put(x0 + col * pc + dx, yy, ch("#"), orange * (yy % 2 == 0 ? 1 : 0.78)) }
                    }
                }
            }
            x0 += (g[0].count + 1) * pc
        }
        y += 7 * pr + 1
        guard cfg.graph else { return }
        // the timeline: now on the right, two cells a second, between two red rails. A pale main line wanders along;
        // each bot at work peels a strand of its own colour off it, and the strand runs back in when the job is done
        let w = gw - 4, now = gx + 2 + w - 1, railT = y, railB = y + graphH - 1
        let mid = Float(y) + Float(graphH - 1) / 2, span = Float(graphH - 1) / 2 - 1
        let rail = rgb(235, 80, 50) * 0.85, white = rgb(238, 236, 245), dust = rgb(150, 160, 190) * 0.4
        let hues = [rgb(255, 205, 90), rgb(255, 140, 45), rgb(250, 175, 120), rgb(235, 105, 70)]
        let cps: Float = 2
        for k in 0..<w where (Int(t * cps) - k) % 12 == 0 {
            for r in railT + 1..<railB { put(now - k, r, ch("."), orange * 0.13) }
        }
        // a curve, in rows from the middle (down is +): where it sits in a row picks the character, so it moves smoothly
        func curve(from: Float, to: Float, _ c: V3, flat: UInt8 = ch("-"), _ f: (Float) -> Float) {
            for k in 0..<w {
                let tau = t - Float(k) / cps
                if tau < from || tau > to { continue }
                let a = mid + f(tau - 0.5 / cps), b = mid + f(tau + 0.5 / cps)
                if abs(b - a) > 0.4 {
                    let r0 = Int((min(a, b) + 0.5).rounded(.down)), r1 = max(r0, Int((max(a, b) + 0.5).rounded(.up)) - 1)
                    for r in r0...r1 where r > railT && r < railB { put(now - k, r, b < a ? ch("/") : ch("\\"), c) }
                } else {
                    // a line in the lower half of a row is a "_" there; high in a row, it is a "_" in the row above
                    let m = mid + f(tau), r = Int(m.rounded()), d = m - Float(r)
                    let (rr, g) = d > 0.25 ? (r, ch("_")) : d < -0.25 ? (r - 1, ch("_")) : (r, flat)
                    if rr > railT && rr < railB { put(now - k, rr, g, c) }
                }
            }
        }
        // bits of old strands drifting about, cut loose long ago
        for k in 0..<w / 2 + 4 {
            let s = Int(t) - k
            var h = UInt32(truncatingIfNeeded: s &* 73_856_093) ^ 0x9E37_79B9
            h = (h ^ (h >> 15)) &* 0x2C1B_3C6D; h ^= h >> 12
            guard h % 5 == 0 else { continue }
            let row = (Float(h >> 8 % 1000) / 1000 * 2 - 1) * span, tilt = (Float(h >> 20 % 100) / 100 - 0.5) * 0.8
            let start = Float(s)
            curve(from: start, to: start + Float(2 + h % 3), dust) { row + tilt * ($0 - start) }
        }
        func main(_ tau: Float) -> Float { span * (0.2 * sin(tau * 0.11) + 0.1 * sin(tau * 0.29 + 1)) }
        // each bot has its own lane, above or below, and swings out to it slowly, with a little wander of its own
        let lanes: [Float] = [-0.45, 0.45, -0.78, 0.78]
        for st in strands {
            let lane = lanes[st.bot % lanes.count] * span, swing = 9 * Float(pr), end = st.to ?? t
            func off(_ tau: Float) -> Float {
                let out = smooth(0, swing, tau - st.from) * smooth(0, swing, end - tau + (st.to == nil ? swing : 0))
                return main(tau) + out * (lane + 0.25 * span * 0.3 * sin(tau * 0.37 + Float(st.bot)))
            }
            curve(from: st.from, to: end, hues[st.bot % hues.count], off)
            if st.to == nil { put(now, Int((mid + off(t)).rounded()), ch("o"), hues[st.bot % hues.count]) }
        }
        curve(from: -.infinity, to: .infinity, white, flat: ch("="), main)
        put(now, Int((mid + main(t)).rounded()), ch("@"), white)
        for k in 0..<w { put(now - k, railT, ch("="), rail); put(now - k, railB, ch("="), rail) }
        // under it, what each strand is: the bot's number and what it is doing, in its colour
        let names = ["type": "TYPING", "goType": "TO DESK", "fetch": "FETCHING", "fix": "FIXING", "goHelp": "HELPING", "help": "HELPING",
                     "chase": "CHASING", "detect": "SEARCHING", "found": "FOUND IT", "gather": "GATHERING", "deliver": "DELIVERING",
                     "goBottle": "TO BOTTLE", "read": "READING", "toKelp": "TO KELP", "tangled": "TANGLED", "tend": "GARDENING",
                     "goGarden": "TO GARDEN", "chat": "CHATTING", "meet": "MEETING", "await": "WAITING", "follow": "FOLLOWING",
                     "sleep": "ASLEEP", "goSleep": "TO BED"]
        let slot = w / max(bots.count, 1)
        for (k, b) in bots.enumerated() {
            let job = "\(b.task)".prefix { $0 != "(" }
            let label = "\(k + 1) " + (b.idle ? "IDLE" : names[String(job)] ?? job.uppercased())
            text(gx + 2 + k * slot, railB + 1, String(label.prefix(slot - 1)), hues[k % hues.count] * (b.idle ? 0.45 : 0.85))
        }
    }

    /// The floodlights at night: a thin pole, and a lamp on top turned to the one at work.
    private func drawFloods(_ buf: CellBuffer, _ desk: Terminal) {
        let u = Workshop.unit
        for f in floods(desk) {
            beam(buf, cam, f.foot, f.head, 0.016 * u, side: V3(0, 0, 1), mat: Mat.flood, oid: Workshop.floodOid)
            // the pole is thinner than a character: a line of them as well, so it never breaks up
            buf.stroke(cam.project(f.foot) - V3(0, 0, 0.01), cam.project(f.head) - V3(0, 0, 0.01), rgb(176, 182, 198) * (0.7 * dark), glyph: ch("|"))
            let d = norm(f.at - f.head)
            let side = norm(simd_cross(d, V3(0, 1, 0)), V3(1, 0, 0))
            let upv = simd_cross(side, d)
            box(buf, cam, f.head + d * (0.02 * u), side * (0.04 * u), upv * (0.028 * u), d * (0.025 * u),
                mat: Mat.flood, oid: Workshop.floodOid + 1)
        }
    }

    /// Words in the water: centred on a point, in front of everything.
    private func label(_ buf: CellBuffer, _ text: String, at p: V3, _ col: V3, pad: Bool) {
        let s = cam.project(p)
        if s.z < 0.6 { return }
        let b = Array((pad ? " " + text + " " : text).utf8)
        let x0 = s.x - Float(b.count) / 2
        for (k, g) in b.enumerated() {
            buf.plot(V3(x0 + Float(k) + 0.5, s.y, 0.05), g == 32 ? ch(" ") : g, col)
        }
    }

    private func drawWords(_ buf: CellBuffer) {
        for w in words {
            let fade = 1 - smooth(1.0, 1.6, w.age)
            label(buf, w.text, at: w.p + V3(0, 0.05 * w.age, 0), rgb(255, 240, 200) * fade, pad: false)
        }
        // the note held up: what it says, over its head
        if let bt = bottle {
            for b in bots { if let at = b.noteAt { label(buf, bt.words, at: at, rgb(255, 246, 225), pad: true) } }
        }
    }

    private func drawGarden(_ buf: CellBuffer, _ t: Float) {
        for bl in blades {
            // a blade bends over a little more towards its tip, and sways
            let bend = bl.lean + 0.22 * sin(t * 0.8 + bl.ph) + 0.08 * sin(t * 1.9 + bl.ph * 2)
            let side = V3(1, 0, 0.35)
            var last = cam.project(bl.root)
            for k in 1...4 {
                let u = Float(k) / 4
                let p = bl.root + V3(0, bl.h * u, 0) + side * (bend * bl.h * u * u)
                let q = cam.project(p)
                buf.stroke(last, q, rgb(96, 178, 112) * (0.45 + 0.45 * u))
                last = q
            }
        }
        for c in clips {
            let p = cam.project(c.p)
            if p.z < 0.6 { continue }
            buf.plot(p, c.age < 2 ? ch(",") : ch("."), rgb(110, 190, 120) * (0.8 * (1 - c.age / 4)))
        }
    }

    /// A little clam: a shallow bowl below and a lid hinged at its back, that lifts.
    private func drawClam(_ buf: CellBuffer, _ h: Hunt, _ t: Float) {
        let u = Workshop.unit, R: Float = 0.1 * u, deep: Float = 0.03 * u
        let X = V3(1, 0, 0), Y = V3(0, 1, 0), Z = V3(0, 0, 1)
        let c = h.at + Y * (0.012 * u - (1 - h.rise) * 0.07 * u)
        let hinge = c - Z * (R * 0.9)
        clamMid = cam.project(c)
        let lift = h.open * 1.05
        func shellPoint(_ rho: Float, _ phi: Float, top: Bool) -> V3 {
            var p = c + (X * cos(phi) * 1.1 + Z * sin(phi) * 0.9) * (R * rho)
            let bowl = deep * (1 - rho * rho)
            p = p + Y * (top ? bowl : -bowl)
            guard top else { return p }
            // the lid turns up about the hinge
            let v = p - hinge
            let y = v.y * cos(lift) + v.z * sin(lift), z = v.z * cos(lift) - v.y * sin(lift)
            return hinge + V3(v.x, y, z)
        }
        let n = 18, m = 4
        for top in [false, true] {
            for i in 0..<n {
                for j in 0..<m {
                    let p0 = Float(i) / Float(n) * TAU, p1 = Float(i + 1) / Float(n) * TAU
                    let r0 = Float(j) / Float(m), r1 = Float(j + 1) / Float(m)
                    let a = shellPoint(r0, p0, top: top), b = shellPoint(r0, p1, top: top)
                    let cc = shellPoint(r1, p1, top: top), d = shellPoint(r1, p0, top: top)
                    var nrm = norm(simd_cross(cc - a, b - d))
                    if simd_dot(nrm, cam.pos - a) < 0 { nrm = -nrm }
                    // inside: the pale pink of the inside of a shell
                    let inside: Float = (top ? simd_dot(nrm, shellPoint(0, 0, top: true) - hinge) < 0 : nrm.y > 0) ? 1 : 0
                    let l = lit(nrm)
                    func v(_ q: V3, _ ph: Float, _ rr: Float) -> Vtx { Vtx(s: cam.project(q), lum: l, p: V3(ph / TAU, rr, inside)) }
                    buf.tri(v(a, p0, r0), v(b, p1, r0), v(cc, p1, r1), mat: Mat.clamShell, oid: Workshop.clamOid + (top ? 1 : 0))
                    buf.tri(v(a, p0, r0), v(cc, p1, r1), v(d, p0, r1), mat: Mat.clamShell, oid: Workshop.clamOid + (top ? 1 : 0))
                }
            }
        }
        if h.pearl && h.open > 0.2 {
            disc(buf, cam, c + Y * (0.028 * u), radius: 0.026 * u * min(1, h.open * 1.5), mat: Mat.pearl, oid: Workshop.pearlOid)
        }
    }

    /// A green glass bottle with a cork, and a rolled note inside.
    private func drawBottle(_ buf: CellBuffer, _ bt: Bottle) {
        let u = Workshop.unit
        let A = V3(sin(bt.tilt), cos(bt.tilt), 0), S = V3(cos(bt.tilt), -sin(bt.tilt), 0), Z = V3(0, 0, 1)
        // it lies on its side on the sand: its middle raised by its own width
        let base = bt.p + V3(0, 0.02 * u * min(bt.tilt, 1), 0) - A * (0.06 * u)
        box(buf, cam, base + A * (0.05 * u), S * (0.024 * u), A * (0.05 * u), Z * (0.024 * u), mat: Mat.bottle, oid: Workshop.bottleOid)
        beam(buf, cam, base + A * (0.1 * u), base + A * (0.14 * u), 0.022 * u, side: Z, mat: Mat.bottle, oid: Workshop.bottleOid + 1)
        if !bt.open {
            box(buf, cam, base + A * (0.148 * u), S * (0.01 * u), A * (0.01 * u), Z * (0.01 * u), mat: Mat.crate, oid: Workshop.bottleOid + 2)
        }
    }

    /// Strands of kelp caught round a bot, from the nearest stem.
    private func drawTangles(_ buf: CellBuffer, _ t: Float) {
        for b in bots {
            guard case .tangled = b.task,
                  let stem = kelp.stems.min(by: { simd_length($0.root - b.pos) < simd_length($1.root - b.pos) }) else { continue }
            let c = V3(b.pos.x, b.bodyY, b.pos.z)
            let w = Bot.halfW * b.s, h = Bot.halfH * b.s, d = Bot.halfD * b.s
            let r = b.right, f = b.fwd, up = V3(0, 1, 0)
            let near = stem.pos.min { abs($0.y - b.bodyY) < abs($1.y - b.bodyY) } ?? stem.root
            let green = rgb(120, 215, 90)
            func line(_ a: V3, _ z: V3, wrap: Bool = false) {
                buf.stroke(cam.project(a), cam.project(z), green * (wrap ? 1 : 0.8), glyph: wrap ? ch("~") : 0)
            }
            let wob = 0.01 * b.s * sin(t * 6)
            // from the stem to its side, and across its front and over its top
            let lt = c - r * w + up * (h * 0.6) + f * (d + 0.01 * b.s)
            let rb = c + r * w - up * (h * 0.5) + f * (d + 0.01 * b.s)
            let lb = c - r * w - up * (h * 0.3) + f * (d + 0.01 * b.s)
            let rt = c + r * w + up * (h * 0.9) + f * (d * 0.2)
            line(near, lt + up * wob)
            line(lt + up * wob, rb, wrap: true)
            line(near + up * (0.05 * b.s), lb)
            line(lb, rt - up * wob, wrap: true)
            line(rt - up * wob, c - r * (w * 0.7) + up * (h + 0.01 * b.s), wrap: true)
            line(near - up * (0.04 * b.s), c - r * w - up * (h * 0.9) + f * d)
        }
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
        // the mark itself, as a fan from its middle: every point of its outline can be seen from there
        let o = vtx(0, 0, thick, 0, 0, lf)
        let pts = Workshop.outline
        for j in 0..<pts.count {
            let q0 = pts[j], q1 = pts[(j + 1) % pts.count]
            let a = SIMD2<Float>(q0.0, q0.1) * R, b = SIMD2<Float>(q1.0, q1.1) * R
            let ra = simd_length(a) / R, rb = simd_length(b) / R
            buf.tri(o, vtx(a.x, a.y, thick, ra, 0, lf), vtx(b.x, b.y, thick, rb, 0, lf), mat: Mat.spark, oid: oid)
            // its edge, seen when the spark is turned a little away
            let e = norm(simd_cross(V3(b.x - a.x, b.y - a.y, 0), V3(0, 0, 1)))
            let ew = sparkPoint(V3(e.x, e.y, 0)) - sparkPoint(.zero)
            let le = 0.25 + 0.45 * max(0, simd_dot(norm(ew), lightDir))
            let a0 = vtx(a.x, a.y, thick, ra, 0, le), b0 = vtx(b.x, b.y, thick, rb, 0, le)
            let a1 = vtx(a.x, a.y, -thick, ra, 0, le), b1 = vtx(b.x, b.y, -thick, rb, 0, le)
            buf.tri(a0, b0, b1, mat: Mat.spark, oid: oid)
            buf.tri(a0, b1, a1, mat: Mat.spark, oid: oid)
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
        let fade = smooth(12.5, 7.5, zd)
        if fade <= 0 { return (0, .zero) }
        let down = Float(r) + 0.5 - cam.cy
        let lip = r > 0 && down > 1.6 && zd < 7 && buf.mat[i - cols] == Mat.sand
            && buf.depth[i - cols] > zd * down / (down - 1) * 1.25 + 0.3
        guard c & 1 == 0 || lip else { return (0, .zero) }
        // the slope only for the cells that get a grain: it takes four looks at the height of the sand
        let (sx, sz) = seabed.slope(p.x, p.z)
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
        let dx = p.x - spk.x, dz = p.z - spk.z
        let warm = 0.45 * exp(-(dx * dx + dz * dz) / 0.25)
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
        case Mat.kelp:
            (buf.glyph[i], buf.color[i]) = Kelp.cell(buf, c, r)
            return true
        case Mat.clamShell:
            let p = buf.par[i], l = buf.lum[i]
            let e = buf.rim(c, r)
            let shell = rgb(206, 182, 204)
            if e.edge {
                buf.glyph[i] = rimGlyph(e.gx, e.gy, round: true)
                buf.color[i] = shell * (0.5 + 0.5 * l)
            } else if p.z > 0.5 {
                // the inside, pale and pearly
                buf.glyph[i] = l > 0.6 ? ch("o") : ch(":")
                buf.color[i] = rgb(246, 208, 218) * (0.45 + 0.55 * l)
            } else {
                // ribs running out from the hinge
                let rib = abs(p.x * 16 - (p.x * 16).rounded()) < 0.22
                buf.glyph[i] = rib ? strokeGlyph(Float(c) + 0.5 - clamMid.x, Float(r) + 0.5 - clamMid.y) : (l > 0.55 ? ch("=") : ch("-"))
                buf.color[i] = shell * (rib ? 0.35 + 0.45 * l : 0.45 + 0.55 * l)
            }
            return true
        case Mat.bigBubble:
            let p = buf.par[i]
            let e = buf.rim(c, r)
            if e.edge {
                buf.glyph[i] = rimGlyph(e.gx, e.gy, round: true)
                buf.color[i] = rgb(190, 228, 255)
            } else if (p.x + 0.4) * (p.x + 0.4) + (p.y - 0.45) * (p.y - 0.45) < 0.09 {
                // a bright spot where the light catches it
                buf.glyph[i] = ch("'")
                buf.color[i] = rgb(240, 250, 255)
            } else {
                // otherwise clear: the water behind shows through
                (buf.glyph[i], buf.color[i]) = background(c, r, time)
            }
            return true
        case Mat.pearl:
            let p = buf.par[i]
            let e = buf.rim(c, r)
            let pearl = rgb(252, 238, 244)
            if e.edge {
                buf.glyph[i] = rimGlyph(e.gx, e.gy, round: true)
                buf.color[i] = pearl * 0.85
            } else {
                let shine = (p.x + 0.35) * (p.x + 0.35) + (p.y - 0.35) * (p.y - 0.35) < 0.12
                buf.glyph[i] = shine ? ch("*") : ch("@")
                buf.color[i] = shine ? V3(1, 1, 1) : pearl * (0.85 + 0.15 * sin(time * 2))
            }
            return true
        case Mat.bottle:
            let p = buf.par[i], l = buf.lum[i]
            let e = buf.rim(c, r)
            if buf.oid[i] >= Workshop.botOid {
                // the note, held up
                let paper = rgb(240, 228, 200)
                buf.glyph[i] = e.edge ? rimGlyph(e.gx, e.gy, round: false) : ch("~")
                buf.color[i] = paper * (e.edge ? 0.8 : 0.6)
                return true
            }
            let glass = rgb(100, 196, 140)
            let face = Int(p.z.rounded())
            let note = buf.oid[i] == Workshop.bottleOid && face >= 4 && abs(p.x) < 0.5 && abs(p.y) < 0.55 && !(bottle?.open ?? true)
            if e.edge {
                buf.glyph[i] = rimGlyph(e.gx, e.gy, round: true)
                buf.color[i] = glass * (0.5 + 0.5 * l)
            } else if note {
                // the note rolled up inside
                buf.glyph[i] = ch("~")
                buf.color[i] = rgb(236, 222, 190) * 0.75
            } else {
                buf.glyph[i] = l > 0.7 ? ch("/") : ch(":")
                buf.color[i] = glass * (0.35 + 0.5 * l)
            }
            return true
        case Mat.flood:
            // fades in at dusk and out at dawn
            let l = buf.lum[i]
            let e = buf.rim(c, r)
            if buf.oid[i] == Workshop.floodOid {
                buf.glyph[i] = ch("|")
                buf.color[i] = rgb(176, 182, 198) * ((0.55 + 0.35 * l) * dark)
            } else {
                // the lamp: lit up warm, brightest where it faces this way
                buf.glyph[i] = e.edge ? rimGlyph(e.gx, e.gy, round: true) : (l > 0.5 ? ch("@") : ch("#"))
                buf.color[i] = lerp(rgb(255, 220, 150), rgb(255, 250, 220), l) * dark
            }
            return true
        case Mat.clock:
            // drawn as it is to be seen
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
        let cols = grid.cols, rows = grid.rows
        // the whole scene a stop brighter than the reef's colours: orange bots and sand read dim next to its white anemone
        buf.color.withUnsafeMutableBufferPointer { col in for i in col.indices { col[i] *= 1.35 } }
        let mats = buf.mat
        for i in mats.indices where mats[i] == Mat.screen || mats[i] == Mat.pearl {
            if mats[i] == Mat.screen {
                backdrop[i] += V3(0.02, 0.06, 0.06) * (1 + dark)
                continue
            }
            // the pearl glows softly round itself
            let c = i % cols, r = i / cols
            for dy in -1...1 {
                for dx in -3...3 {
                    let x = c + dx, y = r + dy
                    guard x >= 0, y >= 0, x < cols, y < rows else { continue }
                    let k = 1 / (1 + Float(dx * dx) * 0.35 + Float(dy * dy) * 1.4)
                    backdrop[y * cols + x] += V3(0.03, 0.026, 0.03) * k
                }
            }
        }
        // the glass of the clock glows faintly orange, in lines, darker towards its curved edges
        if glass.w > 0 {
            for y in max(glass.y, 0)..<min(glass.y + glass.h, rows) {
                for x in max(glass.x, 0)..<min(glass.x + glass.w, cols) where buf.mat[y * cols + x] == Mat.clock {
                    let u = (Float(x - glass.x) + 0.5) / Float(glass.w) * 2 - 1, v = (Float(y - glass.y) + 0.5) / Float(glass.h) * 2 - 1
                    let k = max(0, 1 - 0.35 * u * u - 0.5 * v * v) * (y % 2 == 0 ? 1 : 0.55)
                    backdrop[y * cols + x] += rgb(255, 120, 40) * (0.05 * k)
                }
            }
        }
        guard dark > 0.01 else { return }
        // at night everything is a little dimmer, but the screens, the floodlights and what they light
        let dim = 1 - 0.12 * dark
        buf.color.withUnsafeMutableBufferPointer { col in
            for i in col.indices {
                let m = mats[i]
                // the spark keeps all its light
                if m == Mat.screen || m == Mat.flood || m == Mat.pearl || m == Mat.clock || m == Mat.spark { continue }
                col[i] *= dim
            }
        }
        // asleep by the heap, the spark is a night light: a soft warm glow round it that breathes
        if case .sleep = spkJob {
            let c = cam.project(sparkAt)
            if c.z > 0.6 {
                let rad = sparkR * cam.focal / c.z * 2.6, breathe = 0.85 + 0.15 * sin(t * 0.9)
                let x0 = max(Int(c.x - rad), 0), x1 = min(Int(c.x + rad), cols - 1)
                let y0 = max(Int(c.y - rad / 2), 0), y1 = min(Int(c.y + rad / 2), rows - 1)
                if x0 <= x1 && y0 <= y1 {
                    for y in y0...y1 {
                        for x in x0...x1 {
                            let dx = (Float(x) + 0.5 - c.x) / rad, dy = (Float(y) + 0.5 - c.y) * 2 / rad
                            let k = max(0, 1 - (dx * dx + dy * dy)) * dark * breathe
                            if k <= 0 { continue }
                            let i = y * cols + x
                            backdrop[i] += rgb(255, 190, 140) * (0.07 * k)
                            if buf.mat[i] != Mat.spark { buf.color[i] *= 1 + 0.6 * k }
                        }
                    }
                }
            }
        }
        guard let desk = litDesk else { return }
        let warm = rgb(255, 232, 170)
        for f in floods(desk) {
            let a = cam.project(f.head), b = cam.project(f.at)
            guard a.z > 0.6, b.z > 0.6 else { continue }
            // a cone of light from the lamp down to the desk, in cells (a cell is twice as tall as wide)
            let vx = b.x - a.x, vy = (b.y - a.y) * 2
            let len2 = max(vx * vx + vy * vy, 1e-3)
            let len = len2.squareRoot()
            // a floodlight, not a torch: a wide wash that spreads past the desk onto the sand around it
            let spread = len * 0.85 + 6
            // the light reaches 1.6 of the way to the desk and is at most this wide: the box that holds it
            let e = a + (b - a) * 1.6, pad = 1.5 + 1.3 * spread
            let x0 = max(Int(min(a.x, e.x) - pad) - 1, 0), x1 = min(Int(max(a.x, e.x) + pad) + 1, cols - 1)
            let y0 = max(Int(min(a.y, e.y) - pad / 2) - 1, 0), y1 = min(Int(max(a.y, e.y) + pad / 2) + 1, rows - 1)
            guard x0 <= x1, y0 <= y1 else { continue }
            for y in y0...y1 {
                for x in x0...x1 {
                    let wx = Float(x) + 0.5 - a.x, wy = (Float(y) + 0.5 - a.y) * 2
                    let along = wx * vx + wy * vy
                    if along <= 0 { continue }
                    let tt = along / len2
                    if tt > 1.6 { continue }
                    let px = wx - vx * tt, py = wy - vy * tt
                    let dist = (px * px + py * py).squareRoot()
                    let width = 1.5 + min(tt, 1.3) * spread
                    if dist >= width { continue }
                    let edge = 1 - dist / width
                    let k = edge.squareRoot() * (1 - 0.3 * min(tt, 1)) * smooth(1.6, 1.0, tt) * dark
                    let i = y * cols + x
                    // lit, but not so hard that the bots' orange washes out to white
                    buf.color[i] = buf.color[i] * (1 + 0.7 * k)
                    backdrop[i] += warm * (0.14 * k)
                    // specks drifting in the light
                    if buf.glyph[i] == 0 && hash01(x * 3 + Int(t * 2), y * 5) < 0.22 * k {
                        buf.glyph[i] = ch(".")
                        buf.color[i] = warm * (0.55 * k)
                    }
                }
            }
        }
    }
}

extension Bot: Mover {
    func pushOut(_ p: V3, margin: Float) -> V3? { nil }
}
