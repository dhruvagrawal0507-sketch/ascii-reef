import AppKit
import os

private let stageLog = Logger(subsystem: "com.a0s.AsciiReef", category: "options")

/// A scene as the saver draws it, with the options as they are at the moment.
final class StageView: NSView {
    private let canvas: SurfaceCanvas?
    private var scene: ReefScene?
    private var last: CFTimeInterval = 0
    private var timer: Timer?
    private var rate = 30
    var kind = SceneKind.reef { didSet { if kind != oldValue { scene = nil } } }
    /// Claude Bots, for trying it out in this window only: another hour of the day, or on battery (nil: as the Mac says)
    var pretendHour: Float?, pretendBattery: Bool?
    /// Told the width in pixels of a character at the default size, once it is known and when it changes.
    var onBaseCell: ((Int) -> Void)?
    private var baseCell = 0

    override init(frame: NSRect) {
        canvas = SurfaceCanvas(size: frame.size)
        super.init(frame: frame)
        if let canvas = canvas {
            canvas.autoresizingMask = [.width, .height]
            addSubview(canvas)
        }
    }

    required init?(coder: NSCoder) { nil }

    func restart() { scene = nil }

    private var workshop: Workshop? { scene?.place as? Workshop }

    /// Claude Bots: the hour and the battery as set in this window, from now on.
    func pretend() {
        if pretendHour != nil || pretendBattery != nil || workshop?.hourOverride != nil || workshop?.batteryOverride != nil {
            workshop?.pretend(hour: pretendHour, battery: pretendBattery)
        }
    }

    /// Claude Bots: makes something happen now, or as soon as it can.
    func happen(_ e: Workshop.Event) { workshop?.happen(e) }

    func run() {
        guard timer == nil else { return }
        last = 0
        rate = Settings.fps
        let t = Timer(timeInterval: 1 / Double(rate), repeats: true) { [weak self] _ in self?.frame() }
        // a slider being dragged must not stop the picture
        RunLoop.main.add(t, forMode: .common)
        timer = t
    }

    func stop() {
        timer?.invalidate()
        timer = nil
    }

    private func frame() {
        if Settings.fps != rate {
            stop()
            run()
        }
        guard let canvas = canvas, let resized = canvas.layout(charSize: Settings.charSize) else { return }
        let renderer = canvas.renderer
        if renderer.baseW != baseCell {
            baseCell = renderer.baseW
            onBaseCell?(baseCell)
        }
        let options = Settings.options(for: kind)
        if kind == .bots {
            // the number of bots is settled when the scene is made
            if Settings.bots.count != Workshop.config.count { scene = nil }
            Workshop.config = Settings.bots
        }
        if resized || scene == nil || scene?.cols != renderer.cols || scene?.rows != renderer.rows || scene?.hidden != options.hidden {
            // the same place, with or without what was taken out of it or put back
            let seed = resized || scene?.hidden == options.hidden ? nil : scene?.seed
            scene = ReefScene(cols: renderer.cols, rows: renderer.rows, cellAspect: renderer.cellAspect,
                              seed: seed ?? UInt64.random(in: 1...UInt64.max >> 1), kind: kind, density: renderer.density,
                              scattered: true, hidden: options.hidden)
            pretend()
        }
        guard let scene = scene else { return }
        let now = CACurrentMediaTime()
        let dt = last == 0 ? 1.0 / 30 : now - last
        last = now
        scene.showHUD = Settings.hud && kind != .bots
        scene.fps = canvas.fps
        options.apply(to: scene)
        scene.advance(Float(dt))
        scene.render()
        _ = canvas.show(scene)
    }
}

/// A panel behind a group of controls. A box of the system's lays its content out by frames, and
/// what is in this one is held by constraints all the way in.
final class Card: NSView {
    override init(frame: NSRect) {
        super.init(frame: frame)
        wantsLayer = true
    }

    required init?(coder: NSCoder) { nil }

    override var wantsUpdateLayer: Bool { true }

    override func updateLayer() {
        layer?.cornerRadius = 9
        layer?.backgroundColor = NSColor.labelColor.withAlphaComponent(0.05).cgColor
    }
}

/// Its top is where it begins: what scrolls in it starts at its first line.
final class FlippedView: NSView {
    override var isFlipped: Bool { true }
}

/// A slider, what it is set to, and arrows to set it a step at a time.
final class Knob: NSObject {
    let row: NSStackView
    private let slider: NSSlider
    private let stepper = NSStepper()
    private let shown = NSTextField(labelWithString: "")
    private var step: Double
    private let format: (Float) -> String
    var onChange: (() -> Void)?

    /// `under`: it belongs to the knob above it, and is set in a little behind a turned arrow.
    init(_ title: String, _ range: ClosedRange<Double>, step: Double, under: Bool = false, format: @escaping (Float) -> String) {
        self.step = step
        self.format = format
        slider = NSSlider(value: 0, minValue: range.lowerBound, maxValue: range.upperBound, target: nil, action: nil)
        let label = NSTextField(labelWithString: title)
        var lead: NSView = label
        if under {
            let arrow = NSImageView()
            arrow.image = NSImage(systemSymbolName: "arrow.turn.down.right", accessibilityDescription: nil)
            arrow.symbolConfiguration = NSImage.SymbolConfiguration(pointSize: 10, weight: .regular)
            arrow.contentTintColor = .secondaryLabelColor
            label.textColor = .secondaryLabelColor
            label.font = .systemFont(ofSize: NSFont.smallSystemFontSize)
            let both = NSStackView(views: [arrow, label])
            both.orientation = .horizontal
            both.spacing = 4
            both.edgeInsets = NSEdgeInsets(top: 0, left: 12, bottom: 0, right: 0)
            lead = both
            slider.controlSize = .small
            stepper.controlSize = .small
        }
        lead.widthAnchor.constraint(equalToConstant: StageControls.labelWidth).isActive = true
        shown.font = .monospacedDigitSystemFont(ofSize: NSFont.smallSystemFontSize, weight: .regular)
        shown.alignment = .right
        shown.widthAnchor.constraint(equalToConstant: 62).isActive = true
        row = NSStackView(views: [lead, slider, shown, stepper])
        row.orientation = .horizontal
        row.spacing = 8
        super.init()
        slider.isContinuous = true
        slider.target = self
        slider.action = #selector(slid)
        stepper.minValue = range.lowerBound
        stepper.maxValue = range.upperBound
        stepper.increment = step
        stepper.valueWraps = false
        stepper.autorepeat = true
        stepper.target = self
        stepper.action = #selector(stepped)
    }

    var value: Float {
        get { Float((slider.doubleValue / step).rounded() * step) }
        set {
            slider.doubleValue = Double(newValue)
            stepper.doubleValue = Double(newValue)
            shown.stringValue = format(value)
        }
    }

    /// Another range and another step for the slider and the arrows; what it is set to stays.
    func set(range: ClosedRange<Double>, step: Double) {
        let now = slider.doubleValue
        self.step = step
        slider.minValue = range.lowerBound
        slider.maxValue = range.upperBound
        stepper.minValue = range.lowerBound
        stepper.maxValue = range.upperBound
        stepper.increment = step
        slider.doubleValue = now
        stepper.doubleValue = now
    }

    var isEnabled: Bool {
        get { slider.isEnabled }
        set { slider.isEnabled = newValue; stepper.isEnabled = newValue }
    }

    @objc private func slid() { value = value; onChange?() }
    @objc private func stepped() { value = Float(stepper.doubleValue); value = value; onChange?() }
}

/// The options in a column: what holds for the saver as a whole, then what
/// the scene on show has of its own. Every change is saved as it is made.
final class StageControls: NSObject {
    static let labelWidth: CGFloat = 92
    static let width: CGFloat = 340

    let view = NSView(frame: NSRect(x: 0, y: 0, width: StageControls.width, height: 100))
    /// as short as the column can be, the options of the scene scrolling, and as tall as it is with all of them in view
    private(set) var minHeight: CGFloat = 0
    private(set) var fullHeight: CGFloat = 0
    private let stage: StageView
    private var holdsMusic = false
    var onChange: (() -> Void)?
    var onDone: (() -> Void)?
    var onZoom: (() -> Void)?

    private let musicBox = NSButton(checkboxWithTitle: "Play ambient music", target: nil, action: nil)
    private let volume = Knob("Volume", 0...1, step: 0.01) { String(format: "%.0f%%", $0 * 100) }
    private let hudBox = NSButton(checkboxWithTitle: "Show the status line", target: nil, action: nil)
    private let charSize = Knob("Character size", Double(Settings.charSizes.lowerBound)...Double(Settings.charSizes.upperBound),
                                step: 0.05) { String(format: "%.0f%%", $0 * 100) }
    private let rateMenu = NSPopUpButton(frame: .zero, pullsDown: false)
    private let sceneMenu = NSPopUpButton(frame: .zero, pullsDown: false)
    private let shownTabs = NSSegmentedControl(labels: ["Reef", "Aquarium", "Kelp"], trackingMode: .selectOne, target: nil, action: nil)
    private let fishBox = NSButton(checkboxWithTitle: "Fish", target: nil, action: nil)
    private let countMenu = NSPopUpButton(frame: .zero, pullsDown: false)
    /// how far those of a kind are from one another in what the knob above it sets
    private static func spreadKnob(_ format: String = "±%.1f%%", times: Float = 100) -> Knob {
        Knob("Spread", 0...0.5, step: 0.001, under: true) { String(format: format, $0 * times) }
    }
    private let lowest = Knob("Fish's lowest", 0...1, step: 0.01) { String(format: "%.2f", $0) }
    private let lowestSpread = StageControls.spreadKnob("±%.2f", times: 1)
    private let fishSize = Knob("Fish size", -0.95...2, step: 0.001) { String(format: "%+.1f%%", $0 * 100) }
    private let spread = StageControls.spreadKnob()
    private let crabBox = NSButton(checkboxWithTitle: "Crab", target: nil, action: nil)
    private let crabMenu = NSPopUpButton(frame: .zero, pullsDown: false)
    private let legsMenu = NSPopUpButton(frame: .zero, pullsDown: false)
    private let crabSize = Knob("Crab size", -0.95...2, step: 0.001) { String(format: "%+.1f%%", $0 * 100) }
    private let crabSpread = StageControls.spreadKnob()
    private let jellyBox = NSButton(checkboxWithTitle: "Jellyfish", target: nil, action: nil)
    private let jellyMenu = NSPopUpButton(frame: .zero, pullsDown: false)
    private let jellySize = Knob("Jellyfish size", -0.95...2, step: 0.001) { String(format: "%+.1f%%", $0 * 100) }
    private let jellySpread = StageControls.spreadKnob()
    private let tentacles = Knob("Tentacles", -0.9...3, step: 0.01) { String(format: "%+.0f%%", $0 * 100) }
    private let tentaclesSpread = StageControls.spreadKnob()
    private let mouthArms = Knob("Mouth arms", -0.9...2, step: 0.01) { String(format: "%+.0f%%", $0 * 100) }
    private let armsSpread = StageControls.spreadKnob()
    private let weight = Knob("Weight", -0.8...1, step: 0.05) { String(format: "%+.0f%%", $0 * 100) }
    private let weightSpread = StageControls.spreadKnob()
    // Claude Bots has options of its own in place of those of the scenes
    private let botCountMenu = NSPopUpButton(frame: .zero, pullsDown: false)
    private let screenBox = NSButton(checkboxWithTitle: "Clock screen", target: nil, action: nil)
    private let readoutsBox = NSButton(checkboxWithTitle: "Readouts over the time", target: nil, action: nil)
    private let graphBox = NSButton(checkboxWithTitle: "Timeline under the time", target: nil, action: nil)
    private let swayBox = NSButton(checkboxWithTitle: "Sways in the water", target: nil, action: nil)
    private let sparkClockBox = NSButton(checkboxWithTitle: "Spark rolls over to check the time", target: nil, action: nil)
    private let timeMenu = NSPopUpButton(frame: .zero, pullsDown: false)
    private let batteryBox = NSButton(checkboxWithTitle: "On battery", target: nil, action: nil)
    private static let hours: [(String, Float?)] = [("As on this Mac", nil), ("Morning, 8 AM", 8), ("Afternoon, 3 PM", 15),
                                                     ("Evening, 7 PM", 19), ("Night, 12:30 AM", 0.5)]
    private static let events: [(String, Workshop.Event)] = [("Fish", .fish), ("Idea", .idea), ("Spark glow", .glow),
                                                             ("Check the time", .checkTime), ("Bubble chase", .chase), ("Pearl", .clam),
                                                             ("Bottle", .bottle), ("Kelp", .kelp), ("Wave", .wave)]
    private var botControls: [NSControl] { [botCountMenu, screenBox, readoutsBox, graphBox, swayBox, sparkClockBox, timeMenu, batteryBox] }
    /// what stands or grows in the scene, each shown or left out; only those of the scene on show are in view
    private let scenery: [(Scenery, NSButton)] = Scenery.allCases.map { ($0, NSButton(checkboxWithTitle: $0.title, target: nil, action: nil)) }
    /// each knob with a spread of its own under it
    private var pairs: [(Knob, Knob)] {
        [(lowest, lowestSpread), (fishSize, spread), (crabSize, crabSpread), (jellySize, jellySpread),
         (tentacles, tentaclesSpread), (mouthArms, armsSpread), (weight, weightSpread)]
    }

    init(stage: StageView) {
        self.stage = stage
        super.init()

        rateMenu.addItems(withTitles: Settings.rates.map { "\($0) fps" })
        rateMenu.toolTip = "How many times a second the picture is drawn. At 60 everything moves more smoothly, "
            + "for twice the work."
        sceneMenu.addItems(withTitles: ["Reef", "Aquarium", "Kelp forest", "Random"])
        sceneMenu.toolTip = "What the screen saver shows: the reef with the anemone, the aquarium, "
            + "the kelp forest with its jellyfish, or one of the three picked each time it starts."
        shownTabs.toolTip = "The scene shown here, and the one the options below belong to."
        legsMenu.addItems(withTitles: ["Outlined", "Strokes"])
        legsMenu.toolTip = "How the crab's legs are drawn: with an outline and a filling, like its claws, "
            + "or as strokes that run along them."
        countMenu.addItems(withTitles: (1...5).map(String.init))
        botCountMenu.addItems(withTitles: ["Random, 1 to 4"] + (1...4).map(String.init))
        timeMenu.addItems(withTitles: StageControls.hours.map(\.0))
        timeMenu.toolTip = "Only in this window, to see the scene at another time of day. The screen saver keeps the Mac's time."
        batteryBox.toolTip = "Only in this window: one bot goes off to tend the sea grass, as on battery."
        jellyMenu.addItems(withTitles: (1...5).map(String.init))
        crabMenu.addItems(withTitles: (1...5).map(String.init))
        for (_, under) in pairs {
            under.row.toolTip = "With more than one: how far they are from one another in this, either way. "
                + "The first stays as set above; no two things are spread the same way round."
        }
        mouthArms.row.toolTip = "How large the four frilled arms that hang from the middle of a jellyfish are."
        tentacles.row.toolTip = "How long the tentacles round the edge of a jellyfish's bell are, next to a moon jellyfish's own short ones."
        weight.row.toolTip = "How much heavier than the water a jellyfish is. A lighter one hangs in the water between "
            + "beats and swims gently; a heavier one sinks sooner and has to beat harder and more often."
        lowest.row.toolTip = "How far down the fish swims, as a share of its highest level: "
            + "0.00 lets it go all the way down, 1.00 keeps it at the top."
        for (_, box) in scenery {
            box.toolTip = "Shown in the scene, or left out of it. The scene starts over when this changes."
        }
        for c in [musicBox, hudBox, rateMenu, sceneMenu, shownTabs, fishBox, countMenu, crabBox, crabMenu, legsMenu, jellyBox, jellyMenu]
                + scenery.map(\.1) + botControls as [NSControl] {
            c.target = self
            c.action = #selector(changed)
        }
        charSize.row.toolTip = "The size of the characters. Smaller characters draw the scene "
            + "on a finer grid, with more columns and rows, and take more work; larger ones a coarser grid. "
            + "Each step is one pixel of a character's width."
        for k in [volume] + pairs.flatMap({ [$0.0, $0.1] }) {
            k.onChange = { [weak self] in self?.changed(nil) }
        }
        charSize.onChange = { [weak self] in
            guard let self = self else { return }
            Settings.charSize = self.charSize.value
            self.onChange?()
        }
        // characters are a whole number of pixels wide: the slider stops at each width there is, from 2 pixels
        // to twice the default, and nowhere between, so every stop is another grid and 100% is one of them
        stage.onBaseCell = { [weak self] px in
            let all = Settings.charSizes
            self?.charSize.set(range: max(2 / Double(px), Double(all.lowerBound))...Double(all.upperBound), step: 1 / Double(px))
        }

        func row(_ title: String, _ control: NSView) -> NSStackView {
            let l = NSTextField(labelWithString: title)
            l.widthAnchor.constraint(equalToConstant: StageControls.labelWidth).isActive = true
            let r = NSStackView(views: [l, control])
            r.orientation = .horizontal
            r.spacing = 8
            return r
        }
        func column(_ views: [NSView], spacing: CGFloat) -> NSStackView {
            let s = NSStackView(views: views)
            s.orientation = .vertical
            s.alignment = .leading
            s.spacing = spacing
            return s
        }
        func line() -> NSView {
            let b = NSBox()
            b.boxType = .separator
            return b
        }
        func button(_ title: String, _ action: Selector) -> NSButton {
            let b = NSButton(title: title, target: self, action: action)
            b.bezelStyle = .rounded
            return b
        }
        #if CLAUDE_BOTS
        let heading = NSTextField(labelWithString: "Claude Bots")
        #else
        let heading = NSTextField(labelWithString: "ASCII Reef")
        #endif
        heading.font = .boldSystemFont(ofSize: 14)
        let rateRow = row("Frame rate", rateMenu)
        let sceneRow = row("Screen saver", sceneMenu)
        let shownRow = row("Shown here", shownTabs)
        // a creature and how many of it, on one line
        func head(_ box: NSButton, _ menu: NSPopUpButton) -> NSStackView {
            let r = NSStackView(views: [box, NSView(), NSTextField(labelWithString: "How many"), menu])
            r.orientation = .horizontal
            r.spacing = 8
            return r
        }
        let legsRow = row("Crab's legs", legsMenu)
        let done = button("Done", #selector(finish))
        done.keyEquivalent = "\r"
        let zoom = button("Zoom", #selector(zoom))
        zoom.toolTip = "Fills the screen with this window, or puts it back as it was."
        let buttons = NSStackView(views: [button("Start over", #selector(restart)), zoom, NSView(), done])
        buttons.orientation = .horizontal

        // What the scene on show has of its own; it changes when the scene does. Every creature: whether
        // and how many, then each thing that can be set about it with its spread under it.
        let inner = column([head(fishBox, countMenu), lowest.row, lowestSpread.row, fishSize.row, spread.row, line(),
                            head(jellyBox, jellyMenu), jellySize.row, jellySpread.row, tentacles.row, tentaclesSpread.row,
                            mouthArms.row, armsSpread.row, weight.row, weightSpread.row, line(),
                            head(crabBox, crabMenu), legsRow, crabSize.row, crabSpread.row, line(),
                            button("Sizes to 0%", #selector(resetSizes)), line(), NSTextField(labelWithString: "Scenery")]
                            + scenery.map(\.1),
                           spacing: 7)
        for (over, _) in pairs { inner.setCustomSpacing(3, after: over.row) }
        inner.translatesAutoresizingMaskIntoConstraints = false
        // on a low screen there is not room for all of it: it scrolls
        let page = FlippedView()
        page.translatesAutoresizingMaskIntoConstraints = false
        page.addSubview(inner)
        let scroll = NSScrollView()
        scroll.translatesAutoresizingMaskIntoConstraints = false
        scroll.drawsBackground = false
        scroll.borderType = .noBorder
        scroll.hasVerticalScroller = true
        scroll.autohidesScrollers = true
        scroll.documentView = page
        let sceneBox = Card()
        sceneBox.addSubview(scroll)
        let least: CGFloat = 200
        do {
            let host = sceneBox
            let whole = scroll.heightAnchor.constraint(equalTo: page.heightAnchor)
            whole.priority = .defaultLow
            NSLayoutConstraint.activate([
                inner.leadingAnchor.constraint(equalTo: page.leadingAnchor),
                inner.trailingAnchor.constraint(equalTo: page.trailingAnchor),
                inner.topAnchor.constraint(equalTo: page.topAnchor),
                inner.bottomAnchor.constraint(equalTo: page.bottomAnchor),
                page.leadingAnchor.constraint(equalTo: scroll.contentView.leadingAnchor),
                page.trailingAnchor.constraint(equalTo: scroll.contentView.trailingAnchor),
                page.topAnchor.constraint(equalTo: scroll.contentView.topAnchor),
                scroll.leadingAnchor.constraint(equalTo: host.leadingAnchor, constant: 10),
                scroll.trailingAnchor.constraint(equalTo: host.trailingAnchor, constant: -10),
                scroll.topAnchor.constraint(equalTo: host.topAnchor, constant: 10),
                scroll.bottomAnchor.constraint(equalTo: host.bottomAnchor, constant: -10),
                scroll.heightAnchor.constraint(greaterThanOrEqualToConstant: least),
                whole,
            ])
        }

        #if CLAUDE_BOTS
        // its own options in a card: how many bots, the clock screen, the time of day here, and what to see happen now
        let indented = column([readoutsBox, graphBox, swayBox], spacing: 6)
        indented.edgeInsets = NSEdgeInsets(top: 0, left: 18, bottom: 0, right: 0)
        let note = NSTextField(labelWithString: "Only in this window:")
        note.textColor = .secondaryLabelColor
        let now = NSTextField(labelWithString: "Make it happen now:")
        now.textColor = .secondaryLabelColor
        let happenings = StageControls.events.enumerated().map { k, e -> NSButton in
            let b = button(e.0, #selector(happen(_:)))
            b.tag = k
            b.controlSize = .small
            return b
        }
        let grid = column(stride(from: 0, to: happenings.count, by: 3).map { k -> NSView in
            let r = NSStackView(views: Array(happenings[k..<min(k + 3, happenings.count)]))
            r.orientation = .horizontal
            r.spacing = 4
            return r
        }, spacing: 4)
        let botsColumn = column([row("Bots", botCountMenu), line(), screenBox, indented, sparkClockBox, line(),
                                 note, row("Time of day", timeMenu), batteryBox, line(), now, grid], spacing: 8)
        botsColumn.translatesAutoresizingMaskIntoConstraints = false
        let botsBox = Card()
        botsBox.addSubview(botsColumn)
        NSLayoutConstraint.activate([
            botsColumn.leadingAnchor.constraint(equalTo: botsBox.leadingAnchor, constant: 10),
            botsColumn.trailingAnchor.constraint(equalTo: botsBox.trailingAnchor, constant: -10),
            botsColumn.topAnchor.constraint(equalTo: botsBox.topAnchor, constant: 10),
            botsColumn.bottomAnchor.constraint(equalTo: botsBox.bottomAnchor, constant: -10),
        ])
        for r in botsColumn.arrangedSubviews where r is NSBox || r is NSStackView && r !== indented && r !== grid {
            r.widthAnchor.constraint(equalTo: botsColumn.widthAnchor).isActive = true
        }
        let stack = column([heading, musicBox, volume.row, charSize.row, rateRow, line(), botsBox, buttons], spacing: 10)
        #else
        let stack = column([heading, musicBox, volume.row, hudBox, charSize.row, rateRow, sceneRow, line(), shownRow, sceneBox, buttons],
                           spacing: 10)
        stack.setCustomSpacing(6, after: shownRow)
        #endif
        stack.edgeInsets = NSEdgeInsets(top: 14, left: 16, bottom: 14, right: 16)
        stack.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(stack)
        NSLayoutConstraint.activate([
            stack.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            stack.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            stack.topAnchor.constraint(equalTo: view.topAnchor),
            stack.bottomAnchor.constraint(lessThanOrEqualTo: view.bottomAnchor),
        ])
        for r in stack.arrangedSubviews where r is NSStackView || r is NSBox || r is Card {
            r.widthAnchor.constraint(equalTo: stack.widthAnchor, constant: -32).isActive = true
        }
        for r in inner.arrangedSubviews where r is NSStackView || r is NSBox {
            r.widthAnchor.constraint(equalTo: inner.widthAnchor).isActive = true
        }
        // as tall as the scene with the most of them needs
        for (thing, box) in scenery { box.isHidden = thing.scene != .aquarium }
        let held = scroll.heightAnchor.constraint(equalToConstant: least)
        held.isActive = true
        minHeight = stack.fittingSize.height
        held.isActive = false
        fullHeight = minHeight - least + inner.fittingSize.height
        #if CLAUDE_BOTS
        // nothing scrolls in its card
        fullHeight = minHeight
        #endif
    }

    #if CLAUDE_BOTS
    private var kind: SceneKind { .bots }
    #else
    private var kind: SceneKind { [.reef, .aquarium, .forest][min(max(shownTabs.selectedSegment, 0), 2)] }
    #endif

    /// What the controls show, from what is saved. The scene on show is the
    /// one the saver is set to, and stays as it is when that is "Random".
    func load() {
        musicBox.state = Settings.music ? .on : .off
        volume.value = Settings.volume
        hudBox.state = Settings.hud ? .on : .off
        charSize.value = Settings.charSize
        rateMenu.selectItem(at: Settings.rates.firstIndex(of: Settings.fps) ?? 0)
        let choice = Settings.scene
        sceneMenu.selectItem(at: SceneChoice.allCases.firstIndex(of: choice) ?? 3)
        if choice != .random || shownTabs.selectedSegment < 0 {
            shownTabs.selectedSegment = choice == .aquarium ? 1 : (choice == .forest ? 2 : 0)
        }
        let b = Settings.bots
        botCountMenu.selectItem(at: b.count)
        screenBox.state = b.screen ? .on : .off
        readoutsBox.state = b.readouts ? .on : .off
        graphBox.state = b.graph ? .on : .off
        swayBox.state = b.sway ? .on : .off
        sparkClockBox.state = b.sparkClock ? .on : .off
        timeMenu.selectItem(at: StageControls.hours.firstIndex { $0.1 == stage.pretendHour } ?? 0)
        batteryBox.state = stage.pretendBattery == true ? .on : .off
        loadScene()
    }

    private func loadScene() {
        let o = Settings.options(for: kind)
        stage.kind = kind
        fishBox.state = o.fish ? .on : .off
        crabBox.state = o.crab ? .on : .off
        countMenu.selectItem(at: o.fishCount - 1)
        crabMenu.selectItem(at: o.crabCount - 1)
        legsMenu.selectItem(at: o.outline ? 0 : 1)
        lowest.value = o.lowest
        lowestSpread.value = o.lowestSpread
        fishSize.value = o.fishSize
        spread.value = o.fishSpread
        crabSize.value = o.crabSize
        crabSpread.value = o.crabSpread
        tentaclesSpread.value = o.tentaclesSpread
        armsSpread.value = o.armsSpread
        weightSpread.value = o.weightSpread
        jellyBox.state = o.jelly ? .on : .off
        jellyMenu.selectItem(at: o.jellyCount - 1)
        jellySize.value = o.jellySize
        jellySpread.value = o.jellySpread
        tentacles.value = o.tentacles
        mouthArms.value = o.arms
        weight.value = o.weight
        for (thing, box) in scenery {
            box.isHidden = thing.scene != kind
            box.state = o.hidden.contains(thing) ? .off : .on
        }
        enable()
    }

    private func enable() {
        let o = Settings.options(for: kind)
        volume.isEnabled = Settings.music
        for k in [lowest, fishSize] { k.isEnabled = o.fish }
        countMenu.isEnabled = o.fish
        for k in [lowestSpread, spread] { k.isEnabled = o.fish && o.fishCount > 1 }
        // no floor in the kelp forest, so no crab
        let crab = o.crab && kind != .forest
        crabBox.isEnabled = kind != .forest
        crabSize.isEnabled = crab
        crabMenu.isEnabled = crab
        legsMenu.isEnabled = crab
        crabSpread.isEnabled = crab && o.crabCount > 1
        for k in [jellySize, tentacles, mouthArms, weight] { k.isEnabled = o.jelly }
        jellyMenu.isEnabled = o.jelly
        for k in [jellySpread, tentaclesSpread, armsSpread, weightSpread] { k.isEnabled = o.jelly && o.jellyCount > 1 }
        for b in [readoutsBox, graphBox, swayBox, sparkClockBox] { b.isEnabled = screenBox.state == .on }
    }

    @objc private func changed(_ sender: NSControl?) {
        if let sender = sender, botControls.contains(where: { $0 === sender }) {
            var b = Workshop.Config()
            b.count = max(botCountMenu.indexOfSelectedItem, 0)
            b.screen = screenBox.state == .on
            b.readouts = readoutsBox.state == .on
            b.graph = graphBox.state == .on
            b.sway = swayBox.state == .on
            b.sparkClock = sparkClockBox.state == .on
            Settings.bots = b
            enable()
            if sender === timeMenu || sender === batteryBox {
                stage.pretendHour = StageControls.hours[max(timeMenu.indexOfSelectedItem, 0)].1
                stage.pretendBattery = batteryBox.state == .on ? true : nil
                stage.pretend()
            }
            onChange?()
            return
        }
        if sender === sceneMenu {
            Settings.scene = SceneChoice.allCases[max(sceneMenu.indexOfSelectedItem, 0)]
            load()
        } else if sender === shownTabs {
            loadScene()
        } else {
            Settings.music = musicBox.state == .on
            Settings.volume = volume.value
            Settings.hud = hudBox.state == .on
            Settings.fps = Settings.rates[max(rateMenu.indexOfSelectedItem, 0)]
            var o = Settings.options(for: kind)
            o.fish = fishBox.state == .on
            o.crab = crabBox.state == .on
            o.outline = legsMenu.indexOfSelectedItem == 0
            o.fishCount = countMenu.indexOfSelectedItem + 1
            o.crabCount = crabMenu.indexOfSelectedItem + 1
            o.lowest = lowest.value
            o.lowestSpread = lowestSpread.value
            o.fishSize = fishSize.value
            o.fishSpread = spread.value
            o.crabSize = crabSize.value
            o.crabSpread = crabSpread.value
            o.tentaclesSpread = tentaclesSpread.value
            o.armsSpread = armsSpread.value
            o.weightSpread = weightSpread.value
            o.jelly = jellyBox.state == .on
            o.jellyCount = jellyMenu.indexOfSelectedItem + 1
            o.jellySize = jellySize.value
            o.jellySpread = jellySpread.value
            o.tentacles = tentacles.value
            o.arms = mouthArms.value
            o.weight = weight.value
            o.hidden = Set(scenery.filter { $0.0.scene == kind && $0.1.state == .off }.map(\.0))
            Settings.set(o, for: kind)
            enable()
            sound(on: true)
        }
        onChange?()
    }

    @objc private func resetSizes() {
        var o = Settings.options(for: kind)
        o.fishSize = 0
        o.crabSize = 0
        o.fishSpread = 0
        o.jellySize = 0
        o.jellySpread = 0
        o.tentacles = 0
        o.arms = 0
        o.weight = 0
        o.lowestSpread = 0
        o.crabSpread = 0
        o.tentaclesSpread = 0
        o.armsSpread = 0
        o.weightSpread = 0
        Settings.set(o, for: kind)
        loadScene()
        onChange?()
    }

    @objc private func restart() { stage.restart() }

    @objc private func happen(_ sender: NSButton) { stage.happen(StageControls.events[sender.tag].1) }

    @objc private func finish() { onDone?() }

    @objc private func zoom() { onZoom?() }

    /// The music plays while the window is open, so the volume can be set by ear.
    func sound(on: Bool) {
        let wanted = on && Settings.music
        if wanted && !holdsMusic {
            holdsMusic = true
            Music.shared.acquire(volume: Settings.volume)
        } else if !wanted && holdsMusic {
            holdsMusic = false
            Music.shared.release()
        } else if wanted {
            Music.shared.setVolume(Settings.volume)
        }
    }
}

/// What "Options…" opens: a window with a scene running in it and the options
/// beside it. It can be resized and zoomed, and what is changed shows at once.
final class Stage: NSObject, NSWindowDelegate {
    /// What the host gets to begin as a sheet. It is never seen: the options
    /// are too large for a sheet, and on macOS 26, once the Screen Saver
    /// sheet of System Settings has been opened a second time, a sheet the
    /// host begins never reaches the screen and blocks "Options…" for as long
    /// as it is not ended.
    private let sheet = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1, height: 1), styleMask: [.titled],
                                 backing: .buffered, defer: true)
    private let panel: NSPanel
    private let view: StageView
    private let controls: StageControls
    private var watch: Timer?
    private var asked = 0
    private var unzoomed: NSRect?
    /// The windows of System Settings as they were when "Options…" was
    /// pressed: later the list has windows of ours in it as well.
    private var under: [(id: Int, frame: NSRect)] = []
    var onChange: (() -> Void)? {
        get { controls.onChange }
        set { controls.onChange = newValue }
    }

    override init() {
        let side = StageControls.width
        view = StageView(frame: NSRect(x: 0, y: 0, width: 1180, height: 740))
        view.autoresizingMask = [.width, .height]
        controls = StageControls(stage: view)
        let rect = NSRect(x: 0, y: 0, width: 1180 + side, height: max(740, controls.fullHeight))
        view.frame = NSRect(x: 0, y: 0, width: rect.width - side, height: rect.height)
        controls.view.frame = NSRect(x: rect.width - side, y: 0, width: side, height: rect.height)
        controls.view.autoresizingMask = [.minXMargin, .height]
        let content = NSView(frame: rect)
        content.addSubview(view)
        content.addSubview(controls.view)

        // the host process is not the active application, and must not become it
        panel = NSPanel(contentRect: rect, styleMask: [.titled, .closable, .resizable, .nonactivatingPanel],
                        backing: .buffered, defer: false)
        #if CLAUDE_BOTS
        panel.title = "Claude Bots"
        #else
        panel.title = "ASCII Reef"
        #endif
        panel.isReleasedWhenClosed = false
        panel.hidesOnDeactivate = false
        panel.contentMinSize = NSSize(width: side + 480, height: max(controls.minHeight, 520))
        panel.contentView = content
        super.init()
        panel.delegate = self
        controls.onDone = { [weak self] in self?.close() }
        controls.onZoom = { [weak self] in self?.zoom() }

        sheet.isReleasedWhenClosed = false
        sheet.alphaValue = 0
        sheet.hasShadow = false
        sheet.ignoresMouseEvents = true
    }

    /// Returns the window to hand to the host and opens the options once
    /// the host is done with it.
    func prepare() -> NSWindow {
        asked += 1
        if !panel.isVisible { under = Stage.settingsWindows() }
        endSheet(tries: 12, asked: asked)
        return sheet
    }

    /// The panel is shown through System Settings: to the system it is one
    /// of that application's windows, at no level of ours, and it cannot be
    /// brought forward once it is on screen. So it waits until the host has
    /// begun the sheet and the sheet has been ended, or until it is plain
    /// that no sheet is coming: shown earlier, it ends up under the windows
    /// of System Settings.
    private func endSheet(tries: Int, asked: Int) {
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) { [weak self] in
            guard let self = self, asked == self.asked else { return }
            if let parent = self.sheet.sheetParent {
                parent.endSheet(self.sheet)
                self.sheet.orderOut(nil)
            } else if tries > 0 {
                return self.endSheet(tries: tries - 1, asked: asked)
            }
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) { [weak self] in
                guard let self = self, asked == self.asked else { return }
                self.open()
            }
        }
    }

    private func open() {
        controls.load()
        if !panel.isVisible {
            let screen = NSScreen.screens.first { s in under.first.map { s.frame.contains(NSPoint(x: $0.frame.midX, y: $0.frame.midY)) } ?? false }
                ?? NSScreen.screens.first { $0.frame.contains(NSEvent.mouseLocation) } ?? NSScreen.main
            if let area = screen?.visibleFrame {
                var frame = panel.frame
                frame.size.width = min(frame.width, area.width - 40)
                frame.size.height = min(frame.height, area.height - 40)
                frame.origin = NSPoint(x: area.midX - frame.width / 2, y: area.midY - frame.height / 2)
                panel.setFrame(frame, display: true)
            }
            // nothing tells the saver that the Screen Saver sheet of System
            // Settings, or its main window, has been closed
            let ids = under.map(\.id)
            watch?.invalidate()
            watch = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
                let now = Set(Stage.settingsWindows().map(\.id))
                if !ids.allSatisfy(now.contains) { self?.close() }
            }
        }
        panel.orderFrontRegardless()
        panel.makeKey()
        view.run()
        controls.sound(on: true)
        stageLog.info("options shown")
    }

    func close() {
        panel.close()
    }

    /// The zoom button of the title bar is switched off in a host that is
    /// not an application of its own, which is what System Settings uses.
    private func zoom() {
        guard let area = panel.screen?.visibleFrame else { return }
        if let frame = unzoomed {
            unzoomed = nil
            panel.setFrame(frame, display: true, animate: true)
        } else {
            unzoomed = panel.frame
            panel.setFrame(area, display: true, animate: true)
        }
    }

    func windowWillClose(_ notification: Notification) {
        watch?.invalidate()
        watch = nil
        view.stop()
        controls.sound(on: false)
    }

    /// The windows of System Settings on screen, front to back, in Cocoa coordinates.
    private static func settingsWindows() -> [(id: Int, frame: NSRect)] {
        let all = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] ?? []
        let top = NSScreen.screens.first?.frame.maxY ?? 0
        let pids = NSRunningApplication.runningApplications(withBundleIdentifier: "com.apple.systempreferences")
            .map { Int($0.processIdentifier) }
        return all.compactMap { w in
            guard let pid = w[kCGWindowOwnerPID as String] as? Int, pids.contains(pid),
                  (w[kCGWindowLayer as String] as? Int) == 0,
                  let id = w[kCGWindowNumber as String] as? Int,
                  let bounds = w[kCGWindowBounds as String] as? NSDictionary,
                  let r = CGRect(dictionaryRepresentation: bounds) else { return nil }
            return (id, NSRect(x: r.minX, y: top - r.maxY, width: r.width, height: r.height))
        }
    }
}
