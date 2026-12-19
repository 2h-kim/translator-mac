// Stage-1 spike: menu bar app + caption overlay + engine over stdio pipes.
// Checks three things: (1) overlay hidden from screen capture, (2) reading a chosen
// input device (BlackHole or microphone), (3) app <-> Python engine communication.
import AppKit
import AVFoundation
import CoreAudio

// MARK: - Paths and arguments

let args = CommandLine.arguments
func argValue(_ name: String) -> String? {
    guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
    return args[i + 1]
}
let appDir = Bundle.main.bundleURL.deletingLastPathComponent().deletingLastPathComponent() // .../app
let env = ProcessInfo.processInfo.environment
let pythonPath = env["CAPTION_PYTHON"] ?? appDir.deletingLastPathComponent().appendingPathComponent(".venv/bin/python").path
let enginePath = env["CAPTION_ENGINE"] ?? appDir.appendingPathComponent("engine/engine.py").path
let logURL = appDir.appendingPathComponent("build/spike.log")

func log(_ s: String) {
    let line = "\(Date().timeIntervalSince1970) \(s)\n"
    if let h = try? FileHandle(forWritingTo: logURL) {
        h.seekToEndOfFile(); h.write(line.data(using: .utf8)!); try? h.close()
    } else {
        try? line.data(using: .utf8)!.write(to: logURL)
    }
}

// MARK: - Input devices (CoreAudio)

struct InputDevice { let id: AudioDeviceID; let name: String }

func inputDevices() -> [InputDevice] {
    var addr = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDevices,
                                          mScope: kAudioObjectPropertyScopeGlobal,
                                          mElement: kAudioObjectPropertyElementMain)
    var size: UInt32 = 0
    AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size)
    var ids = [AudioDeviceID](repeating: 0, count: Int(size) / MemoryLayout<AudioDeviceID>.size)
    AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &ids)
    return ids.compactMap { id in
        var inAddr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreams,
                                                mScope: kAudioDevicePropertyScopeInput,
                                                mElement: kAudioObjectPropertyElementMain)
        var s: UInt32 = 0
        AudioObjectGetPropertyDataSize(id, &inAddr, 0, nil, &s)
        guard s > 0 else { return nil }                       // no input streams
        var nameAddr = AudioObjectPropertyAddress(mSelector: kAudioObjectPropertyName,
                                                  mScope: kAudioObjectPropertyScopeGlobal,
                                                  mElement: kAudioObjectPropertyElementMain)
        var name: Unmanaged<CFString>?
        var ns = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        AudioObjectGetPropertyData(id, &nameAddr, 0, nil, &ns, &name)
        return InputDevice(id: id, name: (name?.takeRetainedValue() as String?) ?? "?")
    }
}

// MARK: - Engine process

final class Engine {
    private let proc = Process()
    private let inPipe = Pipe(), outPipe = Pipe()
    private var pending = Data()
    var onEvent: (([String: Any]) -> Void)?

    func start() throws {
        proc.executableURL = URL(fileURLWithPath: pythonPath)
        proc.arguments = [enginePath]
        proc.standardInput = inPipe
        proc.standardOutput = outPipe
        proc.standardError = FileHandle(forWritingAtPath: "/dev/null")
        outPipe.fileHandleForReading.readabilityHandler = { [weak self] h in
            guard let self else { return }
            self.pending.append(h.availableData)
            while let nl = self.pending.firstIndex(of: 0x0A) {
                let line = self.pending.subdata(in: self.pending.startIndex..<nl)
                self.pending.removeSubrange(self.pending.startIndex...nl)
                if let obj = try? JSONSerialization.jsonObject(with: line) as? [String: Any] {
                    DispatchQueue.main.async { self.onEvent?(obj) }
                }
            }
        }
        try proc.run()
    }

    private let writeLock = NSLock()

    /// 16 kHz mono float32 samples. stream 0 = system audio, 1 = microphone.
    func send(_ samples: UnsafePointer<Float>, count: Int, stream: UInt8 = 0) {
        var data = Data([stream])
        var n = UInt32(count * MemoryLayout<Float>.size).littleEndian
        withUnsafeBytes(of: &n) { data.append(contentsOf: $0) }
        data.append(Data(bytes: samples, count: count * MemoryLayout<Float>.size))
        writeLock.lock(); defer { writeLock.unlock() }
        try? inPipe.fileHandleForWriting.write(contentsOf: data)
    }

    func stop() {
        try? inPipe.fileHandleForWriting.close()
        proc.terminate()
    }
}

// MARK: - Audio capture

final class Capture {
    private let engine = AVAudioEngine()
    private let outFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false)!
    var sink: ((UnsafePointer<Float>, Int) -> Void)?

    func start(device: AudioDeviceID?) throws {
        let input = engine.inputNode
        if var dev = device, let unit = input.audioUnit {
            let st = AudioUnitSetProperty(unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0,
                                          &dev, UInt32(MemoryLayout<AudioDeviceID>.size))
            log("set input device \(dev) status \(st)")
        }
        let inFormat = input.outputFormat(forBus: 0)
        log("input format \(inFormat.sampleRate) Hz, \(inFormat.channelCount) ch")
        guard let conv = AVAudioConverter(from: inFormat, to: outFormat) else {
            throw NSError(domain: "capture", code: 1)
        }
        input.installTap(onBus: 0, bufferSize: 4096, format: inFormat) { [weak self] buf, _ in
            guard let self else { return }
            let cap = AVAudioFrameCount(Double(buf.frameLength) * 16000 / inFormat.sampleRate) + 64
            guard let out = AVAudioPCMBuffer(pcmFormat: self.outFormat, frameCapacity: cap) else { return }
            var fed = false
            var err: NSError?
            conv.convert(to: out, error: &err) { _, status in
                if fed { status.pointee = .noDataNow; return nil }
                fed = true; status.pointee = .haveData; return buf
            }
            if out.frameLength > 0, let ch = out.floatChannelData {
                self.sink?(ch[0], Int(out.frameLength))
            }
        }
        try engine.start()
    }

    func stop() { engine.inputNode.removeTap(onBus: 0); engine.stop() }
}

/// Test input: plays a wav file into the engine at real-time pace (no microphone permission needed).
func playFile(_ path: String, into sink: @escaping (UnsafePointer<Float>, Int) -> Void) {
    DispatchQueue.global().async {
        guard let file = try? AVAudioFile(forReading: URL(fileURLWithPath: path)),
              let out = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false),
              let conv = AVAudioConverter(from: file.processingFormat, to: out) else { log("cannot open \(path)"); return }
        let chunk = AVAudioFrameCount(file.processingFormat.sampleRate / 10)       // 100 ms
        let t0 = Date()
        var played = 0.0
        while let inBuf = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: chunk),
              (try? file.read(into: inBuf, frameCount: chunk)) != nil, inBuf.frameLength > 0 {
            guard let outBuf = AVAudioPCMBuffer(pcmFormat: out, frameCapacity: 1700) else { break }
            var fed = false
            var err: NSError?
            conv.convert(to: outBuf, error: &err) { _, status in
                if fed { status.pointee = .noDataNow; return nil }
                fed = true; status.pointee = .haveData; return inBuf
            }
            if outBuf.frameLength > 0, let ch = outBuf.floatChannelData { sink(ch[0], Int(outBuf.frameLength)) }
            played += Double(inBuf.frameLength) / file.processingFormat.sampleRate
            let wait = played - Date().timeIntervalSince(t0)
            if wait > 0 { Thread.sleep(forTimeInterval: wait) }
        }
        log("file playback finished")
    }
}

// MARK: - Overlay

final class Overlay {
    let panel: NSPanel
    private let stack = NSStackView()
    private var order: [Int] = []
    private var rows: [Int: (src: NSTextField, ko: NSTextField)] = [:]
    private let maxRows = 3

    init() {
        let screen = NSScreen.main!.visibleFrame
        let w: CGFloat = min(1000, screen.width * 0.7), h: CGFloat = 230
        panel = NSPanel(contentRect: NSRect(x: screen.midX - w / 2, y: screen.minY + 60, width: w, height: h),
                        styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        panel.level = .statusBar
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.isOpaque = false
        panel.backgroundColor = NSColor.black.withAlphaComponent(0.72)
        panel.hasShadow = false
        panel.isMovableByWindowBackground = true
        panel.hidesOnDeactivate = false
        panel.contentView?.wantsLayer = true
        panel.contentView?.layer?.cornerRadius = 12
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 8
        stack.edgeInsets = NSEdgeInsets(top: 14, left: 18, bottom: 14, right: 18)
        stack.translatesAutoresizingMaskIntoConstraints = false
        panel.contentView?.addSubview(stack)
        NSLayoutConstraint.activate([
            stack.leadingAnchor.constraint(equalTo: panel.contentView!.leadingAnchor),
            stack.trailingAnchor.constraint(equalTo: panel.contentView!.trailingAnchor),
            stack.bottomAnchor.constraint(equalTo: panel.contentView!.bottomAnchor),
        ])
        setStatus("엔진 준비 중…")
    }

    private func label(_ size: CGFloat, _ color: NSColor) -> NSTextField {
        let l = NSTextField(wrappingLabelWithString: "")
        l.font = .systemFont(ofSize: size, weight: size > 18 ? .semibold : .regular)
        l.textColor = color
        l.preferredMaxLayoutWidth = panel.frame.width - 36
        l.maximumNumberOfLines = 2
        return l
    }

    func setStatus(_ s: String) {
        guard order.isEmpty else { return }
        stack.arrangedSubviews.forEach { $0.removeFromSuperview() }
        let l = label(15, NSColor(white: 0.8, alpha: 1)); l.stringValue = s
        stack.addArrangedSubview(l)
    }

    func drop(_ id: Int) {
        if let r = rows.removeValue(forKey: id) { r.src.removeFromSuperview(); r.ko.removeFromSuperview() }
        order.removeAll { $0 == id }
    }

    /// provisional = still being recognized (dim); mine = microphone stream (no translation line)
    func setSource(_ id: Int, _ text: String, provisional: Bool, mine: Bool) {
        if rows[id] == nil {
            if order.isEmpty { stack.arrangedSubviews.forEach { $0.removeFromSuperview() } }
            let src = label(14, NSColor(white: 0.78, alpha: 1)), ko = label(21, .white)
            rows[id] = (src, ko); order.append(id)
            stack.addArrangedSubview(src); stack.addArrangedSubview(ko)
            while order.count > maxRows {
                let old = order.removeFirst()
                if let r = rows.removeValue(forKey: old) { r.src.removeFromSuperview(); r.ko.removeFromSuperview() }
            }
        }
        guard let r = rows[id] else { return }
        r.src.stringValue = (mine ? "나 · " : "") + text
        r.src.textColor = mine ? NSColor(calibratedRed: 0.55, green: 0.8, blue: 1, alpha: provisional ? 0.6 : 1)
                               : NSColor(white: provisional ? 0.55 : 0.82, alpha: 1)
        r.ko.isHidden = mine
    }

    func setTranslation(_ id: Int, _ text: String) { rows[id]?.ko.stringValue = text }
}

// MARK: - App

final class AppDelegate: NSObject, NSApplicationDelegate {
    private var statusItem: NSStatusItem!
    private let overlay = Overlay()
    private let engine = Engine()
    private let capture = Capture()
    private var controlWindow: NSWindow?
    private var hideFromSharing = !args.contains("--no-hide")
    private var running = false
    private var selectedDevice: AudioDeviceID?
    private var ready = false

    func applicationDidFinishLaunching(_ n: Notification) {
        try? FileManager.default.removeItem(at: logURL)
        log("launch python=\(pythonPath) engine=\(enginePath)")
        for d in inputDevices() { log("input device \(d.id) \(d.name)") }
        if let want = argValue("--device"), let d = inputDevices().first(where: { $0.name.localizedCaseInsensitiveContains(want) }) {
            selectedDevice = d.id
        }
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        statusItem.button?.title = "자막"
        applySharing()
        overlay.panel.orderFrontRegardless()
        if args.contains("--test-window") { showControlWindow() }
        rebuildMenu()

        engine.onEvent = { [weak self] ev in self?.handle(ev) }
        do { try engine.start() } catch { log("engine start failed: \(error)"); overlay.setStatus("엔진을 시작하지 못했습니다") }
    }

    private func handle(_ ev: [String: Any]) {
        guard let type = ev["type"] as? String else { return }
        let id = ev["sid"] as? Int ?? 0
        let mine = (ev["stream"] as? Int ?? 0) == 1
        switch type {
        case "ready":
            ready = true
            log("engine ready")
            overlay.setStatus("대기 중 — 메뉴바 ‘자막’에서 시작")
            if let f = argValue("--play-file") {
                overlay.setStatus("파일 재생 시험 중…")
                playFile(f) { [weak self] p, c in self?.engine.send(p, count: c) }
            } else if args.contains("--autostart") { toggleRun() }
        case "partial":
            overlay.setSource(id, ev["src"] as? String ?? "", provisional: true, mine: mine)
        case "final":
            let src = ev["src"] as? String ?? ""
            overlay.setSource(id, src, provisional: false, mine: mine); log("final \(id) \(src)")
        case "drop":
            overlay.drop(id)
        case "session":
            log("session \(ev["dir"] ?? "")")
        case "trans_delta":
            overlay.setTranslation(id, ev["text"] as? String ?? "")
        case "trans_done":
            overlay.setTranslation(id, ev["text"] as? String ?? "")
            log("trans_done \(id) latency=\(ev["latency"] ?? "?") \(ev["text"] ?? "")")
        default: break
        }
    }

    private func applySharing() {
        let type: NSWindow.SharingType = hideFromSharing ? .none : .readOnly
        overlay.panel.sharingType = type
        log("sharingType \(hideFromSharing ? "none" : "readOnly") windowNumber=\(overlay.panel.windowNumber)")
    }

    /// A normal window that must stay visible in captures, to compare against the overlay.
    private func showControlWindow() {
        let w = NSWindow(contentRect: NSRect(x: 80, y: 500, width: 420, height: 90), styleMask: [.titled], backing: .buffered, defer: false)
        w.title = "대조군 창 (화면 공유에 보여야 함)"
        w.level = .floating
        let l = NSTextField(labelWithString: "CONTROL-VISIBLE"); l.font = .boldSystemFont(ofSize: 30)
        l.frame = NSRect(x: 20, y: 20, width: 380, height: 44); w.contentView?.addSubview(l)
        w.orderFrontRegardless(); controlWindow = w
        log("control windowNumber=\(w.windowNumber)")
    }

    private func rebuildMenu() {
        let m = NSMenu()
        m.addItem(withTitle: running ? "정지" : "시작", action: #selector(toggleRun), keyEquivalent: "").target = self
        let hide = m.addItem(withTitle: "화면 공유에서 숨김", action: #selector(toggleHide), keyEquivalent: "")
        hide.target = self; hide.state = hideFromSharing ? .on : .off
        let show = m.addItem(withTitle: "오버레이 표시", action: #selector(toggleOverlay), keyEquivalent: "")
        show.target = self; show.state = overlay.panel.isVisible ? .on : .off
        let devMenu = NSMenu()
        for d in inputDevices() {
            let it = devMenu.addItem(withTitle: d.name, action: #selector(pickDevice(_:)), keyEquivalent: "")
            it.target = self; it.tag = Int(d.id); it.state = (d.id == selectedDevice) ? .on : .off
        }
        let devItem = m.addItem(withTitle: "입력 장치", action: nil, keyEquivalent: ""); devItem.submenu = devMenu
        m.addItem(.separator())
        m.addItem(withTitle: "종료", action: #selector(quit), keyEquivalent: "q").target = self
        statusItem.menu = m
    }

    @objc private func toggleRun() {
        guard ready else { return }
        if running {
            capture.stop(); running = false
        } else {
            capture.sink = { [weak self] p, c in self?.engine.send(p, count: c) }
            do { try capture.start(device: selectedDevice); running = true; overlay.setStatus("듣는 중…"); log("capture started") }
            catch { log("capture failed: \(error)"); overlay.setStatus("입력 장치를 열지 못했습니다") }
        }
        rebuildMenu()
    }
    @objc private func toggleHide() { hideFromSharing.toggle(); applySharing(); rebuildMenu() }
    @objc private func toggleOverlay() {
        if overlay.panel.isVisible { overlay.panel.orderOut(nil) } else { overlay.panel.orderFrontRegardless() }
        rebuildMenu()
    }
    @objc private func pickDevice(_ s: NSMenuItem) {
        selectedDevice = AudioDeviceID(s.tag)
        if running { toggleRun(); toggleRun() }
        rebuildMenu()
    }
    @objc private func quit() { engine.stop(); NSApp.terminate(nil) }
    func applicationWillTerminate(_ n: Notification) { engine.stop() }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.accessory)
app.run()
