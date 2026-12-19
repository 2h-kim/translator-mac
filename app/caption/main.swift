// LiveCaption: menu bar app that shows on-device English captions with Korean translation.
// Audio comes from input devices only (BlackHole for system audio, a microphone for the user),
// goes to a local Python engine over stdio pipes, and nothing leaves this Mac.
import AppKit
import AVFoundation
import Carbon.HIToolbox
import CoreAudio

// MARK: - Paths, arguments, log

let args = CommandLine.arguments
func argValue(_ name: String) -> String? {
    guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
    return args[i + 1]
}
let appDir = Bundle.main.bundleURL.deletingLastPathComponent().deletingLastPathComponent() // .../app
let env = ProcessInfo.processInfo.environment
// Installed layout: ~/LiveCaption/{venv,engine,logs}. Development layout: <repo>/.venv and <repo>/app/{engine,build}.
let dataDir = env["CAPTION_HOME"].map { URL(fileURLWithPath: $0) }
    ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("LiveCaption")
let installed = FileManager.default.fileExists(atPath: dataDir.appendingPathComponent("venv/bin/python").path)
    && FileManager.default.fileExists(atPath: dataDir.appendingPathComponent("engine/engine.py").path)
let engineDir = installed ? dataDir.appendingPathComponent("engine") : appDir.appendingPathComponent("engine")
let logDir = installed ? dataDir.appendingPathComponent("logs") : appDir.appendingPathComponent("build")
let pythonPath = env["CAPTION_PYTHON"] ?? (installed ? dataDir.appendingPathComponent("venv/bin/python").path
    : appDir.deletingLastPathComponent().appendingPathComponent(".venv/bin/python").path)
let enginePath = env["CAPTION_ENGINE"] ?? engineDir.appendingPathComponent("engine.py").path
let logURL = logDir.appendingPathComponent("caption.log")
let engineLogURL = logDir.appendingPathComponent("engine.log")
let minutesPath = engineDir.appendingPathComponent("minutes.py").path
let minutesLogURL = logDir.appendingPathComponent("minutes.log")
let suggestPath = engineDir.appendingPathComponent("suggest.py").path
let suggestLogURL = logDir.appendingPathComponent("suggest.log")

/// Every Python process (engine, minutes, glossary suggestions) runs inside a macOS sandbox that refuses all
/// network access, so no library in it can send anything out, whatever it was built to do.
let noNetworkProfile = "(version 1)(allow default)(deny network*)"
let sandboxTool = "/usr/bin/sandbox-exec"
let sandboxOn = FileManager.default.isExecutableFile(atPath: sandboxTool) && env["CAPTION_NO_SANDBOX"] == nil
func runPython(_ p: Process, _ arguments: [String]) {
    if sandboxOn {
        p.executableURL = URL(fileURLWithPath: sandboxTool)
        p.arguments = ["-p", noNetworkProfile, pythonPath] + arguments
    } else {
        p.executableURL = URL(fileURLWithPath: pythonPath)
        p.arguments = arguments
    }
}

let logQueue = DispatchQueue(label: "log")
func log(_ s: String) {
    let line = String(format: "%.2f ", Date().timeIntervalSince1970) + s + "\n"
    logQueue.async {
        if let h = try? FileHandle(forWritingTo: logURL) {
            h.seekToEndOfFile(); h.write(line.data(using: .utf8)!); try? h.close()
        } else {
            try? line.data(using: .utf8)!.write(to: logURL)
        }
    }
}

// MARK: - Preferences

let defaults = UserDefaults.standard
enum K {
    static let systemDevice = "systemDevice"   // device UID, "" = system default input
    static let micDevice = "micDevice"         // device UID, "none" = off
    static let koSize = "koSize", srcSize = "srcSize", opacity = "opacity", rows = "rows", width = "width"
    static let showSource = "showSource", showMine = "showMine", hideFromSharing = "hideFromSharing"
    static let clickThrough = "clickThrough", endpointMs = "endpointMs", micGate = "micGate"
    static let sessionsDir = "sessionsDir", glossary = "glossary"
    static let speaker = "speaker"             // output device UID, "" = whatever the system output is
    static let autoRoute = "autoRoute"         // make the multi-output device on start, undo on stop
    static let minutesModel = "minutesModel", autoMinutes = "autoMinutes", mtModel = "mtModel", asrModel = "asrModel"
    static let diarize = "diarize"             // tell the people on the system sound apart
    static let keepLoaded = "keepLoaded"       // keep the models in memory between sessions
    static let suggestTerms = "suggestTerms"   // after a session, offer words for the glossary
}
func registerDefaults() {
    defaults.register(defaults: [
        K.koSize: 21.0, K.srcSize: 14.0, K.opacity: 0.72, K.rows: 3, K.width: 1000.0,
        K.showSource: true, K.showMine: true, K.hideFromSharing: true, K.clickThrough: false,
        K.endpointMs: 400.0, K.micGate: false, K.diarize: true, K.keepLoaded: false, K.suggestTerms: true,
        K.minutesModel: "mlx-community/gemma-4-26b-a4b-it-4bit", K.autoMinutes: false, K.speaker: "", K.autoRoute: false,
        K.mtModel: "mlx-community/Hy-MT2-1.8B-4bit", K.asrModel: "mlx-community/Qwen3-ASR-1.7B-4bit",
        K.sessionsDir: dataDir.appendingPathComponent("sessions").path,
        K.glossary: dataDir.appendingPathComponent("glossary.tsv").path,
    ])
}

// MARK: - Input devices (CoreAudio)

struct InputDevice { let id: AudioDeviceID; let uid: String; let name: String }

func deviceString(_ id: AudioDeviceID, _ selector: AudioObjectPropertySelector) -> String {
    var addr = AudioObjectPropertyAddress(mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal,
                                          mElement: kAudioObjectPropertyElementMain)
    var value: Unmanaged<CFString>?
    var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
    guard AudioObjectGetPropertyData(id, &addr, 0, nil, &size, &value) == noErr, let v = value else { return "" }
    return v.takeRetainedValue() as String
}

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
        return InputDevice(id: id, uid: deviceString(id, kAudioDevicePropertyDeviceUID),
                           name: deviceString(id, kAudioObjectPropertyName))
    }
}

func defaultInputUID() -> String {
    var addr = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDefaultInputDevice,
                                          mScope: kAudioObjectPropertyScopeGlobal,
                                          mElement: kAudioObjectPropertyElementMain)
    var id = AudioDeviceID(0)
    var size = UInt32(MemoryLayout<AudioDeviceID>.size)
    AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &id)
    return deviceString(id, kAudioDevicePropertyDeviceUID)
}

/// First run: BlackHole (if present) carries the system audio and the default input is the microphone.
func chooseInitialDevices() {
    guard defaults.object(forKey: K.systemDevice) == nil else { return }
    if let bh = inputDevices().first(where: { $0.name.localizedCaseInsensitiveContains("BlackHole") }) {
        defaults.set(bh.uid, forKey: K.systemDevice)
        let mic = defaultInputUID()
        defaults.set(mic.isEmpty || mic == bh.uid ? "none" : mic, forKey: K.micDevice)
    } else {
        defaults.set("", forKey: K.systemDevice)
        defaults.set("none", forKey: K.micDevice)
    }
}

// MARK: - Output devices and sound routing

struct OutputDevice { let id: AudioDeviceID; let uid: String; let name: String; let transport: UInt32 }
let routingUID = "local.caption.multiout"

func outputDevices() -> [OutputDevice] {
    var addr = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDevices,
                                          mScope: kAudioObjectPropertyScopeGlobal,
                                          mElement: kAudioObjectPropertyElementMain)
    var size: UInt32 = 0
    AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size)
    var ids = [AudioDeviceID](repeating: 0, count: Int(size) / MemoryLayout<AudioDeviceID>.size)
    AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &ids)
    return ids.compactMap { id in
        var outAddr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreams,
                                                 mScope: kAudioDevicePropertyScopeOutput,
                                                 mElement: kAudioObjectPropertyElementMain)
        var s: UInt32 = 0
        AudioObjectGetPropertyDataSize(id, &outAddr, 0, nil, &s)
        guard s > 0 else { return nil }
        var tAddr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyTransportType,
                                               mScope: kAudioObjectPropertyScopeGlobal,
                                               mElement: kAudioObjectPropertyElementMain)
        var transport: UInt32 = 0
        var ts = UInt32(MemoryLayout<UInt32>.size)
        AudioObjectGetPropertyData(id, &tAddr, 0, nil, &ts, &transport)
        return OutputDevice(id: id, uid: deviceString(id, kAudioDevicePropertyDeviceUID),
                            name: deviceString(id, kAudioObjectPropertyName), transport: transport)
    }
}

/// Real places to listen: not virtual loopbacks (BlackHole) and not combined devices.
func speakerDevices() -> [OutputDevice] {
    outputDevices().filter { $0.transport != kAudioDeviceTransportTypeVirtual && $0.transport != kAudioDeviceTransportTypeAggregate }
}

func defaultOutput() -> OutputDevice? {
    var addr = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDefaultOutputDevice,
                                          mScope: kAudioObjectPropertyScopeGlobal,
                                          mElement: kAudioObjectPropertyElementMain)
    var id = AudioDeviceID(0)
    var size = UInt32(MemoryLayout<AudioDeviceID>.size)
    AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &id)
    return outputDevices().first { $0.id == id }
}

@discardableResult
func setDefaultOutput(_ id: AudioDeviceID) -> Bool {
    var ok = true
    for selector in [kAudioHardwarePropertyDefaultOutputDevice, kAudioHardwarePropertyDefaultSystemOutputDevice] {
        var addr = AudioObjectPropertyAddress(mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal,
                                              mElement: kAudioObjectPropertyElementMain)
        var dev = id
        let st = AudioObjectSetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil,
                                            UInt32(MemoryLayout<AudioDeviceID>.size), &dev)
        if selector == kAudioHardwarePropertyDefaultOutputDevice && st != noErr { ok = false }
    }
    return ok
}

private func volumeAddress() -> AudioObjectPropertyAddress {
    AudioObjectPropertyAddress(mSelector: kAudioHardwareServiceDeviceProperty_VirtualMainVolume,
                               mScope: kAudioDevicePropertyScopeOutput, mElement: kAudioObjectPropertyElementMain)
}
func deviceVolume(_ id: AudioDeviceID) -> Float? {
    var addr = volumeAddress()
    guard AudioObjectHasProperty(id, &addr) else { return nil }
    var v: Float32 = 0
    var size = UInt32(MemoryLayout<Float32>.size)
    return AudioObjectGetPropertyData(id, &addr, 0, nil, &size, &v) == noErr ? v : nil
}
func setDeviceVolume(_ id: AudioDeviceID, _ value: Float) {
    var addr = volumeAddress()
    var v = Float32(max(0, min(1, value)))
    AudioObjectSetPropertyData(id, &addr, 0, nil, UInt32(MemoryLayout<Float32>.size), &v)
}

/// Sends the system sound to the chosen speaker and to the loopback device (BlackHole) at once by making a
/// multi-output device and selecting it as the system output. disconnect() puts the previous output back.
final class Routing {
    private var aggregate: AudioObjectID = 0
    private var previousUID: String?
    var connected: Bool { aggregate != 0 }

    private func destroyLeftover() {
        if let old = outputDevices().first(where: { $0.uid == routingUID }) { AudioHardwareDestroyAggregateDevice(old.id) }
    }

    /// Returns nil on success, otherwise a message for the user.
    func connect(speakerUID: String, loopbackUID: String) -> String? {
        if connected { return nil }
        let outs = outputDevices()
        guard let loop = outs.first(where: { $0.uid == loopbackUID }) else {
            return "‘상대 소리’ 장치가 출력을 받을 수 없는 장치입니다. BlackHole을 골라 주세요"
        }
        let current = defaultOutput()
        var speaker = speakerUID.isEmpty ? nil : outs.first { $0.uid == speakerUID }
        if speaker == nil, let c = current, c.transport != kAudioDeviceTransportTypeVirtual,
           c.transport != kAudioDeviceTransportTypeAggregate { speaker = c }
        if speaker == nil { speaker = speakerDevices().first }
        guard let spk = speaker, spk.uid != loop.uid else { return "소리를 들을 스피커를 찾지 못했습니다 (설정에서 선택)" }
        destroyLeftover()
        let desc: [String: Any] = [
            kAudioAggregateDeviceNameKey: "LiveCaption 출력 (\(spk.name) + \(loop.name))",
            kAudioAggregateDeviceUIDKey: routingUID,
            kAudioAggregateDeviceIsPrivateKey: 0,
            kAudioAggregateDeviceIsStackedKey: 1,                       // stacked = multi-output
            kAudioAggregateDeviceMainSubDeviceKey: spk.uid,
            kAudioAggregateDeviceSubDeviceListKey: [
                [kAudioSubDeviceUIDKey: spk.uid],
                [kAudioSubDeviceUIDKey: loop.uid, kAudioSubDeviceDriftCompensationKey: 1],
            ],
        ]
        var id: AudioObjectID = 0
        let st = AudioHardwareCreateAggregateDevice(desc as CFDictionary, &id)
        guard st == noErr, id != 0 else { log("routing: create failed \(st)"); return "다중 출력 장치를 만들지 못했습니다 (\(st))" }
        var listed = false
        for _ in 0..<30 {                                              // the new device shows up asynchronously
            if outputDevices().contains(where: { $0.id == id }) { listed = true; break }
            Thread.sleep(forTimeInterval: 0.1)
        }
        guard listed, setDefaultOutput(id) else {
            AudioHardwareDestroyAggregateDevice(id)
            return "시스템 출력을 바꾸지 못했습니다"
        }
        aggregate = id
        previousUID = (current?.uid == routingUID) ? spk.uid : (current?.uid ?? spk.uid)
        log("routing: connected \(spk.name) + \(loop.name), previous output \(previousUID ?? "")")
        return nil
    }

    func disconnect() {
        guard connected else { return }
        if let uid = previousUID, let prev = outputDevices().first(where: { $0.uid == uid }) { setDefaultOutput(prev.id) }
        AudioHardwareDestroyAggregateDevice(aggregate)
        aggregate = 0
        log("routing: disconnected, output restored")
    }
}

// MARK: - Engine process

final class Engine {
    private var proc: Process?
    private var inPipe = Pipe()
    private var pending = Data()
    private let writeLock = NSLock()
    private var stopping = false
    var onEvent: (([String: Any]) -> Void)?
    var onExit: ((Int32) -> Void)?

    func start() throws {
        let p = Process(), out = Pipe()
        inPipe = Pipe(); pending = Data()
        runPython(p, [enginePath])
        var e = ProcessInfo.processInfo.environment
        e["MT_MODEL"] = defaults.string(forKey: K.mtModel) ?? "mlx-community/Hy-MT2-1.8B-4bit"
        e["ASR_MODEL"] = defaults.string(forKey: K.asrModel) ?? "mlx-community/Qwen3-ASR-1.7B-4bit"
        p.environment = e
        p.standardInput = inPipe
        p.standardOutput = out
        try? FileManager.default.removeItem(at: engineLogURL)
        FileManager.default.createFile(atPath: engineLogURL.path, contents: nil, attributes: [.posixPermissions: 0o600])
        p.standardError = FileHandle(forWritingAtPath: engineLogURL.path)
        out.fileHandleForReading.readabilityHandler = { [weak self] h in
            guard let self else { return }
            let d = h.availableData
            if d.isEmpty { h.readabilityHandler = nil; return }
            self.pending.append(d)
            while let nl = self.pending.firstIndex(of: 0x0A) {
                let line = self.pending.subdata(in: self.pending.startIndex..<nl)
                self.pending.removeSubrange(self.pending.startIndex...nl)
                if let obj = try? JSONSerialization.jsonObject(with: line) as? [String: Any] {
                    DispatchQueue.main.async { self.onEvent?(obj) }
                }
            }
        }
        p.terminationHandler = { [weak self] pr in
            DispatchQueue.main.async {
                guard let self, self.proc === pr, !self.stopping else { return }   // ignore a process we replaced
                self.onExit?(pr.terminationStatus)
            }
        }
        try p.run()
        proc = p
        control(["cmd": "hello"])    // marks this engine as app-driven: sound that arrives outside a session is thrown away
    }

    private func frame(_ stream: UInt8, _ payload: Data) {
        var data = Data([stream])
        var n = UInt32(payload.count).littleEndian
        withUnsafeBytes(of: &n) { data.append(contentsOf: $0) }
        data.append(payload)
        writeLock.lock(); defer { writeLock.unlock() }
        try? inPipe.fileHandleForWriting.write(contentsOf: data)
    }

    /// 16 kHz mono float32 samples. stream 0 = system audio, 1 = microphone.
    func send(_ samples: UnsafePointer<Float>, count: Int, stream: UInt8) {
        frame(stream, Data(bytes: samples, count: count * MemoryLayout<Float>.size))
    }

    func control(_ msg: [String: Any]) {
        if let d = try? JSONSerialization.data(withJSONObject: msg) { frame(255, d) }
    }

    /// Replaces the engine process (used when the translation model changes).
    func restart() throws {
        let old = proc, oldPipe = inPipe
        proc = nil
        if old != nil { try? oldPipe.fileHandleForWriting.close() }
        DispatchQueue.global().asyncAfter(deadline: .now() + 3) { if old?.isRunning == true { old?.terminate() } }
        try start()
    }

    var isOn: Bool { proc != nil }
    /// Ends the engine process so its models leave memory. start() brings it back.
    func unload() {
        let old = proc
        proc = nil                                   // its exit is then not reported as a crash
        try? inPipe.fileHandleForWriting.close()
        DispatchQueue.global().asyncAfter(deadline: .now() + 5) { if old?.isRunning == true { old?.terminate() } }
    }

    /// Closing stdin lets the engine finish and save an open session before it exits.
    func shutdown() {
        stopping = true
        try? inPipe.fileHandleForWriting.close()
        let p = proc
        DispatchQueue.global().asyncAfter(deadline: .now() + 8) { if p?.isRunning == true { p?.terminate() } }
    }
    func waitForExit(_ seconds: Double) {
        let until = Date().addingTimeInterval(seconds)
        while proc?.isRunning == true && Date() < until { Thread.sleep(forTimeInterval: 0.05) }
    }
}

// MARK: - Meeting minutes (separate short-lived process, started on demand)

final class MinutesJob {
    private var proc: Process?
    private var pending = Data()
    var running: Bool { proc?.isRunning == true }
    /// progress(done, total), then finish(path of minutes.md or nil, message)
    func run(session: String, model: String, progress: @escaping (Int, Int) -> Void, finish: @escaping (String?, String) -> Void) {
        let p = Process(), out = Pipe()
        runPython(p, [minutesPath, session, "--model", model])
        p.standardOutput = out
        try? FileManager.default.removeItem(at: minutesLogURL)
        FileManager.default.createFile(atPath: minutesLogURL.path, contents: nil, attributes: [.posixPermissions: 0o600])
        p.standardError = FileHandle(forWritingAtPath: minutesLogURL.path)
        var result: String?
        var message = ""
        out.fileHandleForReading.readabilityHandler = { [weak self] h in
            guard let self else { return }
            let d = h.availableData
            if d.isEmpty { h.readabilityHandler = nil; return }
            self.pending.append(d)
            while let nl = self.pending.firstIndex(of: 0x0A) {
                let line = self.pending.subdata(in: self.pending.startIndex..<nl)
                self.pending.removeSubrange(self.pending.startIndex...nl)
                guard let ev = try? JSONSerialization.jsonObject(with: line) as? [String: Any] else { continue }
                switch ev["type"] as? String {
                case "progress":
                    let a = ev["done"] as? Int ?? 0, b = ev["total"] as? Int ?? 1
                    DispatchQueue.main.async { progress(a, b) }
                case "done": result = ev["path"] as? String; log("minutes done \(ev)")
                case "error": message = ev["message"] as? String ?? ""
                default: break
                }
            }
        }
        p.terminationHandler = { pr in
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.2) {
                log("minutes exit \(pr.terminationStatus)")
                finish(pr.terminationStatus == 0 ? result : nil, message)
            }
        }
        do { try p.run(); proc = p } catch { finish(nil, "회의록 프로그램을 시작하지 못했습니다") }
    }
    func cancel() { proc?.terminate() }
}

// MARK: - Glossary suggestions (suggest.py finds the words, this window asks which ones to keep)

struct TermItem { let term: String; let ko: String; let count: Int; let example: String }

final class SuggestJob {
    private var proc: Process?
    private var pending = Data()
    var running: Bool { proc?.isRunning == true }
    func run(sessions: [String], glossary: String, model: String, finish: @escaping ([TermItem]?) -> Void) {
        let p = Process(), out = Pipe()
        runPython(p, [suggestPath] + sessions + ["--glossary", glossary, "--model", model])
        p.standardOutput = out
        try? FileManager.default.removeItem(at: suggestLogURL)
        FileManager.default.createFile(atPath: suggestLogURL.path, contents: nil, attributes: [.posixPermissions: 0o600])
        p.standardError = FileHandle(forWritingAtPath: suggestLogURL.path)
        var items: [TermItem]?
        pending = Data()
        out.fileHandleForReading.readabilityHandler = { [weak self] h in
            guard let self else { return }
            let d = h.availableData
            if d.isEmpty { h.readabilityHandler = nil; return }
            self.pending.append(d)
            while let nl = self.pending.firstIndex(of: 0x0A) {
                let line = self.pending.subdata(in: self.pending.startIndex..<nl)
                self.pending.removeSubrange(self.pending.startIndex...nl)
                guard let ev = try? JSONSerialization.jsonObject(with: line) as? [String: Any],
                      ev["type"] as? String == "terms", let list = ev["items"] as? [[String: Any]] else { continue }
                items = list.map { TermItem(term: $0["term"] as? String ?? "", ko: $0["ko"] as? String ?? "",
                                            count: $0["count"] as? Int ?? 0, example: $0["example"] as? String ?? "") }
            }
        }
        p.terminationHandler = { pr in
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.2) {
                log("suggest exit \(pr.terminationStatus) terms=\(items?.count ?? -1)")
                finish(pr.terminationStatus == 0 ? items : nil)
            }
        }
        do { try p.run(); proc = p } catch { finish(nil) }
    }
}

final class TermsWindow: NSObject {
    let window: NSWindow
    private let list = NSStackView()
    private var rows: [(NSButton, NSTextField, String)] = []
    private var glossary = ""
    var saved: ((Int) -> Void)?

    override init() {
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 560, height: 460),
                          styleMask: [.titled, .closable], backing: .buffered, defer: false)
        super.init()
        window.title = "용어집에 넣을 단어"
        window.isReleasedWhenClosed = false
        let head = NSTextField(wrappingLabelWithString:
            "기록에 여러 번 나온 이름과 용어입니다. 넣을 단어만 체크하고, 번역어는 고쳐 쓰거나 비워 두세요(비우면 인식 힌트로만 씁니다). 체크하지 않은 단어는 다시 제안하지 않습니다.")
        head.font = .systemFont(ofSize: 12); head.textColor = .secondaryLabelColor
        head.preferredMaxLayoutWidth = 520
        list.orientation = .vertical; list.alignment = .leading; list.spacing = 6
        list.translatesAutoresizingMaskIntoConstraints = false
        let scroll = NSScrollView()
        scroll.hasVerticalScroller = true; scroll.drawsBackground = false
        let flip = FlippedView()
        flip.translatesAutoresizingMaskIntoConstraints = false
        flip.addSubview(list)
        scroll.documentView = flip
        let addB = NSButton(title: "체크한 단어 추가", target: self, action: #selector(add))
        addB.keyEquivalent = "\r"
        let closeB = NSButton(title: "나중에", target: self, action: #selector(later))
        let buttons = NSStackView(views: [NSView(), closeB, addB])
        buttons.orientation = .horizontal
        let stack = NSStackView(views: [head, scroll, buttons])
        stack.orientation = .vertical; stack.alignment = .leading; stack.spacing = 12
        stack.edgeInsets = NSEdgeInsets(top: 16, left: 20, bottom: 16, right: 20)
        stack.translatesAutoresizingMaskIntoConstraints = false
        let content = window.contentView!
        content.addSubview(stack)
        NSLayoutConstraint.activate([
            stack.topAnchor.constraint(equalTo: content.topAnchor), stack.bottomAnchor.constraint(equalTo: content.bottomAnchor),
            stack.leadingAnchor.constraint(equalTo: content.leadingAnchor), stack.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            scroll.widthAnchor.constraint(equalToConstant: 520), scroll.heightAnchor.constraint(equalToConstant: 320),
            buttons.widthAnchor.constraint(equalToConstant: 520),
            list.topAnchor.constraint(equalTo: flip.topAnchor), list.leadingAnchor.constraint(equalTo: flip.leadingAnchor),
            list.bottomAnchor.constraint(equalTo: flip.bottomAnchor), flip.widthAnchor.constraint(equalToConstant: 500),
        ])
    }
    func applyPrefs() { window.sharingType = defaults.bool(forKey: K.hideFromSharing) ? .none : .readOnly }

    func show(_ items: [TermItem], glossary: String) {
        self.glossary = glossary
        list.arrangedSubviews.forEach { $0.removeFromSuperview() }
        rows = []
        for it in items {
            let box = NSButton(checkboxWithTitle: "\(it.term)  (\(it.count)번)", target: nil, action: nil)
            box.state = .on
            box.toolTip = it.example
            box.widthAnchor.constraint(equalToConstant: 250).isActive = true
            let ko = NSTextField(string: it.ko)
            ko.placeholderString = "번역어 (비워도 됨)"
            ko.widthAnchor.constraint(equalToConstant: 230).isActive = true
            let row = NSStackView(views: [box, ko])
            row.orientation = .horizontal; row.spacing = 10
            list.addArrangedSubview(row)
            rows.append((box, ko, it.term))
        }
        applyPrefs()
        if !window.isVisible { window.center() }
        NSApp.activate(ignoringOtherApps: true)
        window.makeKeyAndOrderFront(nil)
    }

    private func append(_ path: String, _ lines: [String]) {
        guard !lines.isEmpty else { return }
        var text = (try? String(contentsOfFile: path, encoding: .utf8)) ?? ""
        if !text.isEmpty && !text.hasSuffix("\n") { text += "\n" }
        text += lines.joined(separator: "\n") + "\n"
        try? text.write(toFile: path, atomically: true, encoding: .utf8)
    }
    @objc func add() {
        var keep: [String] = [], skip: [String] = []
        for (box, ko, term) in rows {
            let k = ko.stringValue.trimmingCharacters(in: .whitespaces).replacingOccurrences(of: "\t", with: " ")
            if box.state == .on { keep.append(k.isEmpty ? term : "\(term)\t\(k)") } else { skip.append(term) }
        }
        append(glossary, keep)
        append(glossary + ".skip", skip)
        log("terms added \(keep.count) skipped \(skip.count)")
        window.orderOut(nil)
        saved?(keep.count)
    }
    @objc func later() { window.orderOut(nil) }
}

final class FlippedView: NSView { override var isFlipped: Bool { true } }

// MARK: - Audio capture (one instance per input device)

final class Capture {
    private var engine = AVAudioEngine()
    private let outFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false)!
    private(set) var running = false
    let name: String
    var sink: ((UnsafePointer<Float>, Int) -> Void)?
    var level: Float = 0                                   // recent peak, for the settings meter
    init(name: String) { self.name = name }

    func start(device: AudioDeviceID?) throws {
        engine = AVAudioEngine()
        let input = engine.inputNode
        if var dev = device, let unit = input.audioUnit {
            let st = AudioUnitSetProperty(unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0,
                                          &dev, UInt32(MemoryLayout<AudioDeviceID>.size))
            log("\(name): set input device \(dev) status \(st)")
            if st != noErr { throw NSError(domain: "capture", code: Int(st)) }
        }
        let inFormat = input.outputFormat(forBus: 0)
        log("\(name): input format \(inFormat.sampleRate) Hz, \(inFormat.channelCount) ch")
        guard inFormat.sampleRate > 0, inFormat.channelCount > 0,
              let conv = AVAudioConverter(from: inFormat, to: outFormat) else {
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
                var peak: Float = 0
                for i in stride(from: 0, to: Int(out.frameLength), by: 8) { peak = max(peak, abs(ch[0][i])) }
                self.level = max(peak, self.level * 0.8)
                self.sink?(ch[0], Int(out.frameLength))
            }
        }
        try engine.start()
        running = true
    }

    func stop() {
        guard running else { return }
        engine.inputNode.removeTap(onBus: 0); engine.stop(); running = false; level = 0
    }
}

/// Test input: plays a wav file into the engine at real-time pace (no microphone permission needed).
var playRun = 0              // bumped when the engine dies, so a test file stops feeding the old session
func playFile(_ path: String, into sink: @escaping (UnsafePointer<Float>, Int) -> Void, done: @escaping () -> Void) {
    let run = playRun
    DispatchQueue.global().async {
        guard let file = try? AVAudioFile(forReading: URL(fileURLWithPath: path)),
              let out = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false),
              let conv = AVAudioConverter(from: file.processingFormat, to: out) else { log("cannot open \(path)"); return }
        let chunk = AVAudioFrameCount(file.processingFormat.sampleRate / 10)       // 100 ms
        let t0 = Date()
        var played = 0.0
        while let inBuf = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: chunk),
              (try? file.read(into: inBuf, frameCount: chunk)) != nil, inBuf.frameLength > 0 {
            guard run == playRun, let outBuf = AVAudioPCMBuffer(pcmFormat: out, frameCapacity: 1700) else { break }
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
        log("file playback finished: \(path)")
        if run == playRun { DispatchQueue.main.async(execute: done) }
    }
}

// MARK: - Global shortcuts (Carbon hot keys: no Accessibility permission needed)

enum HotKeys {
    static var handlers: [UInt32: () -> Void] = [:]
    static var refs: [EventHotKeyRef?] = []

    static func install() {
        var spec = EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed))
        InstallEventHandler(GetApplicationEventTarget(), { _, event, _ in
            var id = EventHotKeyID()
            GetEventParameter(event, EventParamName(kEventParamDirectObject), EventParamType(typeEventHotKeyID), nil,
                              MemoryLayout<EventHotKeyID>.size, nil, &id)
            let n = id.id
            DispatchQueue.main.async { HotKeys.handlers[n]?() }
            return noErr
        }, 1, &spec, nil, nil)
    }

    /// Registers control+option+key.
    static func register(_ id: UInt32, key: Int, _ handler: @escaping () -> Void) {
        handlers[id] = handler
        var ref: EventHotKeyRef?
        let st = RegisterEventHotKey(UInt32(key), UInt32(controlKey | optionKey),
                                     EventHotKeyID(signature: OSType(0x4C434150), id: id),
                                     GetApplicationEventTarget(), 0, &ref)
        refs.append(ref)
        log("hotkey \(id) status \(st)")
    }
}

// MARK: - Overlay

final class Overlay {
    let panel: NSPanel
    private let stack = NSStackView()
    private var order: [Int] = []
    private var rows: [Int: (src: NSTextField, ko: NSTextField, mine: Bool)] = [:]
    private var statusLabel: NSTextField?

    init() {
        let screen = NSScreen.main!.visibleFrame
        let w = min(CGFloat(defaults.double(forKey: K.width)), screen.width - 40)
        panel = NSPanel(contentRect: NSRect(x: screen.midX - w / 2, y: screen.minY + 60, width: w, height: 80),
                        styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        panel.level = .statusBar
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = false
        panel.isMovableByWindowBackground = true
        panel.hidesOnDeactivate = false
        panel.contentView?.wantsLayer = true
        panel.contentView?.layer?.cornerRadius = 12
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 6
        stack.edgeInsets = NSEdgeInsets(top: 12, left: 18, bottom: 12, right: 18)
        stack.translatesAutoresizingMaskIntoConstraints = false
        panel.contentView?.addSubview(stack)
        NSLayoutConstraint.activate([
            stack.leadingAnchor.constraint(equalTo: panel.contentView!.leadingAnchor),
            stack.trailingAnchor.constraint(equalTo: panel.contentView!.trailingAnchor),
            stack.bottomAnchor.constraint(equalTo: panel.contentView!.bottomAnchor),
        ])
        if let saved = defaults.string(forKey: "overlayOrigin") {
            let p = NSPointFromString(saved)
            if NSScreen.screens.contains(where: { $0.frame.contains(NSPoint(x: p.x + 40, y: p.y + 20)) }) {
                panel.setFrameOrigin(p)
            }
        }
        NotificationCenter.default.addObserver(forName: NSWindow.didMoveNotification, object: panel, queue: .main) { [weak self] _ in
            guard let self else { return }
            defaults.set(NSStringFromPoint(self.panel.frame.origin), forKey: "overlayOrigin")
        }
        applyPrefs()
        setStatus("모델을 불러오는 중…")
    }

    private func label(_ size: CGFloat, bold: Bool) -> NSTextField {
        let l = NSTextField(wrappingLabelWithString: "")
        l.font = .systemFont(ofSize: size, weight: bold ? .semibold : .regular)
        l.textColor = .white
        l.preferredMaxLayoutWidth = panel.frame.width - 36
        l.maximumNumberOfLines = 3
        l.isSelectable = false
        return l
    }

    /// Re-reads every appearance preference and applies it to what is on screen.
    func applyPrefs() {
        panel.contentView?.layer?.backgroundColor = NSColor.black.withAlphaComponent(defaults.double(forKey: K.opacity)).cgColor
        panel.sharingType = defaults.bool(forKey: K.hideFromSharing) ? .none : .readOnly
        panel.ignoresMouseEvents = defaults.bool(forKey: K.clickThrough)
        var f = panel.frame
        let w = min(CGFloat(defaults.double(forKey: K.width)), (panel.screen ?? NSScreen.main!).visibleFrame.width - 40)
        if abs(f.width - w) > 1 { f.origin.x += (f.width - w) / 2; f.size.width = w; panel.setFrame(f, display: true) }
        let ko = CGFloat(defaults.double(forKey: K.koSize)), src = CGFloat(defaults.double(forKey: K.srcSize))
        for (_, r) in rows {
            r.ko.font = .systemFont(ofSize: ko, weight: .semibold)
            r.src.font = .systemFont(ofSize: src)
            r.ko.preferredMaxLayoutWidth = w - 36; r.src.preferredMaxLayoutWidth = w - 36
            r.src.isHidden = !r.mine && !defaults.bool(forKey: K.showSource)
        }
        statusLabel?.preferredMaxLayoutWidth = w - 36
        trim(); relayout()
    }

    private func relayout() {
        stack.layoutSubtreeIfNeeded()
        var f = panel.frame
        let h = max(44, stack.fittingSize.height)
        if abs(f.height - h) > 0.5 { f.size.height = h; panel.setFrame(f, display: true) }   // grows upward
    }

    private func trim() {
        let maxRows = max(1, defaults.integer(forKey: K.rows))
        while order.count > maxRows { remove(order[0]) }
    }

    private func remove(_ id: Int) {
        if let r = rows.removeValue(forKey: id) { r.src.removeFromSuperview(); r.ko.removeFromSuperview() }
        order.removeAll { $0 == id }
    }

    /// One-line message shown while there are no caption rows.
    func setStatus(_ s: String) {
        guard order.isEmpty else { return }
        if statusLabel == nil {
            let l = label(14, bold: false); l.textColor = NSColor(white: 0.8, alpha: 1)
            stack.addArrangedSubview(l); statusLabel = l
        }
        statusLabel?.stringValue = s
        relayout()
    }

    func clear() {
        for id in order { remove(id) }
    }

    func drop(_ id: Int) { remove(id); relayout() }

    /// provisional = still being recognized (dim); mine = microphone stream (no translation line)
    private static let voiceColors: [NSColor] = [
        NSColor(calibratedRed: 1.0, green: 0.82, blue: 0.45, alpha: 1), NSColor(calibratedRed: 0.6, green: 0.9, blue: 0.65, alpha: 1),
        NSColor(calibratedRed: 0.95, green: 0.65, blue: 0.85, alpha: 1), NSColor(calibratedRed: 0.65, green: 0.8, blue: 1.0, alpha: 1),
        NSColor(calibratedRed: 1.0, green: 0.65, blue: 0.55, alpha: 1), NSColor(calibratedRed: 0.75, green: 0.75, blue: 1.0, alpha: 1)]
    func setSource(_ id: Int, _ text: String, provisional: Bool, mine: Bool, speaker: Int = 0) {
        if mine && !defaults.bool(forKey: K.showMine) { return }
        if rows[id] == nil {
            statusLabel?.removeFromSuperview(); statusLabel = nil
            let src = label(CGFloat(defaults.double(forKey: K.srcSize)), bold: false)
            let ko = label(CGFloat(defaults.double(forKey: K.koSize)), bold: true)
            rows[id] = (src, ko, mine); order.append(id)
            stack.addArrangedSubview(src); stack.addArrangedSubview(ko)
            src.isHidden = !mine && !defaults.bool(forKey: K.showSource)
            ko.isHidden = true
            trim()
        }
        guard let r = rows[id] else { return }
        r.src.stringValue = (mine ? "나 · " : speaker > 0 ? "화자 \(speaker) · " : "") + text
        r.src.textColor = mine ? NSColor(calibratedRed: 0.55, green: 0.8, blue: 1, alpha: provisional ? 0.6 : 1)
                        : speaker > 0 ? Overlay.voiceColors[(speaker - 1) % Overlay.voiceColors.count]
                        : NSColor(white: provisional ? 0.55 : 0.82, alpha: 1)
        if speaker > 0 { r.src.isHidden = false }       // the speaker tag lives on this line
        // with the source line hidden, show the provisional English in the translation slot until Korean arrives
        if !mine && !defaults.bool(forKey: K.showSource) && r.ko.tag == 0 {
            r.ko.stringValue = text; r.ko.textColor = NSColor(white: 0.6, alpha: 1); r.ko.isHidden = false
        }
        relayout()
    }

    func setTranslation(_ id: Int, _ text: String) {
        guard let r = rows[id], !text.isEmpty else { return }
        r.ko.tag = 1; r.ko.textColor = .white; r.ko.stringValue = text; r.ko.isHidden = false
        relayout()
    }
}

// MARK: - Compose window (typed Korean -> English text)

final class ComposeWindow: NSObject, NSTextFieldDelegate {
    let panel: NSPanel
    private let input = NSTextField()
    private let output = NSTextField(wrappingLabelWithString: "")
    private let hint = NSTextField(labelWithString: "한글로 쓰고 Return을 누르면 영어로 옮겨 클립보드에 복사합니다.")
    private var nextID = 1, waiting = 0
    var send: ((Int, String) -> Void)?

    override init() {
        panel = NSPanel(contentRect: NSRect(x: 0, y: 0, width: 620, height: 150),
                        styleMask: [.titled, .closable, .utilityWindow], backing: .buffered, defer: false)
        super.init()
        panel.title = "한글 → 영어"
        panel.level = .floating
        panel.isReleasedWhenClosed = false
        panel.hidesOnDeactivate = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        input.placeholderString = "예) 그 일정은 다음 주로 미루는 게 좋겠습니다"
        input.font = .systemFont(ofSize: 15)
        input.delegate = self
        input.target = self; input.action = #selector(submit)
        output.font = .systemFont(ofSize: 16, weight: .medium)
        output.isSelectable = true
        output.preferredMaxLayoutWidth = 580
        hint.font = .systemFont(ofSize: 11); hint.textColor = .secondaryLabelColor
        let stack = NSStackView(views: [input, output, hint])
        stack.orientation = .vertical; stack.alignment = .leading; stack.spacing = 10
        stack.edgeInsets = NSEdgeInsets(top: 16, left: 20, bottom: 14, right: 20)
        stack.translatesAutoresizingMaskIntoConstraints = false
        panel.contentView?.addSubview(stack)
        NSLayoutConstraint.activate([
            stack.topAnchor.constraint(equalTo: panel.contentView!.topAnchor),
            stack.leadingAnchor.constraint(equalTo: panel.contentView!.leadingAnchor),
            stack.trailingAnchor.constraint(equalTo: panel.contentView!.trailingAnchor),
            stack.bottomAnchor.constraint(equalTo: panel.contentView!.bottomAnchor),
            input.widthAnchor.constraint(equalToConstant: 580),
        ])
        applyPrefs()
    }

    func applyPrefs() { panel.sharingType = defaults.bool(forKey: K.hideFromSharing) ? .none : .readOnly }

    func show() {
        if !panel.isVisible { panel.center() }
        NSApp.activate(ignoringOtherApps: true)
        panel.makeKeyAndOrderFront(nil)
        panel.makeFirstResponder(input)
    }

    @objc private func submit() {
        let text = input.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        waiting = nextID; nextID += 1
        output.textColor = .secondaryLabelColor; output.stringValue = "…"
        hint.stringValue = "옮기는 중…"
        send?(waiting, text)
        input.selectText(nil)                      // typing again replaces the old sentence
    }

    func update(_ id: Int, _ text: String, done: Bool) {
        guard id == waiting else { return }
        output.stringValue = text
        output.textColor = done ? .labelColor : .secondaryLabelColor
        if done {
            NSPasteboard.general.prepareForNewContents(with: .currentHostOnly)     // not handed to other devices
            NSPasteboard.general.setString(text, forType: .string)
            hint.stringValue = "클립보드에 복사했습니다. 회의 채팅 등에 ⌘V로 붙여 넣으세요."
        }
        panel.setContentSize(panel.contentView!.fittingSize)
    }

    func engineUnavailable() { hint.stringValue = "모델을 불러오는 중입니다. 준비되면 바로 번역합니다." }
}

// MARK: - Settings window

final class Act: NSObject {
    let f: (Any?) -> Void
    init(_ f: @escaping (Any?) -> Void) { self.f = f }
    @objc func fire(_ sender: Any?) { f(sender) }
}

final class SettingsWindow: NSObject, NSWindowDelegate {
    let window: NSWindow
    var onChange: () -> Void = {}
    var onModelChange: () -> Void = {}
    var levels: () -> (Float, Float) = { (0, 0) }
    private var acts: [Act] = []
    private let grid = NSGridView()
    private var sysPopup = NSPopUpButton(), micPopup = NSPopUpButton(), spkPopup = NSPopUpButton()
    private let volume = NSSlider(), routeStatus = NSTextField(labelWithString: "")
    var routingState: () -> Bool = { false }
    private let sysMeter = NSLevelIndicator(), micMeter = NSLevelIndicator()
    private var timer: Timer?
    private var tick = 0

    override init() {
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 560, height: 600),
                          styleMask: [.titled, .closable], backing: .buffered, defer: false)
        super.init()
        window.title = "실시간 자막 설정"
        window.isReleasedWhenClosed = false
        window.delegate = self
        build()
    }

    private func act(_ f: @escaping (Any?) -> Void) -> Act { let a = Act(f); acts.append(a); return a }
    private func text(_ s: String, small: Bool = false) -> NSTextField {
        let l = NSTextField(labelWithString: s)
        if small { l.font = .systemFont(ofSize: 11); l.textColor = .secondaryLabelColor }
        return l
    }
    private func header(_ s: String) {
        let l = NSTextField(labelWithString: s); l.font = .boldSystemFont(ofSize: 13)
        let row = grid.addRow(with: [l, NSGridCell.emptyContentView])
        row.topPadding = grid.numberOfRows > 1 ? 14 : 0
    }
    private func row(_ title: String, _ view: NSView) { grid.addRow(with: [text(title), view]) }

    private func slider(_ key: String, _ lo: Double, _ hi: Double, step: Double, _ fmt: @escaping (Double) -> String) -> NSView {
        let value = text(fmt(defaults.double(forKey: key)))
        value.widthAnchor.constraint(equalToConstant: 70).isActive = true
        let a = act { [weak self] s in
            guard let s = s as? NSSlider else { return }
            let v = (s.doubleValue / step).rounded() * step
            defaults.set(v, forKey: key); value.stringValue = fmt(v); self?.onChange()
        }
        let s = NSSlider(value: defaults.double(forKey: key), minValue: lo, maxValue: hi, target: a, action: #selector(Act.fire(_:)))
        s.widthAnchor.constraint(equalToConstant: 220).isActive = true
        return NSStackView(views: [s, value])
    }
    private func check(_ key: String, _ title: String) -> NSView {
        let a = act { [weak self] s in
            defaults.set((s as? NSButton)?.state == .on, forKey: key); self?.onChange()
        }
        let b = NSButton(checkboxWithTitle: title, target: a, action: #selector(Act.fire(_:)))
        b.state = defaults.bool(forKey: key) ? .on : .off
        return b
    }
    private func button(_ title: String, _ f: @escaping () -> Void) -> NSButton {
        NSButton(title: title, target: act { _ in f() }, action: #selector(Act.fire(_:)))
    }

    private func fillDevices() {
        let devs = inputDevices()
        for (popup, key, first) in [(sysPopup, K.systemDevice, ("시스템 기본 입력", "")), (micPopup, K.micDevice, ("사용 안 함", "none"))] {
            popup.removeAllItems()
            popup.addItem(withTitle: first.0); popup.lastItem?.representedObject = first.1
            for d in devs { popup.addItem(withTitle: d.name); popup.lastItem?.representedObject = d.uid }
            let cur = defaults.string(forKey: key) ?? first.1
            if let i = popup.itemArray.firstIndex(where: { ($0.representedObject as? String) == cur }) {
                popup.selectItem(at: i)
            } else {
                popup.addItem(withTitle: "연결 안 됨 (저장된 장치)"); popup.lastItem?.representedObject = cur
                popup.selectItem(at: popup.numberOfItems - 1)
            }
        }
    }

    private func chosenSpeaker() -> OutputDevice? {
        let uid = defaults.string(forKey: K.speaker) ?? ""
        if let d = outputDevices().first(where: { $0.uid == uid }) { return d }
        if let d = defaultOutput(), d.transport != kAudioDeviceTransportTypeVirtual,
           d.transport != kAudioDeviceTransportTypeAggregate { return d }
        return speakerDevices().first
    }

    private func fillSpeakers() {
        spkPopup.removeAllItems()
        spkPopup.addItem(withTitle: "지금 쓰는 출력 그대로"); spkPopup.lastItem?.representedObject = ""
        for d in speakerDevices() { spkPopup.addItem(withTitle: d.name); spkPopup.lastItem?.representedObject = d.uid }
        let cur = defaults.string(forKey: K.speaker) ?? ""
        spkPopup.selectItem(at: spkPopup.itemArray.firstIndex { ($0.representedObject as? String) == cur } ?? 0)
        refreshRouting()
    }

    func refreshRouting() {
        if let d = chosenSpeaker(), let v = deviceVolume(d.id) { volume.isEnabled = true; volume.floatValue = v }
        else { volume.isEnabled = false }
        let out = defaultOutput()?.name ?? "알 수 없음"
        routeStatus.stringValue = routingState() ? "연결됨 — 시스템 출력: \(out)" : "시스템 출력: \(out)"
    }

    /// Editable list: pick a suggested model or type any repo id / local folder.
    private func modelBox(_ key: String, _ presets: [String], restart: Bool) -> NSView {
        let box = NSComboBox()
        box.addItems(withObjectValues: presets)
        box.stringValue = defaults.string(forKey: key) ?? presets[0]
        box.completes = true
        box.widthAnchor.constraint(equalToConstant: 330).isActive = true
        box.target = act { [weak self] s in
            guard let b = s as? NSComboBox else { return }
            let v = b.stringValue.trimmingCharacters(in: .whitespaces)
            guard !v.isEmpty, v != defaults.string(forKey: key) else { return }
            defaults.set(v, forKey: key)
            if restart { self?.onModelChange() }
        }
        box.action = #selector(Act.fire(_:))
        return box
    }

    private func pathRow(_ key: String, folder: Bool) -> NSView {
        let l = text(defaults.string(forKey: key) ?? "", small: true)
        l.lineBreakMode = .byTruncatingMiddle
        l.widthAnchor.constraint(equalToConstant: 200).isActive = true
        let choose = button("변경…") { [weak self] in
            let p = NSOpenPanel()
            p.canChooseDirectories = folder; p.canChooseFiles = !folder; p.canCreateDirectories = true
            if p.runModal() == .OK, let u = p.url {
                defaults.set(u.path, forKey: key); l.stringValue = u.path; self?.onChange()
            }
        }
        let open = button("열기") {
            let path = defaults.string(forKey: key) ?? ""
            if folder { try? FileManager.default.createDirectory(atPath: path, withIntermediateDirectories: true) }
            NSWorkspace.shared.open(URL(fileURLWithPath: path))
        }
        return NSStackView(views: [l, choose, open])
    }

    private func build() {
        grid.translatesAutoresizingMaskIntoConstraints = false
        grid.rowSpacing = 8; grid.columnSpacing = 12

        header("입력")
        for (popup, key) in [(sysPopup, K.systemDevice), (micPopup, K.micDevice)] {
            popup.target = act { [weak self] s in
                let uid = ((s as? NSPopUpButton)?.selectedItem?.representedObject as? String) ?? ""
                defaults.set(uid, forKey: key); self?.onChange()
            }
            popup.action = #selector(Act.fire(_:))
            popup.widthAnchor.constraint(equalToConstant: 230).isActive = true
        }
        for m in [sysMeter, micMeter] {
            m.levelIndicatorStyle = .continuousCapacity; m.minValue = 0; m.maxValue = 1
            m.widthAnchor.constraint(equalToConstant: 70).isActive = true
        }
        fillDevices()
        spkPopup.target = act { [weak self] s in
            defaults.set(((s as? NSPopUpButton)?.selectedItem?.representedObject as? String) ?? "", forKey: K.speaker)
            self?.refreshRouting(); self?.onChange()
        }
        spkPopup.action = #selector(Act.fire(_:))
        spkPopup.widthAnchor.constraint(equalToConstant: 230).isActive = true
        volume.minValue = 0; volume.maxValue = 1
        volume.target = act { [weak self] s in
            if let d = self?.chosenSpeaker(), let v = (s as? NSSlider)?.floatValue { setDeviceVolume(d.id, v) }
        }
        volume.action = #selector(Act.fire(_:))
        volume.widthAnchor.constraint(equalToConstant: 220).isActive = true
        routeStatus.font = .systemFont(ofSize: 11); routeStatus.textColor = .secondaryLabelColor
        row("상대 소리 (번역함)", NSStackView(views: [sysPopup, sysMeter]))
        row("내 마이크 (받아쓰기만)", NSStackView(views: [micPopup, micMeter]))
        row("", text("상대 소리에는 BlackHole을 고릅니다. 입력 장치를 바꾸면 듣는 중에도 바로 적용됩니다.", small: true))
        row("", check(K.micGate, "상대가 말하는 동안 잡힌 내 마이크 소리는 버림"))
        row("", check(K.diarize, "상대 소리에서 말하는 사람을 자동으로 구분 (화자 1, 화자 2 …)"))
        row("들을 스피커", spkPopup)
        row("스피커 볼륨", volume)
        row("", check(K.autoRoute, "시작할 때 소리 연결을 자동으로 맞춤 (스피커 + BlackHole 동시 출력)"))
        row("", routeStatus)
        row("", text("켜면 시작할 때 다중 출력 장치를 만들어 시스템 출력으로 고르고, 정지하면 원래 출력으로 되돌립니다.\n연결 중에는 키보드 볼륨 키가 듣지 않으니 위 볼륨 막대를 쓰세요.", small: true))
        row("말 끝 판단", slider(K.endpointMs, 250, 800, step: 50) { String(format: "%.2f초", $0 / 1000) })
        row("", text("쉼이 이 길이를 넘으면 한 문장이 끝난 것으로 봅니다. 다음 시작부터 적용됩니다.", small: true))

        header("모델")
        row("음성 인식", modelBox(K.asrModel, ["mlx-community/Qwen3-ASR-1.7B-4bit", "mlx-community/Qwen3-ASR-1.7B-8bit", "mlx-community/parakeet-tdt-0.6b-v3"], restart: true))
        row("번역", modelBox(K.mtModel, ["mlx-community/Hy-MT2-1.8B-4bit", "mlx-community/Hy-MT2-1.8B-8bit", "mlx-community/Hy-MT2-7B-4bit"], restart: true))
        row("회의록", modelBox(K.minutesModel, ["mlx-community/gemma-4-26b-a4b-it-4bit", "mlx-community/Qwen3.5-4B-4bit"], restart: false))
        row("", check(K.keepLoaded, "정지한 뒤에도 모델을 메모리에 유지 (다음 시작이 빠름, 약 3 GB 계속 사용)"))
        row("", text("목록에서 고르거나, Hugging Face 모델 이름 또는 폴더 경로를 직접 적고 Return을 누릅니다.\n이 맥에 없는 모델은 먼저 받아야 합니다: install/download_models.py --model 모델이름", small: true))

        header("자막 창")
        row("번역 글자 크기", slider(K.koSize, 14, 40, step: 1) { String(format: "%.0f", $0) })
        row("원문 글자 크기", slider(K.srcSize, 10, 28, step: 1) { String(format: "%.0f", $0) })
        row("배경 불투명도", slider(K.opacity, 0.2, 1, step: 0.05) { String(format: "%.0f%%", $0 * 100) })
        row("창 너비", slider(K.width, 500, 1800, step: 50) { String(format: "%.0f", $0) })
        let rowsPopup = NSPopUpButton()
        for n in 1...6 { rowsPopup.addItem(withTitle: "\(n)문장") }
        rowsPopup.selectItem(at: max(0, min(5, defaults.integer(forKey: K.rows) - 1)))
        rowsPopup.target = act { [weak self] s in
            defaults.set(((s as? NSPopUpButton)?.indexOfSelectedItem ?? 2) + 1, forKey: K.rows); self?.onChange()
        }
        rowsPopup.action = #selector(Act.fire(_:))
        row("표시할 문장 수", rowsPopup)
        row("", check(K.showSource, "영어 원문도 표시"))
        row("", check(K.showMine, "내 발화도 표시"))
        row("", check(K.hideFromSharing, "화면 공유·녹화에서 자막 창 숨김"))
        row("", check(K.clickThrough, "자막 창을 클릭이 통과하게 함 (끄면 끌어서 옮길 수 있음)"))

        header("기록과 용어집")
        row("기록 폴더", pathRow(K.sessionsDir, folder: true))
        row("용어집 파일", pathRow(K.glossary, folder: false))
        row("", text("한 줄에 단어 하나(인식 힌트). ‘단어<탭>번역어’로 적으면 번역어도 고정됩니다. 다음 시작부터 적용.", small: true))
        row("", check(K.autoMinutes, "정지하면 회의록을 자동으로 만듦"))
        row("", check(K.suggestTerms, "정지하면 기록에서 용어집에 넣을 단어를 찾아 제안"))

        header("단축키")
        row("시작 / 정지", text("⌃⌥C"))
        row("자막 창 보이기 / 숨기기", text("⌃⌥O"))
        row("화면 공유 숨김 켜기 / 끄기", text("⌃⌥H"))
        row("한글 → 영어 번역 창", text("⌃⌥T"))

        grid.column(at: 0).xPlacement = .trailing
        let content = window.contentView!
        content.addSubview(grid)
        NSLayoutConstraint.activate([
            grid.topAnchor.constraint(equalTo: content.topAnchor, constant: 20),
            grid.leadingAnchor.constraint(equalTo: content.leadingAnchor, constant: 20),
            grid.trailingAnchor.constraint(lessThanOrEqualTo: content.trailingAnchor, constant: -20),
            grid.bottomAnchor.constraint(equalTo: content.bottomAnchor, constant: -20),
        ])
    }

    func show() {
        fillDevices(); fillSpeakers()
        window.layoutIfNeeded()
        window.setContentSize(window.contentView!.fittingSize)
        if !window.isVisible { window.center() }
        NSApp.activate(ignoringOtherApps: true)
        window.makeKeyAndOrderFront(nil)
        timer?.invalidate()
        timer = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { [weak self] _ in
            guard let self else { return }
            let (a, b) = self.levels()
            self.sysMeter.doubleValue = Double(min(1, a * 3)); self.micMeter.doubleValue = Double(min(1, b * 3))
            self.tick += 1
            if self.tick % 10 == 0 { self.refreshRouting() }
        }
    }
    func windowWillClose(_ n: Notification) { timer?.invalidate(); timer = nil }
}

// MARK: - App

final class AppDelegate: NSObject, NSApplicationDelegate, NSMenuDelegate {
    private var statusItem: NSStatusItem!
    private let overlay = Overlay()
    private let engine = Engine()
    private let sysCapture = Capture(name: "system"), micCapture = Capture(name: "mic")
    private let settings = SettingsWindow()
    private var ready = false, running = false, wantStart = args.contains("--autostart")
    private var sentences = 0
    private var lastSession: String?
    private var restarts = 0
    private var activeDevices = ""
    private var stateText = "모델을 불러오는 중…"
    private let minutes = MinutesJob()
    private let compose = ComposeWindow()
    private let routing = Routing()
    private var minutesNote = ""
    private let suggest = SuggestJob()
    private let terms = TermsWindow()

    func applicationDidFinishLaunching(_ n: Notification) {
        try? FileManager.default.createDirectory(at: logDir, withIntermediateDirectories: true)
        if installed {               // sessions and logs written by earlier versions were readable by other accounts
            for dir in [logDir.path, defaults.string(forKey: K.sessionsDir) ?? ""] where FileManager.default.fileExists(atPath: dir) {
                try? FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: dir)
            }
        }
        try? FileManager.default.removeItem(at: logURL)
        log("launch installed=\(installed) python=\(pythonPath) engine=\(enginePath) network sandbox=\(sandboxOn)")
        for d in inputDevices() { log("input device \(d.id) \(d.name) uid=\(d.uid)") }
        ensureGlossary()
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        let menu = NSMenu(); menu.delegate = self; statusItem.menu = menu
        updateTitle()
        if args.contains("--suggest-all") { DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { self.suggestAll() } }   // test path
        overlay.panel.orderFrontRegardless()
        settings.onChange = { [weak self] in self?.prefsChanged() }
        settings.routingState = { [weak self] in self?.routing.connected ?? false }
        settings.onModelChange = { [weak self] in self?.modelChanged() }
        settings.levels = { [weak self] in (self?.sysCapture.level ?? 0, self?.micCapture.level ?? 0) }
        HotKeys.install()
        HotKeys.register(1, key: kVK_ANSI_C) { [weak self] in self?.toggleRun() }
        HotKeys.register(2, key: kVK_ANSI_O) { [weak self] in self?.toggleOverlay() }
        HotKeys.register(3, key: kVK_ANSI_H) { [weak self] in self?.toggleHide() }
        HotKeys.register(4, key: kVK_ANSI_T) { [weak self] in self?.openCompose() }
        compose.send = { [weak self] id, text in
            guard let self else { return }
            if self.ready {
                self.engine.control(["cmd": "translate", "id": id, "text": text]); self.unloadLater()
            } else {
                self.pendingCompose = (id, text); self.compose.engineUnavailable()
                if !self.engine.isOn { self.startEngine() }
            }
        }
        if args.contains("--open-compose") { compose.show() }
        if args.contains("--open-settings") { settings.show() }

        engine.onEvent = { [weak self] ev in self?.handle(ev) }
        engine.onExit = { [weak self] code in self?.engineExited(code) }
        // Models take about 3 GB, so they are loaded when a session starts and dropped when it ends.
        if wantStart || argValue("--play-file") != nil || argValue("--test-compose") != nil || defaults.bool(forKey: K.keepLoaded) {
            startEngine()
        } else {
            setState("대기 중 — ⌃⌥C 또는 메뉴바 ‘자막’에서 시작")
        }
    }

    private func ensureGlossary() {
        let path = defaults.string(forKey: K.glossary) ?? ""
        guard !FileManager.default.fileExists(atPath: path) else { return }
        try? FileManager.default.createDirectory(at: URL(fileURLWithPath: path).deletingLastPathComponent(), withIntermediateDirectories: true)
        try? "# 한 줄에 하나씩 적습니다.\n#   단어만 적으면: 음성 인식 힌트로만 씁니다.  예) Kubernetes\n#   단어<탭>번역어: 인식 힌트 + 번역어 고정.    예) soft power\t소프트 파워\n"
            .write(toFile: path, atomically: true, encoding: .utf8)
    }

    private func startEngine() {
        ready = false
        setState("모델을 불러오는 중…")
        do { try engine.start() } catch {
            log("engine start failed: \(error)")
            setState("엔진을 시작하지 못했습니다 (설치 확인 필요)")
        }
    }

    private var pendingCompose: (Int, String)?
    private var unloadTimer: Timer?
    /// Drops the models from memory when nothing is using them.
    private func unloadEngine() {
        unloadTimer?.invalidate(); unloadTimer = nil
        guard engine.isOn, !running, !wantStart, pendingCompose == nil, !defaults.bool(forKey: K.keepLoaded) else { return }
        engine.unload(); ready = false
        log("engine unloaded (memory released)")
    }
    private func unloadLater(_ seconds: Double = 90) {
        unloadTimer?.invalidate()
        unloadTimer = Timer.scheduledTimer(withTimeInterval: seconds, repeats: false) { [weak self] _ in self?.unloadEngine() }
    }

    private var playedFile = false
    private var modelPending = false
    private func modelChanged() {
        if running { modelPending = true; return }           // applied when the session stops
        modelPending = false
        guard engine.isOn else { return }                    // not loaded: the next start uses the new model
        ready = false
        setState("모델을 바꾸는 중…")
        do { try engine.restart() } catch { setState("엔진을 시작하지 못했습니다") }
    }

    private func engineExited(_ code: Int32) {
        log("engine exited with \(code)")
        let wasRunning = running
        playRun += 1
        stopCaptures(); running = false; ready = false
        routing.disconnect()
        if restarts < 3 {
            restarts += 1
            wantStart = wasRunning                          // was listening: pick up again as soon as the models are back
            setState("엔진이 멈춰 다시 시작합니다…")
            DispatchQueue.main.asyncAfter(deadline: .now() + 1) { [weak self] in self?.startEngine() }
        } else {
            setState("엔진이 반복해서 멈춥니다. \(engineLogURL.path)를 확인해 주세요")
        }
        updateTitle()
    }

    private func setState(_ s: String) { stateText = s; overlay.setStatus(s) }
    private func updateTitle() { statusItem.button?.title = running ? "● 자막" : "자막" }

    // MARK: engine events

    private func handle(_ ev: [String: Any]) {
        guard let type = ev["type"] as? String else { return }
        let id = ev["sid"] as? Int ?? 0
        let mine = (ev["stream"] as? Int ?? 0) == 1
        switch type {
        case "ready":
            ready = true
            log("engine ready asr=\(ev["asr"] ?? "") mt=\(ev["mt"] ?? "")")
            setState("대기 중 — ⌃⌥C 또는 메뉴바 ‘자막’에서 시작")
            if wantStart || (argValue("--play-file") != nil && !playedFile) { wantStart = false; playedFile = true; toggleRun() }
            if let (id, text) = pendingCompose { pendingCompose = nil; engine.control(["cmd": "translate", "id": id, "text": text]); unloadLater() }
            if let t = argValue("--test-compose") { engine.control(["cmd": "translate", "id": 0, "text": t]) }
        case "session":
            log("session \(ev["dir"] ?? "")")
        case "compose_delta":
            compose.update(ev["id"] as? Int ?? 0, ev["text"] as? String ?? "", done: false)
        case "compose_done":
            compose.update(ev["id"] as? Int ?? 0, ev["text"] as? String ?? "", done: true)
            log("compose_done \(ev["sec"] ?? "") \(ev["text"] ?? "")")
        case "lag":
            let sec = ev["seconds"] as? Double ?? 0
            log("lag \(sec) waiting=\(ev["waiting"] ?? 0)")
            if running { setState(String(format: "처리가 말보다 %.0f초 늦고 있습니다 — 더 가벼운 모델을 권합니다", sec)) }
        case "note", "fatal":
            log("\(type) \(ev["message"] ?? "")")
            if type == "fatal" { restarts = 3; setState(ev["message"] as? String ?? "엔진 오류") }
        case "partial":
            overlay.setSource(id, ev["src"] as? String ?? "", provisional: true, mine: mine)
        case "final":
            let src = ev["src"] as? String ?? ""
            overlay.setSource(id, src, provisional: false, mine: mine, speaker: ev["speaker"] as? Int ?? 0)
            if mine { sentences += 1 }
            log("final \(id) \(mine ? "mic" : "sys") \(src)")
        case "drop":
            overlay.drop(id)
        case "trans_delta":
            overlay.setTranslation(id, ev["text"] as? String ?? "")
        case "trans_done":
            overlay.setTranslation(id, ev["text"] as? String ?? "")
            sentences += 1
            log("trans_done \(id) latency=\(ev["latency"] ?? "?") \(ev["text"] ?? "")")
        case "session_end":
            lastSession = ev["dir"] as? String
            let n = ev["sentences"] as? Int ?? 0
            log("session_end \(lastSession ?? "") sentences=\(n)")
            if !running {
                overlay.clear()
                setState(n > 0 ? "기록을 저장했습니다 (\(n)문장) — 메뉴에서 ‘최근 기록 열기’" : "대기 중 — ⌃⌥C 또는 메뉴바 ‘자막’에서 시작")
            }
            if modelPending && !running { modelChanged() }
            if n > 0 && (defaults.bool(forKey: K.autoMinutes) || args.contains("--auto-minutes")) { makeMinutes() }
            if !running { unloadEngine() }
            if n > 0 && !running && defaults.bool(forKey: K.suggestTerms), let d = lastSession { startSuggest([d], asked: false) }
        default: break
        }
    }

    // MARK: start / stop

    private func deviceID(_ uid: String) -> AudioDeviceID?? {
        if uid.isEmpty { return .some(nil) }                       // system default input
        guard let d = inputDevices().first(where: { $0.uid == uid }) else { return nil }
        return .some(d.id)
    }

    private func startCaptures() -> String? {
        let sysUID = defaults.string(forKey: K.systemDevice) ?? ""
        let micUID = defaults.string(forKey: K.micDevice) ?? "none"
        guard let sysDev = deviceID(sysUID) else { return "상대 소리 입력 장치가 연결되어 있지 않습니다 (설정에서 확인)" }
        sysCapture.sink = { [weak self] p, c in self?.engine.send(p, count: c, stream: 0) }
        do { try sysCapture.start(device: sysDev) } catch {
            log("system capture failed: \(error)"); return "상대 소리 입력 장치를 열지 못했습니다"
        }
        let sameDevice = micUID == sysUID || (sysUID.isEmpty && micUID == defaultInputUID())
        if micUID != "none" && !sameDevice {
            if let micDev = deviceID(micUID) {
                micCapture.sink = { [weak self] p, c in self?.engine.send(p, count: c, stream: 1) }
                do { try micCapture.start(device: micDev) } catch { log("mic capture failed: \(error)") }
            } else { log("mic device not connected") }
        }
        activeDevices = sysUID + "|" + micUID
        return nil
    }

    private func stopCaptures() { sysCapture.stop(); micCapture.stop() }

    private func sessionConfig() -> [String: Any] {
        ["cmd": "start",
         "sessions_dir": defaults.string(forKey: K.sessionsDir) ?? "",
         "glossary": defaults.string(forKey: K.glossary) ?? "",
         "endpoint_ms": defaults.double(forKey: K.endpointMs),
         "mic_gate": defaults.bool(forKey: K.micGate),
         "diarize": defaults.bool(forKey: K.diarize)]
    }

    private func begin() {
        overlay.clear(); sentences = 0
        engine.control(sessionConfig())
        if let f = argValue("--play-file") {                        // test path: no input device, no permission
            playFile(f, into: { [weak self] p, c in self?.engine.send(p, count: c, stream: 0) }) { [weak self] in
                DispatchQueue.main.asyncAfter(deadline: .now() + 5) { if self?.running == true { self?.toggleRun() } }
            }
            if let m = argValue("--play-mic-file") {
                playFile(m, into: { [weak self] p, c in self?.engine.send(p, count: c, stream: 1) }) {}
            }
        } else {
            var routeProblem: String?
            if defaults.bool(forKey: K.autoRoute) || args.contains("--auto-route") {
                let loop = defaults.string(forKey: K.systemDevice) ?? ""
                routeProblem = routing.connect(speakerUID: defaults.string(forKey: K.speaker) ?? "",
                                               loopbackUID: argValue("--route-loopback") ?? loop)
                if let r = routeProblem { log("routing: \(r)") }
            }
            if let problem = startCaptures() ?? routeProblem {
                stopCaptures(); routing.disconnect()
                engine.control(["cmd": "stop"])
                setState(problem); return
            }
        }
        running = true
        setState("듣는 중…")
        updateTitle()
        log("session begin")
    }

    @objc func toggleRun() {
        guard ready else {
            wantStart.toggle()
            if wantStart && !engine.isOn { startEngine() }
            return
        }
        unloadTimer?.invalidate(); unloadTimer = nil
        if running {
            stopCaptures(); running = false
            routing.disconnect()
            engine.control(["cmd": "stop"])
            updateTitle()
            log("session stop requested")
            return
        }
        if argValue("--play-file") != nil { begin(); return }
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized: begin()
        case .notDetermined:
            setState("입력 장치 사용 허용을 기다리는 중…")
            AVCaptureDevice.requestAccess(for: .audio) { ok in
                DispatchQueue.main.async { [weak self] in
                    log("microphone access \(ok)")
                    if ok { self?.begin() } else { self?.setState("입력 장치 사용이 허용되지 않았습니다 (시스템 설정 › 개인정보 보호 › 마이크)") }
                }
            }
        default:
            setState("입력 장치 사용이 허용되지 않았습니다 (시스템 설정 › 개인정보 보호 › 마이크)")
        }
    }

    private func prefsChanged() {
        overlay.applyPrefs(); compose.applyPrefs()
        let now = (defaults.string(forKey: K.systemDevice) ?? "") + "|" + (defaults.string(forKey: K.micDevice) ?? "none")
        if running && argValue("--play-file") == nil && now != activeDevices {      // switch devices without ending the session
            stopCaptures()
            if let problem = startCaptures() { log("device switch failed: \(problem)") }
        }
    }

    // MARK: menu

    func menuNeedsUpdate(_ m: NSMenu) {
        m.removeAllItems()
        let state = m.addItem(withTitle: running ? "듣는 중 · \(sentences)문장" : stateText, action: nil, keyEquivalent: "")
        state.isEnabled = false
        m.addItem(.separator())
        add(m, running ? "정지하고 기록 저장" : "시작", #selector(toggleRun), "⌃⌥C")
        add(m, "자막 창 표시", #selector(toggleOverlay), "⌃⌥O").state = overlay.panel.isVisible ? .on : .off
        add(m, "화면 공유에서 숨김", #selector(toggleHide), "⌃⌥H").state = defaults.bool(forKey: K.hideFromSharing) ? .on : .off
        m.addItem(.separator())
        deviceMenu(m, "상대 소리", key: K.systemDevice, first: ("시스템 기본 입력", ""), devices: inputDevices().map { ($0.name, $0.uid) })
        deviceMenu(m, "내 마이크", key: K.micDevice, first: ("사용 안 함", "none"), devices: inputDevices().map { ($0.name, $0.uid) })
        deviceMenu(m, "들을 스피커", key: K.speaker, first: ("지금 쓰는 출력 그대로", ""), devices: speakerDevices().map { ($0.name, $0.uid) })
        m.addItem(.separator())
        add(m, "한글 → 영어 번역…", #selector(openCompose), "⌃⌥T")
        m.addItem(.separator())
        add(m, "최근 기록 열기", #selector(openLast), nil).isEnabled = lastSession != nil
        if minutes.running {
            add(m, "회의록 만드는 중… \(minutesNote) (누르면 취소)", #selector(cancelMinutes), nil)
        } else {
            add(m, "최근 기록으로 회의록 만들기", #selector(makeMinutes), nil).isEnabled = lastSession != nil
            add(m, "다른 기록으로 회의록 만들기…", #selector(pickMinutes), nil)
        }
        add(m, "기록 폴더 열기", #selector(openFolder), nil)
        add(m, "용어집 열기", #selector(openGlossary), nil)
        add(m, suggest.running ? "용어를 찾는 중…" : "지난 기록에서 용어 찾기…", #selector(suggestAll), nil).isEnabled = !suggest.running
        m.addItem(.separator())
        add(m, "설정…", #selector(openSettings), nil)
        add(m, "종료", #selector(quit), nil)
    }

    /// Submenu that shows the current choice in its title and switches the device on click.
    private func deviceMenu(_ m: NSMenu, _ title: String, key: String, first: (String, String), devices: [(String, String)]) {
        let current = defaults.string(forKey: key) ?? first.1
        let all = [first] + devices
        let name = all.first { $0.1 == current }?.0 ?? "연결 안 됨"
        let item = m.addItem(withTitle: "\(title): \(name)", action: nil, keyEquivalent: "")
        let sub = NSMenu()
        for (label, uid) in all {
            let it = sub.addItem(withTitle: label, action: #selector(pickDevice(_:)), keyEquivalent: "")
            it.target = self; it.representedObject = [key, uid]; it.state = uid == current ? .on : .off
        }
        item.submenu = sub
    }
    @objc func pickDevice(_ sender: NSMenuItem) {
        guard let pair = sender.representedObject as? [String], pair.count == 2 else { return }
        defaults.set(pair[1], forKey: pair[0])
        prefsChanged()                                    // switches the capture devices right away while listening
        log("device \(pair[0]) -> \(pair[1])")
    }

    @discardableResult
    private func add(_ m: NSMenu, _ title: String, _ sel: Selector, _ hint: String?) -> NSMenuItem {
        let it = m.addItem(withTitle: hint == nil ? title : "\(title)    \(hint!)", action: sel, keyEquivalent: "")
        it.target = self
        return it
    }

    @objc func toggleOverlay() {
        if overlay.panel.isVisible { overlay.panel.orderOut(nil) } else { overlay.panel.orderFrontRegardless() }
    }
    @objc func toggleHide() {
        defaults.set(!defaults.bool(forKey: K.hideFromSharing), forKey: K.hideFromSharing)
        overlay.applyPrefs(); compose.applyPrefs(); terms.applyPrefs()
        log("hideFromSharing \(defaults.bool(forKey: K.hideFromSharing))")
    }
    @objc func openLast() {
        if let d = lastSession { NSWorkspace.shared.open(URL(fileURLWithPath: d).appendingPathComponent("transcript.md")) }
    }
    @objc func makeMinutes() { if let d = lastSession { startMinutes(d) } }
    @objc func pickMinutes() {
        let p = NSOpenPanel()
        p.canChooseDirectories = true; p.canChooseFiles = false
        p.directoryURL = URL(fileURLWithPath: defaults.string(forKey: K.sessionsDir) ?? "")
        p.message = "회의록을 만들 기록 폴더를 고르세요"
        NSApp.activate(ignoringOtherApps: true)
        if p.runModal() == .OK, let u = p.url { startMinutes(u.path) }
    }
    @objc func cancelMinutes() { minutes.cancel() }
    private func startMinutes(_ dir: String) {
        guard !minutes.running else { return }
        guard FileManager.default.fileExists(atPath: dir + "/transcript.jsonl") else {
            setState("이 폴더에는 기록(transcript.jsonl)이 없습니다"); return
        }
        minutesNote = ""
        log("minutes start \(dir)")
        if !running { setState("회의록을 만드는 중…") }
        minutes.run(session: dir, model: defaults.string(forKey: K.minutesModel) ?? "", progress: { [weak self] a, b in
            self?.minutesNote = "\(a)/\(b)"
        }, finish: { [weak self] path, message in
            guard let self else { return }
            if let path {
                if !self.running { self.setState("회의록을 만들었습니다") }
                if !args.contains("--no-open") { NSWorkspace.shared.open(URL(fileURLWithPath: path)) }
            } else if !self.running {
                self.setState(message.isEmpty ? "회의록을 만들지 못했습니다 (\(minutesLogURL.path) 확인)" : message)
            }
        })
    }
    @objc func openFolder() {
        let p = defaults.string(forKey: K.sessionsDir) ?? ""
        try? FileManager.default.createDirectory(atPath: p, withIntermediateDirectories: true)
        NSWorkspace.shared.open(URL(fileURLWithPath: p))
    }
    @objc func openGlossary() {
        ensureGlossary()
        let u = URL(fileURLWithPath: defaults.string(forKey: K.glossary) ?? "")
        let textEdit = URL(fileURLWithPath: "/System/Applications/TextEdit.app")
        NSWorkspace.shared.open([u], withApplicationAt: textEdit, configuration: NSWorkspace.OpenConfiguration())
    }
    /// Every saved session in the sessions folder, newest last.
    @objc func suggestAll() {
        let root = defaults.string(forKey: K.sessionsDir) ?? ""
        let dirs = ((try? FileManager.default.contentsOfDirectory(atPath: root)) ?? []).sorted().map { root + "/" + $0 }
            .filter { FileManager.default.fileExists(atPath: $0 + "/transcript.jsonl") }
        if dirs.isEmpty { setState("저장된 기록이 없습니다"); return }
        startSuggest(dirs, asked: true)
    }
    private func startSuggest(_ dirs: [String], asked: Bool) {
        guard !suggest.running else { return }
        ensureGlossary()
        let glossary = defaults.string(forKey: K.glossary) ?? ""
        log("suggest start sessions=\(dirs.count)")
        if asked && !running { setState("기록에서 용어를 찾는 중…") }
        suggest.run(sessions: dirs, glossary: glossary, model: defaults.string(forKey: K.mtModel) ?? "") { [weak self] items in
            guard let self else { return }
            guard let items else {
                if asked && !self.running { self.setState("용어를 찾지 못했습니다 (\(suggestLogURL.path) 확인)") }
                return
            }
            if items.isEmpty {
                if asked && !self.running { self.setState("새로 제안할 용어가 없습니다") }
                return
            }
            self.terms.saved = { [weak self] n in
                guard let self, !self.running else { return }
                self.setState(n > 0 ? "용어 \(n)개를 용어집에 넣었습니다 — 다음 시작부터 적용" : "용어집은 그대로입니다")
            }
            self.terms.show(items, glossary: glossary)
            if args.contains("--terms-accept") { DispatchQueue.main.asyncAfter(deadline: .now() + 4) { self.terms.add() } }   // test path
        }
    }
    @objc func openSettings() { settings.show() }
    @objc func openCompose() { compose.show() }
    private func blackHoleUID() -> String {
        outputDevices().first { $0.name.localizedCaseInsensitiveContains("BlackHole") }?.uid ?? ""
    }
    @objc func quit() { NSApp.terminate(nil) }

    func applicationWillTerminate(_ n: Notification) {
        stopCaptures()
        routing.disconnect()
        engine.shutdown()            // closing the pipe makes the engine save the open session
        engine.waitForExit(6)
    }
}

signal(SIGPIPE, SIG_IGN)
umask(0o077)                 // logs, glossary and everything the engine writes: this user only
registerDefaults()
chooseInitialDevices()
let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.accessory)
app.run()
