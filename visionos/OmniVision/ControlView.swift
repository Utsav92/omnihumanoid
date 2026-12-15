import SwiftUI
import Speech

struct ControlView: View {
    @Environment(TelemetryClient.self) private var client
    @Environment(DemoRecorder.self) private var rec
    @Environment(\.openImmersiveSpace) private var openSpace
    @Environment(\.dismissImmersiveSpace) private var dismissSpace
    @State private var instruction = "pick up the blue bottle and put it on the plate"
    @State private var immersive = false
    @State private var listening = false
    @State private var heard = ""

    var body: some View {
        @Bindable var client = client
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                HStack {
                    Text("OmniHumanoid").font(.title.bold())
                    Spacer()
                    Label(client.connected ? "backend connected" : "offline", systemImage: client.connected ? "circle.fill" : "circle")
                        .foregroundStyle(client.connected ? .green : .red)
                }
                HStack { TextField("backend host", text: $client.host).textFieldStyle(.roundedBorder)
                    Button("Connect") { client.connect() } }
                if let f = client.frame {
                    HStack(spacing: 18) {
                        Text("t = \(f.t, specifier: "%.1f") s"); Text("status: \(f.status)")
                        Text(f.estop ? "E-STOP: \(f.reason)" : "safety ok").foregroundStyle(f.estop ? .red : .green)
                    }
                }
                Divider()
                Text("Command").font(.headline)
                TextField("instruction", text: $instruction).textFieldStyle(.roundedBorder)
                HStack {
                    Button("Run task") { client.instruct(instruction) }.buttonStyle(.borderedProminent)
                    Button(listening ? "Stop listening" : "Voice command") { toggleVoice() }
                    Button("Reset") { client.reset() }
                    Button("E-STOP", role: .destructive) { client.estop() }
                }
                if !heard.isEmpty { Text("heard: \(heard)").font(.caption) }
                Divider()
                Button(immersive ? "Leave immersive view" : "Enter immersive view") {
                    Task {
                        if immersive { await dismissSpace(); immersive = false }
                        else if case .opened = await openSpace(id: "robot") { immersive = true; Task { await rec.startHandTracking() } }
                    }
                }.buttonStyle(.borderedProminent)
                Divider()
                Text("Demonstration recording").font(.headline)
                Text("Input source: \(rec.source)").font(.caption).foregroundStyle(DemoRecorder.handTrackingSupported ? .green : .orange)
                if !DemoRecorder.handTrackingSupported {
                    HStack { Text("x"); Slider(value: Binding(get: { Double(rec.simulated.x) }, set: { rec.simulated.x = Float($0); rec.pushSimulated() }), in: -0.5...0.8) }
                    HStack { Text("y"); Slider(value: Binding(get: { Double(rec.simulated.y) }, set: { rec.simulated.y = Float($0); rec.pushSimulated() }), in: 0.4...1.6) }
                    HStack { Text("z"); Slider(value: Binding(get: { Double(rec.simulated.z) }, set: { rec.simulated.z = Float($0); rec.pushSimulated() }), in: -1.0...0.0) }
                }
                HStack { Button(rec.recording ? "Stop" : "Record") { rec.toggle() }; Text("\(rec.samples.count) samples") }
                Divider()
                if let f = client.frame {
                    Text("Task").font(.headline)
                    if let p = f.plan { ForEach(p.steps) { s in Text("• \(s.skill) — ok when: \(s.success)").font(.caption) } }
                    ForEach(f.events.suffix(8)) { e in
                        HStack { Text(String(format: "%.1fs", e.t)).foregroundStyle(.secondary); Text(e.kind).foregroundStyle(e.kind == "failure" || e.kind == "abort" ? .red : e.kind == "recovery" ? .orange : .green); Text(e.node); Text(e.detail).foregroundStyle(.secondary) }.font(.caption)
                    }
                    Text("Detections").font(.headline)
                    ForEach(f.detections) { d in Text("\(d.label)  \(d.pos.map { String(format: "%.2f", $0) }.joined(separator: ", "))  c=\(d.conf, specifier: "%.2f")").font(.caption) }
                    Text("wrist force (simulated): \(f.wrist_force.prefix(3).map { String(format: "%.0f", $0) }.joined(separator: ", ")) N").font(.caption)
                }
                if let e = client.lastError { Text(e).font(.caption2).foregroundStyle(.secondary) }
                Text("Simulation only. Tactile and force values are simulated, not hardware measurements.").font(.caption2).foregroundStyle(.secondary)
            }.padding(24)
        }
        .onAppear { client.connect() }
    }

    // Speech recognition: works on device; the Simulator may not provide a microphone, in which case typing is used.
    @State private var recognizer = SFSpeechRecognizer()
    @State private var engine = AVAudioEngineBox()
    private func toggleVoice() {
        if listening { engine.stop(); listening = false; if !heard.isEmpty { instruction = heard; client.instruct(heard) }; return }
        SFSpeechRecognizer.requestAuthorization { st in
            guard st == .authorized else { return }
            Task { @MainActor in
                listening = true
                engine.start(recognizer: recognizer) { text in heard = text } failure: { listening = false; heard = "(voice input unavailable here — type the command)" }
            }
        }
    }
}
