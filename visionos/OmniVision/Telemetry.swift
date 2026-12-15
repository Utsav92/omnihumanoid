import Foundation
import Observation

struct Detection: Decodable, Identifiable { let label: String; let pos: [Double]; let conf: Double; var id: String { label + pos.map { String($0) }.joined() } }
struct TaskEvent: Decodable, Identifiable { let t: Double; let kind: String; let node: String; let detail: String; var id: String { "\(t)\(kind)\(node)" } }
struct PlanStep: Decodable, Identifiable { let skill: String; let success: String; let recovery: String; var id: String { skill + success } }
struct PlanInfo: Decodable { let instruction: String; let clarification: String?; let steps: [PlanStep] }

struct Frame: Decodable {
    let t: Double
    let status: String
    let estop: Bool
    let reason: String
    let bodies: [String: [Double]]
    let objects: [String: [Double]]
    let detections: [Detection]
    let events: [TaskEvent]
    let wrist_force: [Double]
    let grip: Double
    let plan: PlanInfo?
}

/// Receives live simulation state from the FastAPI backend. Nothing is simulated on the headset.
@Observable @MainActor
final class TelemetryClient {
    var frame: Frame?
    var connected = false
    var host = "localhost:8000"
    var lastError: String?
    private var task: URLSessionWebSocketTask?

    func connect() {
        disconnect()
        guard let url = URL(string: "ws://\(host)/ws") else { return }
        let t = URLSession.shared.webSocketTask(with: url)
        t.maximumMessageSize = 16 * 1024 * 1024
        task = t; t.resume(); connected = true; receive()
    }
    func disconnect() { task?.cancel(with: .goingAway, reason: nil); task = nil; connected = false }

    private func receive() {
        task?.receive { [weak self] result in
            Task { @MainActor in
                guard let self else { return }
                switch result {
                case .success(let msg):
                    if case .string(let s) = msg, let d = s.data(using: .utf8) {
                        do { self.frame = try JSONDecoder().decode(Frame.self, from: d) } catch { self.lastError = "decode: \(error)" }
                    }
                    self.receive()
                case .failure(let e):
                    self.connected = false; self.lastError = e.localizedDescription
                }
            }
        }
    }

    func send(_ obj: [String: Any]) {
        guard let d = try? JSONSerialization.data(withJSONObject: obj), let s = String(data: d, encoding: .utf8) else { return }
        task?.send(.string(s)) { _ in }
    }
    func instruct(_ text: String) { send(["type": "instruction", "text": text]) }
    func estop() { send(["type": "estop"]) }
    func reset() { send(["type": "reset"]) }
}
