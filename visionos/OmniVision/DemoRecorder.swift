import Foundation
import Observation
import simd

#if os(visionOS)
import ARKit
#endif

/// Records hand/reach demonstrations. On a physical Vision Pro the samples come from ARKit hand tracking.
/// In the Simulator ARKit hand tracking is unavailable, so a SIMULATED input source (on-screen sliders) is used and flagged.
@Observable @MainActor
final class DemoRecorder {
    struct Sample: Codable { let t: Double; let x: Float; let y: Float; let z: Float }
    var recording = false
    var samples: [Sample] = []
    var source: String { Self.handTrackingSupported ? "ARKit hand tracking (device)" : "SIMULATED input (Simulator — not a headset measurement)" }
    var simulated = SIMD3<Float>(0.3, 1.0, -0.5)
    private var start = Date()
    #if os(visionOS)
    private var session: ARKitSession?
    private var provider: HandTrackingProvider?
    #endif

    static var handTrackingSupported: Bool {
        #if os(visionOS)
        return HandTrackingProvider.isSupported
        #else
        return false
        #endif
    }

    func startHandTracking() async {
        #if os(visionOS)
        guard Self.handTrackingSupported else { return }
        let s = ARKitSession(); let p = HandTrackingProvider()
        do {
            _ = await s.requestAuthorization(for: [.handTracking])
            try await s.run([p]); session = s; provider = p
            for await update in p.anchorUpdates where update.anchor.chirality == .right && update.anchor.isTracked {
                guard recording, let tip = update.anchor.handSkeleton?.joint(.indexFingerTip), tip.isTracked else { continue }
                let m = update.anchor.originFromAnchorTransform * tip.anchorFromJointTransform
                push(SIMD3(m.columns.3.x, m.columns.3.y, m.columns.3.z))
            }
        } catch { print("hand tracking failed: \(error)") }
        #endif
    }

    func toggle() { recording.toggle(); if recording { samples = []; start = Date() } }
    func pushSimulated() { if recording { push(simulated) } }
    private func push(_ p: SIMD3<Float>) { samples.append(Sample(t: Date().timeIntervalSince(start), x: p.x, y: p.y, z: p.z)) }
    func exportJSON() -> String { (try? String(data: JSONEncoder().encode(samples), encoding: .utf8)) ?? "[]" }
}
