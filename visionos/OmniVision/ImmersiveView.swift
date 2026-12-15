import SwiftUI
import RealityKit

/// Immersive third-person visualisation of the *live* simulated robot. Body/object poses come from MuJoCo via the backend.
struct ImmersiveView: View {
    @Environment(TelemetryClient.self) private var client
    @Environment(DemoRecorder.self) private var rec
    private static let bones: [(String, String)] = [
        ("pelvis", "torso_link"), ("torso_link", "left_shoulder_pitch_link"), ("torso_link", "right_shoulder_pitch_link"),
        ("left_shoulder_pitch_link", "left_elbow_link"), ("left_elbow_link", "left_wrist_yaw_link"),
        ("right_shoulder_pitch_link", "right_elbow_link"), ("right_elbow_link", "right_wrist_yaw_link"),
        ("pelvis", "left_hip_pitch_link"), ("left_hip_pitch_link", "left_knee_link"), ("left_knee_link", "left_ankle_roll_link"),
        ("pelvis", "right_hip_pitch_link"), ("right_hip_pitch_link", "right_knee_link"), ("right_knee_link", "right_ankle_roll_link")]
    private let root = Entity()
    private let scale: Float = 0.8
    private let origin = SIMD3<Float>(0, 0.0, -1.4)   // robot placed 1.4 m in front of the user

    private func p(_ w: [Double]) -> SIMD3<Float> {
        // MuJoCo: x forward, y left, z up  ->  RealityKit: x right, y up, -z forward
        origin + SIMD3(-Float(w[1]), Float(w[2]), -Float(w[0])) * scale
    }

    var body: some View {
        RealityView { content in
            content.add(root)
            let floor = ModelEntity(mesh: .generatePlane(width: 4, depth: 4), materials: [SimpleMaterial(color: .init(white: 0.2, alpha: 0.6), isMetallic: false)])
            floor.position = origin; root.addChild(floor)
            for (i, _) in Self.bones.enumerated() {
                let e = ModelEntity(mesh: .generateBox(size: [0.025, 0.025, 1]), materials: [SimpleMaterial(color: .systemTeal, isMetallic: true)]); e.name = "bone\(i)"; root.addChild(e)
            }
            for n in ["bottle", "cup", "plate", "box_red", "box_green", "counter", "table"] {
                let (mesh, color): (MeshResource, UIColor) = {
                    switch n {
                    case "bottle": return (.generateCylinder(height: 0.2 * scale, radius: 0.032 * scale), .systemBlue)
                    case "cup": return (.generateCylinder(height: 0.09 * scale, radius: 0.04 * scale), .systemRed)
                    case "plate": return (.generateCylinder(height: 0.01 * scale, radius: 0.09 * scale), .white)
                    case "box_red": return (.generateBox(size: 0.08 * scale), .red)
                    case "box_green": return (.generateBox(size: 0.08 * scale), .green)
                    case "counter": return (.generateBox(width: 0.54 * scale, height: 0.7 * scale, depth: 1.1 * scale), UIColor(white: 0.75, alpha: 0.9))
                    default: return (.generateBox(width: 0.6 * scale, height: 0.7 * scale, depth: 0.6 * scale), .brown)
                    }
                }()
                let e = ModelEntity(mesh: mesh, materials: [SimpleMaterial(color: color, isMetallic: false)]); e.name = n; root.addChild(e)
            }
            let com = ModelEntity(mesh: .generateSphere(radius: 0.02), materials: [SimpleMaterial(color: .yellow, isMetallic: false)]); com.name = "joint"; root.addChild(com)
        } update: { _ in
            guard let f = client.frame else { return }
            for (i, (a, b)) in Self.bones.enumerated() {
                guard let pa = f.bodies[a], let pb = f.bodies[b], let e = root.findEntity(named: "bone\(i)") else { continue }
                let A = p(pa), B = p(pb); let mid = (A + B) / 2; let len = max(simd_length(B - A), 0.001)
                e.position = mid; e.scale = [1, 1, len]; e.look(at: B, from: mid, relativeTo: nil)
            }
            for (n, w) in f.objects {
                guard let e = root.findEntity(named: n) else { continue }
                e.position = p(w)
                if n == "counter" || n == "table" { e.position = p(w) }
            }
            if let pel = f.bodies["pelvis"], let j = root.findEntity(named: "joint") { j.position = p(pel) + [0, 0.05, 0] }
        }
        .task { client.connect() }
    }
}
