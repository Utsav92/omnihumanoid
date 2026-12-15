import SwiftUI

@main
struct OmniVisionApp: App {
    @State private var client = TelemetryClient()
    @State private var recorder = DemoRecorder()

    var body: some Scene {
        WindowGroup {
            ControlView().environment(client).environment(recorder)
        }
        .defaultSize(width: 720, height: 780)

        ImmersiveSpace(id: "robot") {
            ImmersiveView().environment(client).environment(recorder)
        }
    }
}
