import AVFoundation
import Speech

final class AVAudioEngineBox {
    private let engine = AVAudioEngine()
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var task: SFSpeechRecognitionTask?

    func start(recognizer: SFSpeechRecognizer?, onText: @escaping (String) -> Void, failure: @escaping () -> Void) {
        let req = SFSpeechAudioBufferRecognitionRequest(); req.shouldReportPartialResults = true; request = req
        let input = engine.inputNode; let fmt = input.outputFormat(forBus: 0)
        guard fmt.sampleRate > 0 else { failure(); return }
        input.installTap(onBus: 0, bufferSize: 1024, format: fmt) { buf, _ in req.append(buf) }
        do { try engine.start() } catch { failure(); return }
        task = recognizer?.recognitionTask(with: req) { r, e in
            if let r { DispatchQueue.main.async { onText(r.bestTranscription.formattedString) } }
            if e != nil { DispatchQueue.main.async { failure() } }
        }
    }
    func stop() { engine.stop(); engine.inputNode.removeTap(onBus: 0); request?.endAudio(); task?.cancel() }
}
