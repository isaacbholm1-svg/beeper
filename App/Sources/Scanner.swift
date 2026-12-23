import ARKit
import AVFoundation
import CoreImage
import SwiftUI
import Vision

/// One thing on screen.
struct Item: Identifiable, Equatable {
    let id: Int
    var box: CGRect // normalized, upright, top-left origin
    var verdict: Verdict
    var measurement: Measurement?
    var looks: Int
}

/// Extra evidence gathered when an item is tapped.
struct Inspection {
    var picture: UIImage?
    var text: [String] = []
    var barcodes: [String] = []
    var secondOpinion: [String] = []
}

final class Scanner: NSObject, ObservableObject, ARSessionDelegate {
    enum State: Equatable { case loading, running, noCamera, failed(String) }

    @Published private(set) var items: [Item] = []
    @Published private(set) var state = State.loading
    @Published private(set) var calibration: Calibration?
    @Published private(set) var labelCount = 0
    /// How far each box has slid on screen since it was measured, in points.
    @Published private(set) var drift: [Int: CGSize] = [:]

    /// Metres to the nearest obstacle ahead, while the beeper is on.
    @Published private(set) var obstacle: Float?
    @Published var beeping = UserDefaults.standard.object(forKey: "beeping") as? Bool ?? true {
        didSet {
            UserDefaults.standard.set(beeping, forKey: "beeping")
            updateBeeper()
        }
    }

    let session = ARSession()
    let hasLiDAR = ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)
    var viewSize = CGSize.zero

    private let work = DispatchQueue(label: "scanner", qos: .userInitiated)
    private let context = CIContext()
    // Main thread only.
    private let beeper = ProximityBeeper()
    private var lastRange = 0.0
    private var busy = false
    private var lastPass = 0.0
    private var anchors: [Int: (world: SIMD3<Float>, screen: CGPoint)] = [:]
    private var visible = true
    // `work` queue only.
    private var classifier: Classifier?
    private var tracker = Tracker()
    private var latest: CIImage?

    override init() {
        super.init()
        session.delegate = self // called on the main queue
        work.async { [self] in
            do {
                let c = try Classifier()
                classifier = c
                DispatchQueue.main.async {
                    self.calibration = c.calibration
                    self.labelCount = c.vocabulary.labels.count
                    self.start()
                }
            } catch {
                DispatchQueue.main.async { self.state = .failed(error.localizedDescription) }
            }
        }
    }

    private func start() {
        #if targetEnvironment(simulator)
        state = .running
        runDemo()
        #else
        AVCaptureDevice.requestAccess(for: .video) { ok in
            DispatchQueue.main.async {
                self.state = ok ? .running : .noCamera
                if ok, self.visible { self.runSession() }
            }
        }
        #endif
    }

    private func runSession() {
        let config = ARWorldTrackingConfiguration()
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.smoothedSceneDepth) {
            config.frameSemantics = .smoothedSceneDepth
        } else if hasLiDAR {
            config.frameSemantics = .sceneDepth
        }
        config.isAutoFocusEnabled = true
        session.run(config)
        updateBeeper()
    }

    private func updateBeeper() {
        if beeping, hasLiDAR, visible, state == .running {
            beeper.start()
        } else {
            beeper.stop()
            obstacle = nil
        }
    }

    func setVisible(_ now: Bool) {
        visible = now
        #if !targetEnvironment(simulator)
        guard state == .running else { return }
        if now { runSession() } else { session.pause(); updateBeeper() }
        #endif
    }

    // MARK: Looking

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        follow(frame.camera)
        // On its own quick loop, so recognition can never hold up a warning.
        if beeping, frame.timestamp - lastRange > 0.08, let map = DepthMap(frame: frame) {
            lastRange = frame.timestamp
            beeper.update(map) { [weak self] d in
                guard let self else { return }
                self.obstacle = self.beeping ? d : nil
            }
        }
        let hot = ProcessInfo.processInfo.thermalState.rawValue >= ProcessInfo.ThermalState.serious.rawValue
        guard !busy, frame.timestamp - lastPass > (hot ? 1 : 0.25) else { return }
        busy = true
        lastPass = frame.timestamp
        // Copies only: holding ARFrames makes ARKit drop frames.
        let picture = CIImage(cvPixelBuffer: frame.capturedImage), depth = DepthMap(frame: frame)
        let camera = frame.camera
        work.async { [self] in
            let found = look(at: Self.upright(picture), depth: depth)
            DispatchQueue.main.async {
                self.items = found
                self.anchors = found.reduce(into: [:]) { out, item in
                    guard let w = item.measurement?.worldCenter else { return }
                    out[item.id] = (w, camera.projectPoint(w, orientation: .portrait, viewportSize: self.viewSize))
                }
                if let now = self.session.currentFrame?.camera { self.follow(now) }
                self.busy = false
            }
        }
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        state = .failed(error.localizedDescription)
        updateBeeper()
    }

    /// Recognition runs a few times a second; this keeps boxes stuck to things in between.
    private func follow(_ camera: ARCamera) {
        drift = anchors.mapValues { a in
            let p = camera.projectPoint(a.world, orientation: .portrait, viewportSize: viewSize)
            return CGSize(width: p.x - a.screen.x, height: p.y - a.screen.y)
        }
    }

    private static func upright(_ sensor: CIImage) -> CIImage {
        let turned = sensor.oriented(.right)
        return turned.transformed(by: CGAffineTransform(translationX: -turned.extent.minX,
                                                        y: -turned.extent.minY))
    }

    private func look(at image: CIImage, depth: DepthMap?) -> [Item] {
        guard let classifier else { return [] }
        // Rendered once so later steps don't redo the colour conversion, and so
        // the camera's own buffer can go back to ARKit.
        guard let still = context.createCGImage(image, from: image.extent) else { return [] }
        let picture = CIImage(cgImage: still)
        latest = picture

        let observations: [Observation] = ProposalFinder.find(picture, depth: depth).compactMap { p in
            guard let e = try? classifier.embed(picture, box: p.box) else { return nil }
            return Observation(box: p.box, embedding: e, mass: classifier.mass(e),
                               measurement: depth?.measure(p.box, inside: p.inside))
        }
        tracker.update(observations)

        let cal = classifier.calibration
        let judge = Judge(vocabulary: classifier.vocabulary, sure: cal.sure, likely: cal.likely)
        return tracker.tracks.filter { $0.missed == 0 }.map { t in
            let edge = CGRect(x: 0.01, y: 0.01, width: 0.98, height: 0.98)
            let verdict = judge.verdict(fused: classifier.mass(t.averageEmbedding), looks: t.looks.map(\.mass),
                                        measurement: t.measurement, cutOff: !edge.contains(t.box))
            return Item(id: t.id, box: t.box, verdict: verdict, measurement: t.measurement, looks: t.looks.count)
        }
    }

    // MARK: Inspecting

    /// Reads writing and barcodes on the item and asks Apple's own classifier.
    func inspect(_ item: Item, done: @escaping (Inspection) -> Void) {
        work.async { [self] in
            var result = Inspection()
            if let latest {
                let s = latest.extent.size
                let b = item.box.insetBy(dx: -0.02, dy: -0.02).intersection(CGRect(x: 0, y: 0, width: 1, height: 1))
                let crop = CGRect(x: b.minX * s.width, y: (1 - b.maxY) * s.height,
                                  width: b.width * s.width, height: b.height * s.height).integral
                if let cg = context.createCGImage(latest, from: crop) {
                    result.picture = UIImage(cgImage: cg)
                    let text = VNRecognizeTextRequest(), codes = VNDetectBarcodesRequest()
                    let classes = VNClassifyImageRequest()
                    let handler = VNImageRequestHandler(cgImage: cg)
                    for request in [text, codes, classes] as [VNRequest] { try? handler.perform([request]) }
                    result.text = (text.results ?? []).compactMap { $0.topCandidates(1).first }
                        .filter { $0.confidence > 0.4 }.prefix(6).map(\.string)
                    result.barcodes = Array(Set((codes.results ?? []).compactMap(\.payloadStringValue)))
                    result.secondOpinion = (classes.results ?? []).filter { $0.confidence > 0.3 }.prefix(4)
                        .map { $0.identifier.replacingOccurrences(of: "_", with: " ") }
                }
            }
            DispatchQueue.main.async { done(result) }
        }
    }

    // MARK: Simulator

    #if targetEnvironment(simulator)
    @Published private(set) var demoImage: UIImage?

    /// The simulator has no camera, so look at the picture in SPOTTER_DEMO instead.
    private func runDemo() {
        guard let path = ProcessInfo.processInfo.environment["SPOTTER_DEMO"],
              let ui = UIImage(contentsOfFile: path), let cg = ui.cgImage else { return }
        demoImage = ui
        work.async { [self] in
            for _ in 0..<4 {
                let found = look(at: CIImage(cgImage: cg), depth: nil)
                DispatchQueue.main.async { self.items = found }
            }
        }
    }
    #endif
}
