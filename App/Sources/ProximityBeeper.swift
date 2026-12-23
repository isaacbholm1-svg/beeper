import AVFoundation
import QuartzCore
import simd

/// How far the nearest obstacle ahead is, and how fast to beep about it.
enum Proximity {
    static let near: Float = 0.3, far: Float = 2.5

    enum Reading: Equatable { case clear, blind, obstacle(Float) }

    /// Looks at the middle of the view, leaving out the floor.
    static func read(_ map: DepthMap) -> Reading {
        var points: [(depth: Float, y: Float)] = [], sampled = 0
        for y in stride(from: map.height / 4, to: map.height * 3 / 4, by: 2) {
            for x in stride(from: map.width / 5, to: map.width * 4 / 5, by: 2) {
                sampled += 1
                guard map.valid(y * map.width + x) else { continue }
                let p = map.point(x, y)
                points.append((-p.z, (map.cameraToWorld * SIMD4(p, 1)).y))
            }
        }
        // Too close, glass, or pitch-black surfaces give almost no reliable depth.
        guard points.count * 10 >= sampled else { return .blind }
        // World y is up. The floor is the lowest level seen, if it is well below the phone.
        let floor = points.map(\.y).sorted()[points.count / 50]
        if map.cameraToWorld.columns.3.y - floor > 0.7 { points.removeAll { $0.y < floor + 0.12 } }
        // A few stray pixels are noise; about 2% of the view is a real thing.
        let needed = max(sampled / 50, 1)
        guard points.count >= needed else { return .clear }
        let d = points.map(\.depth).sorted()[needed - 1]
        return d <= far ? .obstacle(d) : .clear
    }

    /// Seconds between beeps: 1 s at 2.5 m, almost continuous at 30 cm.
    static func interval(_ distance: Float) -> Double {
        let t = min(max((distance - near) / (far - near), 0), 1)
        return Double(0.09 + 0.91 * t)
    }
}

/// Parking-sensor beeps that speed up as the phone nears something.
final class ProximityBeeper {
    private let queue = DispatchQueue(label: "beeper", qos: .userInteractive)
    private let engine = AVAudioEngine(), player = AVAudioPlayerNode()
    private let beep: AVAudioPCMBuffer
    // `queue` only.
    private var timer: DispatchSourceTimer?
    private var distance: Float?
    private var updated = 0.0, lastBeep = 0.0

    init() {
        let format = AVAudioFormat(standardFormatWithSampleRate: 44_100, channels: 1)!
        let count = 2_200 // 50 ms
        beep = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count))!
        beep.frameLength = AVAudioFrameCount(count)
        for i in 0..<count {
            let fade = min(1, Float(min(i, count - i)) / 200) // no clicks
            beep.floatChannelData![0][i] = 0.6 * fade * sin(2 * .pi * 1_200 * Float(i) / 44_100)
        }
        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: format)
    }

    func start() {
        queue.async { [self] in
            guard timer == nil else { return }
            // Heard even with the silent switch on, and over music.
            try? AVAudioSession.sharedInstance().setCategory(.playback, options: .mixWithOthers)
            try? AVAudioSession.sharedInstance().setActive(true)
            let t = DispatchSource.makeTimerSource(queue: queue)
            t.schedule(deadline: .now(), repeating: 0.015, leeway: .milliseconds(3))
            t.setEventHandler { [weak self] in self?.tick() }
            t.resume()
            timer = t
        }
    }

    func stop() {
        queue.async { [self] in
            guard timer != nil else { return }
            timer?.cancel()
            timer = nil
            distance = nil
            player.stop()
            engine.stop()
            try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        }
    }

    /// `report` gets the distance on the main queue, or nil when the way is clear.
    func update(_ map: DepthMap, report: @escaping (Float?) -> Void) {
        queue.async { [self] in
            guard timer != nil else { return }
            switch Proximity.read(map) {
            case .obstacle(let d): distance = d
            case .clear: distance = nil
            // LiDAR goes blind right up against a wall. Never go quiet there.
            case .blind: if let d = distance, d > 0.6 { distance = nil }
            }
            updated = CACurrentMediaTime()
            let d = distance
            DispatchQueue.main.async { report(d) }
        }
    }

    private func tick() {
        let now = CACurrentMediaTime()
        guard let distance, now - updated < 1, now - lastBeep >= Proximity.interval(distance) else { return }
        // A phone call or unplugged headphones stop the engine.
        if !engine.isRunning {
            try? AVAudioSession.sharedInstance().setActive(true)
            guard (try? engine.start()) != nil else { return }
        }
        if !player.isPlaying { player.play() }
        player.scheduleBuffer(beep, at: nil, options: .interrupts)
        lastBeep = now
    }
}
