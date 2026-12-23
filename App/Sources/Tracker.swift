import CoreGraphics
import simd

struct Observation {
    var box: CGRect
    var embedding: [Float]
    var mass: [Float]
    var measurement: Measurement?
}

struct Track {
    let id: Int
    var box: CGRect
    var looks: [Observation] = []
    var measurement: Measurement?
    var missed = 0

    var averageEmbedding: [Float] {
        var sum = [Float](repeating: 0, count: looks[0].embedding.count)
        for l in looks { for i in sum.indices { sum[i] += l.embedding[i] } }
        return Classifier.normalized(sum)
    }
}

/// Keeps hold of the same physical thing between looks, by place in the room
/// when LiDAR gives one and by overlap on screen when it does not.
struct Tracker {
    private(set) var tracks: [Track] = []
    private var nextID = 0
    static let window = 8

    mutating func update(_ observations: [Observation]) {
        var pairs: [(score: CGFloat, track: Int, observation: Int)] = []
        for (t, track) in tracks.enumerated() {
            for (o, observation) in observations.enumerated() {
                if let s = Self.match(track, observation) { pairs.append((s, t, o)) }
            }
        }
        var usedTracks = Set<Int>(), usedObservations = Set<Int>()
        for p in pairs.sorted(by: { $0.score > $1.score })
        where !usedTracks.contains(p.track) && !usedObservations.contains(p.observation) {
            usedTracks.insert(p.track)
            usedObservations.insert(p.observation)
            let o = observations[p.observation]
            tracks[p.track].box = o.box
            tracks[p.track].measurement = o.measurement ?? tracks[p.track].measurement
            tracks[p.track].missed = 0
            tracks[p.track].looks = Array((tracks[p.track].looks + [o]).suffix(Self.window))
        }
        for t in tracks.indices where !usedTracks.contains(t) { tracks[t].missed += 1 }
        tracks.removeAll { $0.missed > 1 }
        for (o, observation) in observations.enumerated() where !usedObservations.contains(o) {
            tracks.append(Track(id: nextID, box: observation.box, looks: [observation],
                                measurement: observation.measurement))
            nextID += 1
        }
    }

    static func match(_ track: Track, _ o: Observation) -> CGFloat? {
        if let a = track.measurement, let b = o.measurement {
            let gap = simd_distance(a.worldCenter, b.worldCenter)
            let size = max(a.longest, b.longest)
            // Same place but very different extent is a part or a pile, not the same thing.
            guard gap < max(0.06, 0.35 * size), min(a.longest, b.longest) > 0.5 * size else { return nil }
            return 1 - CGFloat(gap / max(0.06, 0.35 * size))
        }
        let overlap = track.box.iou(o.box)
        return overlap > 0.4 ? overlap : nil
    }
}
