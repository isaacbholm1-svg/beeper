import Foundation

enum Certainty: Int, Comparable {
    case unsure, likely, sure
    static func < (a: Self, b: Self) -> Bool { a.rawValue < b.rawValue }
}

struct Verdict: Equatable {
    var certainty: Certainty
    var name: String             // the answer, or the best guess when unsure
    var probability: Float
    var guesses: [Guess]
    var warning: String?         // a reason LiDAR disagrees with the picture
    var caution: String?         // things nobody should trust an app about

    struct Guess: Equatable { let name: String; let probability: Float }
}

/// Turns several looks at one thing into a verdict, and is allowed to say "not sure".
struct Judge {
    let vocabulary: Vocabulary
    let sure: Float, likely: Float
    static let looksNeeded = 3

    /// - fused: scores for the average of all looks
    /// - looks: scores for each look alone
    func verdict(fused: [Float], looks: [[Float]], measurement: Measurement?, cutOff: Bool) -> Verdict {
        let guesses = topGuesses(fused)
        var certainty = Certainty.unsure
        var index = fused.indices.max { fused[$0] < fused[$1] } ?? 0

        if let i = vocabulary.choose(fused, threshold: sure) {
            index = i
            // One good frame is not enough: the single looks have to agree too.
            let agreeing = looks.filter { $0[i] >= 0.5 * sure }.count
            certainty = looks.count >= Self.looksNeeded && agreeing * 3 >= looks.count * 2 ? .sure : .likely
        } else if let i = vocabulary.choose(fused, threshold: likely) {
            index = i
            certainty = .likely
        }

        let kinds = vocabulary.lineage(index)
        var warning: String?
        if certainty != .unsure, let m = measurement {
            warning = RealityCheck.problem(kinds: kinds, measurement: m, cutOff: cutOff)
            if warning != nil { certainty = .likely }
        }
        return Verdict(certainty: certainty,
                       name: certainty == .unsure ? guesses.first?.name ?? "" : vocabulary.labels[index].name,
                       probability: fused[index], guesses: guesses, warning: warning,
                       caution: RealityCheck.caution(kinds: kinds + guesses.map(\.name)))
    }

    /// Best specific labels, skipping any that merely generalise a better one.
    private func topGuesses(_ mass: [Float]) -> [Verdict.Guess] {
        var own = mass
        for (i, l) in vocabulary.labels.enumerated() where mass[i] > 0.01 {
            for a in l.ancestors { own[a] = 0 }
        }
        return own.indices.sorted { own[$0] > own[$1] }.prefix(4)
            .map { .init(name: vocabulary.labels[$0].name, probability: own[$0]) }
    }
}

/// Uses LiDAR to catch pictures, toys and models.
enum RealityCheck {
    /// Longest visible side in metres. Generous on purpose: only absurd sizes should trip it.
    static let sizes: [String: ClosedRange<Float>] = [
        "car": 2...7, "truck": 2.5...25, "bus": 4...25, "motorcycle": 1...3.5, "bicycle": 0.7...2.6,
        "airplane": 3...90, "boat": 1...400, "building": 2...900, "tree": 0.3...120,
        "couch": 0.9...5, "bed": 0.9...3.5, "chair": 0.35...2, "table": 0.3...6,
        "refrigerator": 0.4...2.5, "television": 0.15...3, "toilet": 0.3...1.2, "bathtub": 0.8...2.5,
        "computer keyboard": 0.15...0.7, "laptop": 0.2...0.6, "mobile phone": 0.08...0.25,
        "cup": 0.03...0.3, "bottle": 0.04...0.9, "spoon": 0.07...0.6, "fork": 0.09...0.5,
        "guitar": 0.4...1.6, "piano": 0.8...3.2, "umbrella": 0.15...2.5, "backpack": 0.2...1.1,
        "ball": 0.015...1.2, "book": 0.05...0.7, "shoe": 0.08...0.6, "hat": 0.1...0.9,
        "dog": 0.12...2, "cat": 0.1...1.3, "horse": 0.7...3.5, "elephant": 1.2...8,
        "bear": 0.5...3.5, "bird": 0.03...3, "insect": 0.001...0.35, "person": 0.3...2.4,
        "apple": 0.03...0.16, "banana": 0.07...0.4, "orange": 0.03...0.17,
    ]
    static let alwaysSolid: Set = ["animal", "person", "vehicle", "musical instrument", "tree"]

    static func problem(kinds: [String], measurement m: Measurement, cutOff: Bool) -> String? {
        guard let name = kinds.first else { return nil }
        // "car (motor vehicle)" and "car" are the same entry.
        let plain = kinds.map { $0.components(separatedBy: " (")[0] }
        if m.longest > 0.2, m.roughness < 0.012 * m.longest, !alwaysSolid.isDisjoint(with: plain) {
            return "LiDAR sees a flat surface, so this may be a picture of a \(name)."
        }
        guard let range = plain.lazy.compactMap({ sizes[$0] }).first else { return nil }
        // LiDAR blurs edges by a centimetre or two; a cut-off view can only look too small.
        if !cutOff, m.longest + 0.02 < range.lowerBound {
            return "Only \(length(m.longest)) long. Too small for a real \(name), so maybe a toy or model."
        }
        if m.longest > range.upperBound * 1.3 + 0.05 {
            return "\(length(m.longest)) long. Too big for a \(name)."
        }
        return nil
    }

    static func caution(kinds: [String]) -> String? {
        let words = Set(kinds.flatMap { $0.lowercased().split { !$0.isLetter }.map(String.init) })
        if !words.isDisjoint(with: ["fungus", "mushroom", "agaric", "toadstool", "berry", "plant", "wildflower"]) {
            return "Never eat a wild plant or mushroom because an app named it."
        }
        if !words.isDisjoint(with: ["pill", "medicine", "drug", "tablet", "capsule", "syringe"]) {
            return "Check medicine by its packaging or with a pharmacist, not by this app."
        }
        if !words.isDisjoint(with: ["snake", "viper", "rattlesnake", "cobra", "spider", "scorpion"]) {
            return "Keep your distance. Don't rely on this to tell if it is venomous."
        }
        return nil
    }

    static func length(_ metres: Float) -> String {
        metres < 1 ? "\(Int((metres * 100).rounded())) cm" : String(format: "%.1f m", metres)
    }
}
