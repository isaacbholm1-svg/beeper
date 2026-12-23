import CoreImage
import Vision

struct Proposal {
    var box: CGRect // normalized, upright, top-left origin
    var inside: ((CGFloat, CGFloat) -> Bool)?
}

/// Finds *where* things are without caring what they are, from outlines
/// (Vision), shape (LiDAR), visual pop-out (Vision) and where you aim.
enum ProposalFinder {
    static let limit = 5
    static let aim = CGRect(x: 0.25, y: 0.3125, width: 0.5, height: 0.375) // square on 3:4

    static func find(_ image: CIImage, depth: DepthMap?) -> [Proposal] {
        let outlines = VNGenerateForegroundInstanceMaskRequest()
        let salient = VNGenerateObjectnessBasedSaliencyImageRequest()
        let handler = VNImageRequestHandler(ciImage: image)
        // Separately: one failing (outlines need a Neural Engine) must not stop the other.
        try? handler.perform([outlines])
        try? handler.perform([salient])

        var all: [Proposal] = outlines.results?.first.map { instances($0.instanceMask) } ?? []
        all += (depth?.objects() ?? []).map { Proposal(box: $0) }
        all += (salient.results?.first?.salientObjects ?? []).map {
            let b = $0.boundingBox
            return Proposal(box: CGRect(x: b.minX, y: 1 - b.maxY, width: b.width, height: b.height))
        }
        return merge(all)
    }

    /// Earlier sources win; near-duplicates go; whatever you aim at is always included.
    static func merge(_ all: [Proposal]) -> [Proposal] {
        var kept: [Proposal] = []
        for p in all where p.box.width > 0.04 && p.box.height > 0.04 {
            if !kept.contains(where: { $0.box.iou(p.box) > 0.55 }) { kept.append(p) }
        }
        let center = CGPoint(x: 0.5, y: 0.5)
        kept.sort { $0.box.distance(to: center) < $1.box.distance(to: center) }
        let aimed = kept.contains { $0.box.contains(center) && $0.box.width * $0.box.height < 0.6 }
        kept = Array(kept.prefix(aimed ? limit : limit - 1))
        if !aimed { kept.append(Proposal(box: aim)) }
        return kept
    }

    /// One box and outline per instance number in Vision's low-resolution mask.
    static func instances(_ mask: CVPixelBuffer) -> [Proposal] {
        guard CVPixelBufferGetPixelFormatType(mask) == kCVPixelFormatType_OneComponent8 else { return [] }
        CVPixelBufferLockBaseAddress(mask, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(mask, .readOnly) }
        let w = CVPixelBufferGetWidth(mask), h = CVPixelBufferGetHeight(mask)
        let row = CVPixelBufferGetBytesPerRow(mask)
        let base = CVPixelBufferGetBaseAddress(mask)!.assumingMemoryBound(to: UInt8.self)
        var ids = [UInt8](repeating: 0, count: w * h)
        var bounds: [UInt8: (Int, Int, Int, Int)] = [:]
        for y in 0..<h {
            for x in 0..<w {
                let id = base[y * row + x]
                guard id != 0 else { continue }
                ids[y * w + x] = id
                let b = bounds[id] ?? (x, y, x, y)
                bounds[id] = (min(b.0, x), min(b.1, y), max(b.2, x), max(b.3, y))
            }
        }
        return bounds.sorted { $0.key < $1.key }.map { id, b in
            let box = CGRect(x: CGFloat(b.0) / CGFloat(w), y: CGFloat(b.1) / CGFloat(h),
                             width: CGFloat(b.2 - b.0 + 1) / CGFloat(w),
                             height: CGFloat(b.3 - b.1 + 1) / CGFloat(h))
            return Proposal(box: box) { u, v in
                let x = min(max(Int(u * CGFloat(w)), 0), w - 1), y = min(max(Int(v * CGFloat(h)), 0), h - 1)
                return ids[y * w + x] == id
            }
        }
    }
}

extension CGRect {
    func iou(_ o: CGRect) -> CGFloat {
        let i = intersection(o)
        guard !i.isNull else { return 0 }
        let inter = i.width * i.height
        return inter / (width * height + o.width * o.height - inter)
    }
    func distance(to p: CGPoint) -> CGFloat { hypot(midX - p.x, midY - p.y) }
}
