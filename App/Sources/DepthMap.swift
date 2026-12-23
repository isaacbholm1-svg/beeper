import ARKit
import simd

/// What LiDAR says about one thing.
struct Measurement: Equatable {
    var distance: Float      // metres, median
    var width: Float         // metres, visible face
    var height: Float
    var roughness: Float     // metres, RMS distance from a best-fit plane
    var worldCenter: SIMD3<Float>
    var longest: Float { max(width, height) }
}

/// A LiDAR depth frame. Rects passed in and returned are normalized to the
/// *upright portrait* picture, top-left origin; the sensor itself is landscape.
struct DepthMap {
    let width: Int, height: Int
    let depth: [Float]
    let confidence: [UInt8]  // 0 low, 1 medium, 2 high
    let fx: Float, fy: Float, cx: Float, cy: Float
    let cameraToWorld: simd_float4x4

    /// Upright (u, v) <-> sensor (x, y): the picture is the sensor turned 90° clockwise.
    static func sensorRect(_ r: CGRect) -> CGRect {
        CGRect(x: r.minY, y: 1 - r.maxX, width: r.height, height: r.width)
    }
    static func uprightRect(_ r: CGRect) -> CGRect {
        CGRect(x: 1 - r.maxY, y: r.minX, width: r.height, height: r.width)
    }

    func valid(_ i: Int) -> Bool {
        confidence[i] >= 1 && depth[i].isFinite && depth[i] > 0.1 && depth[i] < 5
    }

    /// Camera space: x right along the sensor, y up, z towards the viewer.
    func point(_ x: Int, _ y: Int) -> SIMD3<Float> {
        let d = depth[y * width + x]
        return SIMD3((Float(x) - cx) / fx * d, -(Float(y) - cy) / fy * d, -d)
    }

    /// `inside` narrows the box to the object's outline when Vision found one.
    func measure(_ upright: CGRect, inside: ((CGFloat, CGFloat) -> Bool)? = nil) -> Measurement? {
        let r = Self.sensorRect(upright)
        let x0 = max(0, Int(r.minX * CGFloat(width))), x1 = min(width, Int(r.maxX * CGFloat(width)))
        let y0 = max(0, Int(r.minY * CGFloat(height))), y1 = min(height, Int(r.maxY * CGFloat(height)))
        guard x1 - x0 >= 3, y1 - y0 >= 3 else { return nil }

        var points: [SIMD3<Float>] = [], middle: [Float] = []
        for y in y0..<y1 {
            for x in x0..<x1 where valid(y * width + x) {
                if let inside {
                    let u = 1 - (CGFloat(y) + 0.5) / CGFloat(height)
                    let v = (CGFloat(x) + 0.5) / CGFloat(width)
                    if !inside(u, v) { continue }
                }
                points.append(point(x, y))
                if abs(x * 2 - x0 - x1) * 5 < (x1 - x0) * 2, abs(y * 2 - y0 - y1) * 5 < (y1 - y0) * 2 {
                    middle.append(depth[y * width + x])
                }
            }
        }
        // Without an outline, the middle of the box tells object from background.
        let pool = (middle.count >= 5 ? middle : points.map { -$0.z }).sorted()
        guard pool.count >= 5 else { return nil }
        let d0 = pool[pool.count / 2]
        let reach = max(0.1, 0.5 * d0 * Float(max(r.width, r.height)))
        points = points.filter { abs(-$0.z - d0) < reach }
        guard points.count >= 20 else { return nil }

        func span(_ values: [Float]) -> Float {
            let s = values.sorted()
            return s[(s.count - 1) * 98 / 100] - s[(s.count - 1) * 2 / 100]
        }
        let mean = points.reduce(.zero, +) / Float(points.count)
        let world = cameraToWorld * SIMD4(mean, 1)
        return Measurement(distance: d0, width: span(points.map(\.y)), height: span(points.map(\.x)),
                           roughness: Self.planeRMS(points, mean: mean),
                           worldCenter: SIMD3(world.x, world.y, world.z))
    }

    /// Square root of the smallest eigenvalue of the covariance.
    static func planeRMS(_ points: [SIMD3<Float>], mean: SIMD3<Float>) -> Float {
        var c = simd_double3x3()
        for p in points {
            let q = simd_double3(p - mean)
            c += simd_double3x3(q * q.x, q * q.y, q * q.z)
        }
        c = (1 / Double(points.count)) * c
        let m = (c[0][0] + c[1][1] + c[2][2]) / 3
        let k = c - simd_double3x3(diagonal: simd_double3(repeating: m))
        let p = sqrt((simd_length_squared(k[0]) + simd_length_squared(k[1]) + simd_length_squared(k[2])) / 6)
        guard p > 1e-12 else { return Float(sqrt(max(m, 0))) }
        let phi = acos(min(max((1 / p * k).determinant / 2, -1), 1)) / 3
        return Float(sqrt(max(m + 2 * p * cos(phi + 2 * .pi / 3), 0)))
    }

    /// Finds things by shape alone: remove the big flat surfaces (floor, table,
    /// wall), then whatever still sticks out in one piece is an object.
    func objects(limit: Int = 4) -> [CGRect] {
        let step = 2, w = width / step, h = height / step
        var points = [SIMD3<Float>](repeating: .zero, count: w * h)
        var open = [Bool](repeating: false, count: w * h)
        for y in 0..<h {
            for x in 0..<w where valid(y * step * width + x * step) {
                points[y * w + x] = point(x * step, y * step)
                open[y * w + x] = true
            }
        }
        let total = open.lazy.filter { $0 }.count
        guard total > 200 else { return [] }

        var random = SplitMix(state: 7)
        for _ in 0..<3 {
            let left = open.indices.filter { open[$0] }
            guard left.count > 200 else { break }
            let sample = stride(from: 0, to: left.count, by: max(1, left.count / 600)).map { points[left[$0]] }
            var best = (hits: 0, normal: SIMD3<Float>.zero, offset: Float(0))
            for _ in 0..<80 {
                let a = sample.randomElement(using: &random)!
                let b = sample.randomElement(using: &random)!
                let c = sample.randomElement(using: &random)!
                let n = simd_cross(b - a, c - a)
                guard simd_length(n) > 1e-5 else { continue }
                let normal = simd_normalize(n), offset = simd_dot(normal, a)
                let hits = sample.lazy.filter {
                    abs(simd_dot(normal, $0) - offset) < Self.planeTolerance($0) }.count
                if hits > best.hits { best = (hits, normal, offset) }
            }
            // Small flat things (a book, a screen) must survive this.
            guard Double(best.hits) / Double(sample.count) * Double(left.count) > 0.2 * Double(total)
            else { break }
            for i in left where abs(simd_dot(best.normal, points[i]) - best.offset)
                < Self.planeTolerance(points[i]) { open[i] = false }
        }

        var found: [(count: Int, rect: CGRect)] = []
        for start in open.indices where open[start] {
            var stack = [start], count = 0
            var minX = w, maxX = 0, minY = h, maxY = 0
            open[start] = false
            while let i = stack.popLast() {
                let x = i % w, y = i / w
                count += 1
                minX = min(minX, x); maxX = max(maxX, x); minY = min(minY, y); maxY = max(maxY, y)
                for (nx, ny) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)]
                where nx >= 0 && ny >= 0 && nx < w && ny < h {
                    let j = ny * w + nx
                    if open[j], abs(points[j].z - points[i].z) < 0.02 - 0.02 * points[i].z {
                        open[j] = false
                        stack.append(j)
                    }
                }
            }
            let rect = CGRect(x: CGFloat(minX) / CGFloat(w), y: CGFloat(minY) / CGFloat(h),
                              width: CGFloat(maxX - minX + 1) / CGFloat(w),
                              height: CGFloat(maxY - minY + 1) / CGFloat(h))
            if count >= 50, rect.width * rect.height < 0.6 { found.append((count, rect)) }
        }
        return found.sorted { $0.count > $1.count }.prefix(limit).map { Self.uprightRect($0.rect) }
    }

    private static func planeTolerance(_ p: SIMD3<Float>) -> Float { 0.01 - 0.008 * p.z }
}

extension DepthMap {
    init?(frame: ARFrame) {
        guard let data = frame.smoothedSceneDepth ?? frame.sceneDepth else { return nil }
        let map = data.depthMap
        width = CVPixelBufferGetWidth(map)
        height = CVPixelBufferGetHeight(map)
        depth = Self.copy(map, width, height)
        confidence = data.confidenceMap.map { Self.copy($0, CVPixelBufferGetWidth(map), CVPixelBufferGetHeight(map)) }
            ?? [UInt8](repeating: 2, count: width * height)
        let k = frame.camera.intrinsics
        let sx = Float(width) / Float(frame.camera.imageResolution.width)
        let sy = Float(height) / Float(frame.camera.imageResolution.height)
        fx = k[0][0] * sx; fy = k[1][1] * sy; cx = k[2][0] * sx; cy = k[2][1] * sy
        cameraToWorld = frame.camera.transform
    }

    private static func copy<T>(_ buffer: CVPixelBuffer, _ w: Int, _ h: Int) -> [T] {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let base = CVPixelBufferGetBaseAddress(buffer)!, row = CVPixelBufferGetBytesPerRow(buffer)
        var out: [T] = []
        out.reserveCapacity(w * h)
        for y in 0..<h {
            out.append(contentsOf: UnsafeBufferPointer(
                start: (base + y * row).assumingMemoryBound(to: T.self), count: w))
        }
        return out
    }
}

/// Seeded, so the same frame always gives the same objects.
struct SplitMix: RandomNumberGenerator {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}
