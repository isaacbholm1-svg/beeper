import Accelerate
import CoreImage
import CoreML

/// What the calibration run in tools/build_model.py measured.
struct Calibration: Decodable {
    let scale: Float
    let sure: Float
    let likely: Float
    let testPhotos: Int
    let surePrecision: Double
    let sureCoverage: Double
}

/// The vocabulary and how scores become an answer. Mirrors tools/decision.py.
struct Vocabulary {
    struct Label: Decodable {
        let name: String
        let ancestors: [Int]
        let depth: Int
    }

    let labels: [Label]

    /// Probability that the thing is each label *or any more specific kind of it*.
    func mass(cosines: [Float], scale: Float) -> [Float] {
        let top = cosines.max() ?? 0
        var p = cosines.map { exp(($0 - top) * scale) }
        let total = p.reduce(0, +)
        for i in p.indices { p[i] /= total }
        var out = p
        for (i, label) in labels.enumerated() {
            for a in label.ancestors { out[a] += p[i] }
        }
        return out
    }

    /// The most specific label whose mass clears the threshold.
    func choose(_ mass: [Float], threshold: Float) -> Int? {
        mass.indices.filter { mass[$0] >= threshold }
            .max { (labels[$0].depth, mass[$0]) < (labels[$1].depth, mass[$1]) }
    }

    /// The label's own name and everything it is a kind of.
    func lineage(_ index: Int) -> [String] {
        [labels[index].name] + labels[index].ancestors.map { labels[$0].name }
    }
}

final class Classifier {
    let vocabulary: Vocabulary
    let calibration: Calibration
    private let model: MLModel
    private let embeddings: [Float] // labels x width, row-major, unit rows
    private let width: Int
    /// No working colour space: pictures must be shrunk in plain sRGB values, as
    /// they were when the thresholds were measured, not in linear light.
    private let context = CIContext(options: [.workingColorSpace: NSNull()])
    static let inputSize = 224

    init(bundle: Bundle = .main) throws {
        func url(_ name: String, _ ext: String) throws -> URL {
            guard let u = bundle.url(forResource: name, withExtension: ext) else {
                throw CocoaError(.fileNoSuchFile, userInfo: [NSFilePathErrorKey: "\(name).\(ext)"])
            }
            return u
        }
        let config = MLModelConfiguration()
        #if targetEnvironment(simulator)
        config.computeUnits = .cpuOnly
        #endif
        model = try MLModel(contentsOf: url("ItemEncoder", "mlmodelc"), configuration: config)
        vocabulary = Vocabulary(labels: try JSONDecoder().decode(
            [Vocabulary.Label].self, from: Data(contentsOf: url("labels", "json"))))
        calibration = try JSONDecoder().decode(
            Calibration.self, from: Data(contentsOf: url("calibration", "json")))
        embeddings = try Data(contentsOf: url("embeddings", "bin")).withUnsafeBytes {
            $0.bindMemory(to: Float16.self).map { Float($0) }
        }
        width = embeddings.count / vocabulary.labels.count
    }

    /// `box` is normalized with a top-left origin. The crop is a square around it
    /// with some margin, because surroundings help recognition.
    func embed(_ image: CIImage, box: CGRect) throws -> [Float] {
        let crop = Self.squareCrop(box, imageSize: image.extent.size)
        let size = CGFloat(Self.inputSize)
        let bottomLeft = CGPoint(x: image.extent.minX + crop.minX,
                                 y: image.extent.maxY - crop.maxY)
        let scaled = image.clampedToExtent()
            .transformed(by: CGAffineTransform(translationX: -bottomLeft.x, y: -bottomLeft.y))
            .applyingFilter("CILanczosScaleTransform", parameters: [kCIInputScaleKey: size / crop.width])
        var buffer: CVPixelBuffer?
        CVPixelBufferCreate(nil, Self.inputSize, Self.inputSize, kCVPixelFormatType_32BGRA,
                            [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &buffer)
        guard let buffer else { throw CocoaError(.featureUnsupported) }
        context.render(scaled, to: buffer, bounds: CGRect(x: 0, y: 0, width: size, height: size),
                       colorSpace: nil)
        let input = try MLDictionaryFeatureProvider(
            dictionary: ["image": MLFeatureValue(pixelBuffer: buffer)])
        guard let out = try model.prediction(from: input)
            .featureValue(for: "embedding")?.multiArrayValue else {
            throw CocoaError(.featureUnsupported)
        }
        return Self.normalized((0..<out.count).map { out[$0].floatValue })
    }

    func mass(_ embedding: [Float]) -> [Float] {
        var cosines = [Float](repeating: 0, count: vocabulary.labels.count)
        vDSP_mmul(embeddings, 1, embedding, 1, &cosines, 1,
                  vDSP_Length(cosines.count), 1, vDSP_Length(width))
        return vocabulary.mass(cosines: cosines, scale: calibration.scale)
    }

    static func normalized(_ v: [Float]) -> [Float] {
        let norm = max(sqrt(v.reduce(0) { $0 + $1 * $1 }), 1e-9)
        return v.map { $0 / norm }
    }

    /// Pixel rect, top-left origin, kept inside the image.
    static func squareCrop(_ box: CGRect, imageSize: CGSize) -> CGRect {
        let w = box.width * imageSize.width, h = box.height * imageSize.height
        let side = min(max(w, h) * 1.15, imageSize.width, imageSize.height)
        let x = box.midX * imageSize.width - side / 2, y = box.midY * imageSize.height - side / 2
        return CGRect(x: min(max(x, 0), imageSize.width - side),
                      y: min(max(y, 0), imageSize.height - side), width: side, height: side)
    }
}
