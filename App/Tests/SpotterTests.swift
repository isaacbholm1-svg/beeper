import CoreImage
import simd
import XCTest
@testable import Spotter

final class ModelTests: XCTestCase {
    struct Fixture: Decodable { let file: String; let embedding: [Float]; let choice: Int; let mass: Float }

    /// The phone-format model and Swift decision code must agree with the Python originals.
    func testMatchesPython() throws {
        let classifier = try Classifier()
        let bundle = Bundle(for: Self.self)
        let fixtures = try JSONDecoder().decode([Fixture].self, from: Data(
            contentsOf: XCTUnwrap(bundle.url(forResource: "fixtures", withExtension: "json"))))
        XCTAssertFalse(fixtures.isEmpty)
        for f in fixtures {
            let m = classifier.mass(f.embedding)
            let choice = classifier.vocabulary.choose(m, threshold: classifier.calibration.likely)
            XCTAssertEqual(choice ?? -1, f.choice, f.file)
            if let choice { XCTAssertEqual(m[choice], f.mass, accuracy: 0.02, f.file) }

            let url = try XCTUnwrap(bundle.url(forResource: f.file, withExtension: "png"))
            let e = try classifier.embed(XCTUnwrap(CIImage(contentsOf: url)), box: CGRect(x: 0, y: 0, width: 1, height: 1))
            let cosine = zip(e, f.embedding).reduce(0) { $0 + $1.0 * $1.1 }
            let own = classifier.mass(e)
            let answer = classifier.vocabulary.choose(own, threshold: classifier.calibration.likely)
            print("PARITY", f.file, cosine, answer.map { "\(classifier.vocabulary.labels[$0].name) \(own[$0])" } ?? "unsure",
                  "python:", f.choice < 0 ? "unsure" : "\(classifier.vocabulary.labels[f.choice].name) \(f.mass)")
            XCTAssertGreaterThan(cosine, 0.98, f.file)
        }
    }
}

final class DecisionTests: XCTestCase {
    let vocabulary = Vocabulary(labels: [
        .init(name: "animal", ancestors: [], depth: 1), .init(name: "dog", ancestors: [0], depth: 2),
        .init(name: "beagle", ancestors: [0, 1], depth: 3), .init(name: "basset", ancestors: [0, 1], depth: 3),
        .init(name: "car", ancestors: [], depth: 2),
    ])
    var judge: Judge { Judge(vocabulary: vocabulary, sure: 0.9, likely: 0.6) }
    func mass(_ c: [Float]) -> [Float] { vocabulary.mass(cosines: c, scale: 20) }

    func testFallsBackToTheGeneralKind() {
        let m = mass([0, 0, 0.5, 0.5, 0])
        XCTAssertEqual(vocabulary.choose(m, threshold: 0.9), 1)
        XCTAssertEqual(vocabulary.choose(m, threshold: 0.4).map { vocabulary.labels[$0].depth }, 3)
    }

    func testOneLookIsNeverSure() {
        let m = mass([0, 0, 1, 0, 0])
        XCTAssertEqual(judge.verdict(fused: m, looks: [m], measurement: nil, cutOff: false).certainty, .likely)
        XCTAssertEqual(judge.verdict(fused: m, looks: [m, m, m], measurement: nil, cutOff: false).certainty, .sure)
        let other = mass([0, 0, 0, 0, 1])
        XCTAssertEqual(judge.verdict(fused: m, looks: [m, other, other], measurement: nil, cutOff: false).certainty, .likely)
    }

    func testNoClearWinnerIsUnsure() {
        let m = mass([0, 0, 0.5, 0, 0.5])
        XCTAssertEqual(judge.verdict(fused: m, looks: [m, m, m], measurement: nil, cutOff: false).certainty, .unsure)
    }

    func testToyCarAndPictureOfDogAreCaught() {
        let car = mass([0, 0, 0, 0, 1]), dog = mass([0, 0, 1, 0, 0])
        func size(_ s: Float, _ rough: Float) -> Spotter.Measurement {
            .init(distance: 1, width: s, height: s / 2, roughness: rough, worldCenter: .zero)
        }
        let toy = judge.verdict(fused: car, looks: [car, car, car], measurement: size(0.1, 0.02), cutOff: false)
        XCTAssertEqual(toy.certainty, .likely)
        XCTAssertNotNil(toy.warning)
        XCTAssertNil(judge.verdict(fused: car, looks: [car], measurement: size(0.1, 0.02), cutOff: true).warning)
        XCTAssertNil(judge.verdict(fused: car, looks: [car], measurement: size(4, 0.4), cutOff: false).warning)
        XCTAssertNotNil(judge.verdict(fused: dog, looks: [dog], measurement: size(0.5, 0.002), cutOff: false).warning)
        XCTAssertNil(judge.verdict(fused: dog, looks: [dog], measurement: size(0.5, 0.05), cutOff: false).warning)
    }
}

final class ProximityTests: XCTestCase {
    /// Phone upright 1.4 m above the floor, facing a wall. Sensor x points down in portrait.
    func room(wall: Float, confidence: UInt8 = 2) -> DepthMap {
        let w = 256, h = 192, f: Float = 200
        var map = [Float](repeating: wall, count: w * h)
        for y in 0..<h {
            for x in 129..<w { map[y * w + x] = min(wall, 1.4 * f / (Float(x) - 128)) }
        }
        let pose = simd_float4x4(SIMD4(0, -1, 0, 0), SIMD4(1, 0, 0, 0), SIMD4(0, 0, 1, 0), SIMD4(0, 1.4, 0, 1))
        return DepthMap(width: w, height: h, depth: map, confidence: .init(repeating: confidence, count: w * h),
                        fx: f, fy: f, cx: 128, cy: 96, cameraToWorld: pose)
    }

    func testSeesTheWall() {
        for d: Float in [0.4, 1, 2] {
            guard case .obstacle(let seen) = Proximity.read(room(wall: d)) else { return XCTFail("missed wall at \(d)") }
            XCTAssertEqual(seen, d, accuracy: 0.05)
        }
    }

    func testFloorAloneIsClear() {
        // Tilted-down views see floor within 2.5 m; it must not set the beeper off.
        let map = room(wall: 4.5), tilt = simd_float4x4(simd_quatf(angle: -0.4, axis: [1, 0, 0]))
        XCTAssertEqual(Proximity.read(map), .clear)
        let w = map.width, h = map.height
        var pose = tilt * map.cameraToWorld
        pose.columns.3 = SIMD4(0, 1.4, 0, 1)
        var depth = map.depth
        for y in 0..<h {
            for x in 0..<w {
                let ray = pose * SIMD4((Float(x) - 128) / 200, -(Float(y) - 96) / 200, -1, 0)
                depth[y * w + x] = ray.y < -0.3 ? 1.4 / -ray.y : 4.9
            }
        }
        let tilted = DepthMap(width: w, height: h, depth: depth, confidence: map.confidence,
                              fx: 200, fy: 200, cx: 128, cy: 96, cameraToWorld: pose)
        XCTAssertLessThan(depth.min()!, 2.5)
        XCTAssertEqual(Proximity.read(tilted), .clear)
    }

    func testNoDepthIsBlindNotClear() { XCTAssertEqual(Proximity.read(room(wall: 0.4, confidence: 0)), .blind) }

    func testBeepsSpeedUp() {
        let steps = [2.5, 2, 1.5, 1, 0.5, 0.3].map { Proximity.interval(Float($0)) }
        XCTAssertEqual(steps, steps.sorted(by: >))
        XCTAssertEqual(steps.first!, 1, accuracy: 0.001)
        XCTAssertLessThan(steps.last!, 0.1)
    }
}

final class GeometryTests: XCTestCase {
    /// A wall 1 m away with a 20 cm wide, 10 cm tall box standing 15 cm out of it.
    /// On the landscape sensor the upright width runs along y.
    func scene(objectAt depth: Float = 0.85) -> DepthMap {
        let w = 256, h = 192, f: Float = 200
        var map = [Float](repeating: 1, count: w * h)
        let halfTall = 0.05 / depth * f, halfWide = 0.10 / depth * f
        for y in 0..<h {
            for x in 0..<w where abs(Float(x) - 128) <= halfTall && abs(Float(y) - 96) <= halfWide {
                map[y * w + x] = depth
            }
        }
        return DepthMap(width: w, height: h, depth: map, confidence: .init(repeating: 2, count: w * h),
                        fx: f, fy: f, cx: 128, cy: 96, cameraToWorld: matrix_identity_float4x4)
    }

    func testRotationRoundTrips() {
        let r = CGRect(x: 0.1, y: 0.2, width: 0.3, height: 0.4)
        let back = DepthMap.uprightRect(DepthMap.sensorRect(r))
        XCTAssertEqual(back.minX, r.minX, accuracy: 1e-9)
        XCTAssertEqual(back.minY, r.minY, accuracy: 1e-9)
        XCTAssertEqual(back.width, r.width, accuracy: 1e-9)
    }

    func testFindsAndMeasuresTheBox() throws {
        let boxes = scene().objects()
        XCTAssertEqual(boxes.count, 1)
        let box = try XCTUnwrap(boxes.first)
        XCTAssertEqual(box.midX, 0.5, accuracy: 0.03)
        XCTAssertGreaterThan(box.width * 3, box.height * 4, "wide side should be horizontal in portrait")
        let m = try XCTUnwrap(scene().measure(box))
        XCTAssertEqual(m.distance, 0.85, accuracy: 0.01)
        XCTAssertEqual(m.width, 0.20, accuracy: 0.02)
        XCTAssertEqual(m.height, 0.10, accuracy: 0.02)
    }

    func testBareWallHasNoObjects() { XCTAssertTrue(scene(objectAt: 1).objects().isEmpty) }

    func testRoughness() {
        let flat = (0..<400).map { SIMD3<Float>(Float($0 % 20), Float($0 / 20), Float($0 % 20) * 0.5) * 0.01 }
        XCTAssertLessThan(DepthMap.planeRMS(flat, mean: flat.reduce(.zero, +) / 400), 1e-4)
        let bumpy = flat.enumerated().map { $1 + SIMD3(0, 0, $0 % 3 == 0 ? 0.03 : -0.015) }
        XCTAssertGreaterThan(DepthMap.planeRMS(bumpy, mean: bumpy.reduce(.zero, +) / 400), 0.01)
    }

    func testLayoutFillsTallScreens() {
        let r = PictureLayout.rect(CGRect(x: 0, y: 0, width: 1, height: 1), in: CGSize(width: 390, height: 844))
        XCTAssertEqual(r.height, 844)
        XCTAssertEqual(r.midX, 195, accuracy: 0.01)
    }

    func testAimIsAlwaysCovered() {
        let corner = Proposal(box: CGRect(x: 0, y: 0, width: 0.2, height: 0.2))
        let kept = ProposalFinder.merge([corner, corner])
        XCTAssertEqual(kept.count, 2)
        XCTAssertTrue(kept.contains { $0.box == ProposalFinder.aim })
    }

    func testTrackerFollowsByPlace() {
        func seen(_ x: CGFloat, _ world: Float) -> Observation {
            Observation(box: CGRect(x: x, y: 0, width: 0.1, height: 0.1), embedding: [1], mass: [1],
                        measurement: .init(distance: 1, width: 0.1, height: 0.1, roughness: 0, worldCenter: [world, 0, 0]))
        }
        var tracker = Tracker()
        tracker.update([seen(0, 0), seen(0.5, 1)])
        tracker.update([seen(0.3, 0.01), seen(0.8, 1.01)]) // the phone moved, the things did not
        XCTAssertEqual(tracker.tracks.map(\.looks.count), [2, 2])
        tracker.update([seen(0.3, 5)])
        XCTAssertEqual(tracker.tracks.count, 3)
    }
}
