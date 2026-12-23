import ARKit
import SwiftUI

struct ScannerView: View {
    @StateObject private var scanner = Scanner()
    @State private var selected: Item?
    @State private var showAbout = false
    @Environment(\.scenePhase) private var phase

    var body: some View {
        GeometryReader { geo in
            ZStack {
                camera.frame(width: geo.size.width, height: geo.size.height).clipped()
                ForEach(scanner.items) { item in
                    ItemBox(item: item, rect: PictureLayout.rect(item.box, in: geo.size), screen: geo.size)
                        .offset(scanner.drift[item.id] ?? .zero)
                        .onTapGesture { selected = item }
                }
                Image(systemName: "plus").font(.title3).foregroundStyle(.white.opacity(0.7))
                    .allowsHitTesting(false).accessibilityHidden(true)
            }
            .onAppear { scanner.viewSize = geo.size }
            .onChange(of: geo.size) { _, size in scanner.viewSize = size }
        }
        .ignoresSafeArea()
        .overlay(alignment: .top) { status }
        .overlay(alignment: .bottom) { aimed }
        .onChange(of: phase) { _, now in scanner.setVisible(now == .active) }
        .sheet(item: $selected) { ItemSheet(item: $0, scanner: scanner).presentationDetents([.medium, .large]) }
        .sheet(isPresented: $showAbout) { AboutSheet(scanner: scanner).presentationDetents([.medium]) }
    }

    @ViewBuilder private var camera: some View {
        #if targetEnvironment(simulator)
        if let image = scanner.demoImage {
            Image(uiImage: image).resizable().scaledToFill()
        } else { Color.black }
        #else
        CameraView(session: scanner.session)
        #endif
    }

    private var status: some View {
        HStack {
            Group {
                switch scanner.state {
                case .loading: Label("Getting ready", systemImage: "hourglass")
                case .noCamera: Label("Allow camera access in Settings", systemImage: "video.slash")
                case .failed(let why): Label(why, systemImage: "exclamationmark.triangle")
                case .running where scanner.hasLiDAR: Label("Camera and LiDAR", systemImage: "dot.radiowaves.forward")
                case .running: Label("Camera only, no LiDAR", systemImage: "camera")
                }
            }
            .font(.footnote.weight(.medium)).padding(.horizontal, 12).padding(.vertical, 8)
            .background(.ultraThinMaterial, in: Capsule())
            Spacer()
            if scanner.hasLiDAR {
                Button { scanner.beeping.toggle() } label: {
                    HStack(spacing: 6) {
                        Image(systemName: scanner.beeping ? "speaker.wave.2.fill" : "speaker.slash.fill")
                        if let d = scanner.obstacle {
                            Text(RealityCheck.length(d)).font(.footnote.weight(.semibold).monospacedDigit())
                        }
                    }
                    .padding(.horizontal, 12).frame(minWidth: 44, minHeight: 44)
                    .background(.ultraThinMaterial, in: Capsule())
                }
                .accessibilityLabel("Obstacle beeps").accessibilityValue(scanner.beeping ? "On" : "Off")
            }
            Button { showAbout = true } label: {
                Image(systemName: "info.circle").font(.title3).frame(width: 44, height: 44)
                    .background(.ultraThinMaterial, in: Circle())
            }
            .accessibilityLabel("How much to trust this")
        }
        .foregroundStyle(.white).padding(.horizontal)
    }

    /// Whatever the cross is on, in large type.
    private var aimed: some View {
        let center = CGPoint(x: 0.5, y: 0.5)
        let item = scanner.items.filter { $0.box.contains(center) }
            .min { $0.box.width * $0.box.height < $1.box.width * $1.box.height }
        return Group {
            if let item {
                Button { selected = item } label: {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(item.verdict.certainty.title).font(.subheadline.weight(.semibold))
                            .foregroundStyle(item.verdict.certainty.color)
                        Text(item.headline).font(.title2.bold()).lineLimit(2)
                        if let m = item.measurement {
                            Text(m.summary).font(.subheadline.monospacedDigit()).foregroundStyle(.secondary)
                        }
                        if let note = item.verdict.warning ?? item.verdict.caution {
                            Label(note, systemImage: "exclamationmark.triangle.fill")
                                .font(.footnote).foregroundStyle(.orange)
                        } else if item.verdict.certainty != .sure {
                            Text("Move closer, or show it from another side.")
                                .font(.footnote).foregroundStyle(.secondary)
                        }
                    }
                    .multilineTextAlignment(.leading)
                    .frame(maxWidth: .infinity, alignment: .leading).padding()
                    .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 20))
                }
                .buttonStyle(.plain)
            } else if scanner.state == .running {
                Text("Point the cross at something").padding()
                    .background(.ultraThinMaterial, in: Capsule())
            }
        }
        .foregroundStyle(.white).padding()
    }
}

struct ItemBox: View {
    let item: Item
    let rect: CGRect
    let screen: CGSize

    var body: some View {
        let c = item.verdict.certainty
        RoundedRectangle(cornerRadius: 12)
            .strokeBorder(c.color, style: StrokeStyle(lineWidth: c == .sure ? 3 : 2, dash: c == .unsure ? [6, 5] : []))
            .contentShape(Rectangle())
            .overlay(alignment: .topLeading) {
                if c != .unsure {
                    Text(c == .sure ? item.verdict.name : item.verdict.name + "?")
                        .font(.footnote.weight(.semibold)).lineLimit(1).fixedSize()
                        .padding(.horizontal, 8).padding(.vertical, 4)
                        .background(c.color, in: Capsule()).foregroundStyle(.black)
                        .padding(6)
                }
            }
            .frame(width: rect.width, height: rect.height)
            .position(x: rect.midX, y: rect.midY)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("\(c.title): \(item.headline)")
            .accessibilityAddTraits(.isButton)
    }
}

struct ItemSheet: View {
    let item: Item
    let scanner: Scanner
    @State private var found: Inspection?

    var body: some View {
        List {
            Section {
                HStack(alignment: .top, spacing: 14) {
                    if let picture = found?.picture {
                        Image(uiImage: picture).resizable().scaledToFit()
                            .frame(maxWidth: 110, maxHeight: 130).clipShape(RoundedRectangle(cornerRadius: 10))
                    }
                    VStack(alignment: .leading, spacing: 4) {
                        Text(item.verdict.certainty.title).font(.subheadline.weight(.semibold))
                            .foregroundStyle(item.verdict.certainty.color)
                        Text(item.headline).font(.title2.bold())
                        if let m = item.measurement { Text(m.summary).foregroundStyle(.secondary) }
                    }
                }
                ForEach([item.verdict.warning, item.verdict.caution].compactMap { $0 }, id: \.self) {
                    Label($0, systemImage: "exclamationmark.triangle.fill").foregroundStyle(.orange)
                }
            }
            Section("What it could be") {
                ForEach(item.verdict.guesses, id: \.name) { g in
                    LabeledContent(g.name) { Text(Double(g.probability), format: .percent.precision(.fractionLength(0))) }
                }
            }
            if let found {
                if !found.text.isEmpty { Section("Writing on it") { ForEach(found.text, id: \.self) { Text($0) } } }
                if !found.barcodes.isEmpty { Section("Barcode") { ForEach(found.barcodes, id: \.self) { Text($0) } } }
                if !found.secondOpinion.isEmpty {
                    Section("Second opinion from Apple's classifier") {
                        Text(found.secondOpinion.joined(separator: ", "))
                    }
                }
            } else { ProgressView() }
        }
        .textSelection(.enabled)
        .onAppear { scanner.inspect(item) { found = $0 } }
    }
}

struct AboutSheet: View {
    @ObservedObject var scanner: Scanner

    var body: some View {
        List {
            Section("How much to trust it") {
                row(.sure, "Several looks agree with a high score.")
                row(.likely, "Probably right. Check it if it matters.")
                row(.unsure, "It doesn't know, and shows its best guess.")
            }
            if let c = scanner.calibration {
                Section("Measured") {
                    Text("""
                    On \(c.testPhotos) test photos of kinds it wasn't tuned on, answers scored high enough for \
                    “Sure” were right \(c.surePrecision.formatted(.percent.precision(.fractionLength(0)))) of the \
                    time. It scored that high on \(c.sureCoverage.formatted(.percent.precision(.fractionLength(0)))) \
                    of photos. Real rooms are messier, so expect somewhat less.
                    """)
                }
            }
            if scanner.hasLiDAR {
                Section("Obstacle beeps") {
                    Text("Beeps from 2.5 m, and faster the closer you get. It can miss glass, mirrors, very dark or thin things, steps down, and anything lower than about 12 cm, so it can't replace a cane or your eyes.")
                }
            }
            Section {
                Text("Knows \(scanner.labelCount.formatted()) kinds of things. Works offline, and pictures never leave the phone.")
                Text("Don't use it to decide what is safe to eat, take, touch or drive past.")
            }
        }
    }

    private func row(_ c: Certainty, _ text: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(c.title).font(.headline).foregroundStyle(c.color)
            Text(text).foregroundStyle(.secondary)
        }
    }
}

struct CameraView: UIViewRepresentable {
    let session: ARSession
    func makeUIView(context: Context) -> ARSCNView {
        let view = ARSCNView()
        view.session = session
        view.automaticallyUpdatesLighting = false
        view.rendersContinuously = true
        return view
    }
    func updateUIView(_ view: ARSCNView, context: Context) {}
}

enum PictureLayout {
    /// The upright 3:4 picture fills the screen, centred, with the overflow cut off.
    static func rect(_ box: CGRect, in view: CGSize, aspect: CGFloat = 3.0 / 4) -> CGRect {
        let h = max(view.height, view.width / aspect), w = h * aspect
        return CGRect(x: box.minX * w + (view.width - w) / 2, y: box.minY * h + (view.height - h) / 2,
                      width: box.width * w, height: box.height * h)
    }
}

extension Certainty {
    var title: String {
        switch self {
        case .sure: "Sure"
        case .likely: "Likely"
        case .unsure: "Not sure"
        }
    }
    var color: Color {
        switch self {
        case .sure: .green
        case .likely: .yellow
        case .unsure: .white
        }
    }
}

extension Item {
    var headline: String {
        let n = verdict.name.prefix(1).uppercased() + verdict.name.dropFirst()
        return verdict.certainty == .unsure ? "Maybe: \(n)" : n
    }
}

extension Measurement {
    var summary: String {
        "\(RealityCheck.length(distance)) away, \(RealityCheck.length(width)) × \(RealityCheck.length(height))"
    }
}
