import SwiftUI

@main
struct SpotterApp: App {
    var body: some Scene {
        WindowGroup { ScannerView().preferredColorScheme(.dark) }
    }
}
