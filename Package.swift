// swift-tools-version: 6.0
import Foundation
import PackageDescription

// Swift Package Manager support for React Native's SwiftPM autolinking
// (react-native >= 0.87). CocoaPods apps use react-native-learnkit.podspec instead.
// React Native resolves the two packages below relative to the alias it creates
// for this package at build/generated/autolinking/libs/ReactNativeLearnkit in the app.

let sourceDirs = ["cpp", "ios"]

// SwiftPM scans the whole target path for resources, so everything else at the
// package root (example app, node_modules, ...) is excluded. Listed dynamically
// because excluding a path that doesn't exist (e.g. in the npm tarball) warns.
let packageRoot = URL(fileURLWithPath: #filePath).deletingLastPathComponent().path
let nonSourceEntries = ((try? FileManager.default.contentsOfDirectory(atPath: packageRoot)) ?? [])
    .filter { !sourceDirs.contains($0) }

let package = Package(
    name: "ReactNativeLearnkit",
    platforms: [.iOS("15.1")],
    products: [
        .library(name: "ReactNativeLearnkit", targets: ["ReactNativeLearnkit"]),
    ],
    dependencies: [
        .package(name: "ReactNative", path: "../../../../xcframeworks"),
        .package(name: "React-GeneratedCode", path: "../../../ios"),
    ],
    targets: [
        .target(
            name: "ReactNativeLearnkit",
            dependencies: [
                .product(name: "ReactHeaders", package: "ReactNative"),
                .product(name: "ReactNativeHeaders", package: "ReactNative"),
                .product(name: "ReactNativeDependenciesHeaders", package: "ReactNative"),
                .product(name: "ReactAppHeaders", package: "React-GeneratedCode"),
            ],
            path: ".",
            exclude: nonSourceEntries + ["cpp/CMakeLists.txt"],
            sources: sourceDirs,
            publicHeadersPath: "ios",
            cxxSettings: [
                .headerSearchPath("cpp"),
                .define("DEBUG", .when(configuration: .debug)),
                .define("NDEBUG", .when(configuration: .release)),
                // Inference is slow unoptimized; the podspec and Android CMake build use -O3 too.
                .unsafeFlags(["-O3"]),
            ],
            linkerSettings: [
                .linkedFramework("Foundation"),
            ]
        ),
    ],
    cxxLanguageStandard: .cxx20
)
