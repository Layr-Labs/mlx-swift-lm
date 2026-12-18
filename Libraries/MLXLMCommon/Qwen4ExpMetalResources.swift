import Foundation

/// Qwen sources share the paged kernel's sealed-app boundary and its bundle
/// discovery (`PagedAttentionResources.resourceBundles`). SwiftPM's generated
/// Bundle.module accessor does not understand our app packaging.
enum Qwen4ExpMetalResources {
    static let names = ["gemm", "quantized_utils", "quantized"]

    enum ResourceError: Error, CustomStringConvertible {
        case missing(String)
        case outsideApp(String)
        case conflicting(String)

        var description: String {
            switch self {
            case .missing(let name):
                return "Required Qwen4 Metal resource is missing or empty: \(name)"
            case .outsideApp(let name):
                return "Qwen4 Metal resource escapes the signed app: \(name)"
            case .conflicting(let name):
                return "Conflicting Qwen4 Metal resources: \(name)"
            }
        }
    }

    static func load(
        _ name: String,
        executableURL: URL? = Bundle.main.executableURL,
        developmentSearchRoots: [URL]? = nil
    ) throws -> String {
        precondition(names.contains(name))
        let sealed = PagedAttentionResources.packagedAppResourcesURL(executableURL: executableURL)
        let roots =
            sealed.map { [$0] }
            ?? developmentSearchRoots
            ?? PagedAttentionResources.developmentRoots(executableURL: executableURL)
        var source: String?
        var visited = Set<String>()
        var bundles: [URL] = []
        for root in roots {
            if root.pathExtension == "bundle" {
                bundles.append(root)
            }
            bundles += PagedAttentionResources.resourceBundles(in: root)
        }
        for bundle in bundles {
            // `Bundle` finds the resource in both SwiftPM layouts: the bundle
            // root, or `Contents/Resources/` (the SwiftPM of Swift 6.4).
            guard
                let file = Bundle(url: bundle)?.url(
                    forResource: name, withExtension: "metal", subdirectory: "Qwen4Metal")?
                    .resolvingSymlinksInPath().standardizedFileURL
            else { continue }
            if let sealed,
                !file.path.hasPrefix(
                    sealed.standardizedFileURL.path + "/")
            {
                throw ResourceError.outsideApp(name)
            }
            guard visited.insert(file.path).inserted,
                let candidate = try? String(contentsOf: file, encoding: .utf8),
                !candidate.isEmpty
            else { continue }
            if let source, source != candidate { throw ResourceError.conflicting(name) }
            source = candidate
        }
        guard let source else { throw ResourceError.missing(name) }
        return source
    }
}
