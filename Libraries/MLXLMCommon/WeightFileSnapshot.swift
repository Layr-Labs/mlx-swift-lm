import Foundation
import MLX

/// The files of one model directory as the process that loads it verified them.
///
/// A serving process can measure a snapshot's files before it loads them. Weight loads then
/// choose the files to load from ``fileNames`` and read each one through
/// ``source(named:)`` instead of listing the directory and opening its paths again, so a
/// change to the directory after the measurement (a file added, removed or renamed, or a
/// folder above it replaced by a link) changes neither which files load nor which bytes
/// they hold.
public protocol WeightFileSnapshot: AnyObject, Sendable {
    /// Every verified file's path below the directory, with `/` between components.
    var fileNames: Set<String> { get }

    /// The verified bytes of the file under `name`, one of ``fileNames``. Throws when the
    /// snapshot did not verify `name`.
    func source(named name: String) throws -> any WeightFileSource
}

/// The process-wide resolver that weight loads ask for the verified snapshot of a directory.
///
/// ``loadWeights(modelDirectory:model:quantization:perLayerQuantization:weightFileSelection:excludedComponents:componentLoading:)-858j8``
/// and the loaders that list a directory's `safetensors` files ask it for the directory
/// they load. Without a resolver, or when it returns `nil`, they list and open the
/// directory's files as before. The resolver is process-wide rather than task-local, like
/// `WeightFileSources`, because loaders read on dispatch threads.
public enum WeightFileSnapshots {
    /// Returns the verified snapshot of a directory, `nil` to read the directory itself, or
    /// throws to fail the load.
    public typealias Resolver = @Sendable (URL) throws -> (any WeightFileSnapshot)?

    private static let lock = NSLock()
    nonisolated(unsafe) private static var resolver: Resolver?

    /// Install `resolver` for every later load in the process, or remove it with `nil`.
    public static func setResolver(_ resolver: Resolver?) {
        lock.withLock { self.resolver = resolver }
    }

    /// The installed resolver's snapshot of `directory`, or `nil` when there is no resolver
    /// or it has none.
    public static func snapshot(for directory: URL) throws -> (any WeightFileSnapshot)? {
        guard let resolver = lock.withLock({ resolver }) else { return nil }
        return try resolver(directory)
    }
}

/// A `safetensors` file a load reads. A file of a verified snapshot carries its verified
/// source and is read only through it; any other file is read by its URL as before.
package struct CheckpointFile: Sendable {
    package let url: URL
    package let source: (any WeightFileSource)?

    package init(url: URL, source: (any WeightFileSource)? = nil) {
        self.url = url
        self.source = source
    }

    /// The file's arrays, read lazily, and metadata.
    package func loadArraysAndMetadata(stream: StreamOrDevice = .cpu) throws -> (
        [String: MLXArray], [String: String]
    ) {
        guard let source else { return try MLX.loadArraysAndMetadata(url: url, stream: stream) }
        return try MLX.loadArraysAndMetadata(source: source, url: url, stream: stream)
    }
}

extension WeightFileSnapshot {
    /// The verified file under `name` in `directory`, which this snapshot describes.
    package func file(named name: String, in directory: URL) throws -> CheckpointFile {
        CheckpointFile(url: directory.appendingPathComponent(name), source: try source(named: name))
    }

    /// The verified bytes under `name`.
    package func contents(of name: String) throws -> Data {
        let source = try source(named: name)
        var bytes = Data(count: source.byteCount)
        try bytes.withUnsafeMutableBytes { try source.read(into: $0, at: 0) }
        return bytes
    }

    /// The names of the verified `safetensors` files directly in the directory, in name order.
    package var topLevelSafetensorNames: [String] {
        fileNames.filter {
            !$0.contains("/") && !$0.hasPrefix(".")
                && ($0 as NSString).pathExtension == "safetensors"
        }.sorted()
    }
}

/// The `safetensors` files directly in `directory`, as its verified snapshot lists them and
/// bound to their verified sources; `nil` when no verified snapshot describes `directory`.
///
/// Loaders that would list the directory use this first, so a loading process that verified
/// the directory reads exactly the files it verified.
package func verifiedTopLevelSafetensorFiles(in directory: URL) throws -> [CheckpointFile]? {
    guard let snapshot = try WeightFileSnapshots.snapshot(for: directory) else { return nil }
    return try snapshot.topLevelSafetensorNames.map { try snapshot.file(named: $0, in: directory) }
}

/// `path` as a name below a snapshot's directory: `.` components and empty components
/// removed; `nil` for an absolute path, an empty one, or one with a `..` component.
package func snapshotRelativeName(_ path: String) -> String? {
    guard !path.hasPrefix("/") else { return nil }
    var parts: [Substring] = []
    for part in path.split(separator: "/", omittingEmptySubsequences: true) {
        switch part {
        case ".": continue
        case "..": return nil
        default: parts.append(part)
        }
    }
    return parts.isEmpty ? nil : parts.joined(separator: "/")
}
