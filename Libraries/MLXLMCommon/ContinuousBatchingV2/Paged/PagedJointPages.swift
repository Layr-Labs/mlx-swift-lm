// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX

/// Where the attention of a joint window finds each request's keys and values:
/// the group's segments, and a page table and length per request. For a reader
/// that takes its selected rows straight from the pages instead of from
/// `PagedJointSelectedGather`'s copy.
package struct PagedJointPages {
    /// Segments a reader binds, always as many: one kernel to compile and check at
    /// load. The app's 64 MB segments hold 16,384 tokens each; a window in more than
    /// eight of them keeps the copy.
    package static let segmentLimit = 8
    package static let maximumRequests = PagedJointSelectedGather.maximumRequests

    /// `[2, pages, 2, 16, 256]` each, filled up to `segmentLimit`.
    package let storage: [MLXArray]
    /// Per segment the pages around it (exclusive), and where its values start.
    package let bounds: MLXArray
    package let valueOffsets: MLXArray
    /// A page table per request, filled up to `maximumRequests`.
    package let tables: [MLXArray]
    /// Each request's length (four entries), then the queries per request.
    package let layout: MLXArray
    /// The joint write a reader has to follow.
    package let written: MLXArray
    private let finish: (MLXArray) -> Void

    package init(
        storage: [MLXArray], bounds: MLXArray, valueOffsets: MLXArray, tables: [MLXArray],
        lengths: [Int32], width: Int, written: MLXArray, finish: @escaping (MLXArray) -> Void
    ) {
        let unused = Self.maximumRequests - tables.count
        self.storage = storage
        self.bounds = bounds
        self.valueOffsets = valueOffsets
        self.tables = tables + repeatElement(tables[0], count: unused)
        let padding = [Int32](repeating: 0, count: unused)
        layout = MLXArray(lengths + padding + [Int32(width)])
        self.written = written
        self.finish = finish
    }

    /// Orders later writes of the group behind `fence`, an output of the last
    /// launch that reads the pages.
    package func finished(_ fence: MLXArray) { finish(fence) }
}

extension PagedJointSelectedGather {
    /// The pages of `requests` for a reader of its own, under `gather`'s
    /// conditions; nil, with nothing changed, where `gather` would not run either or
    /// the window lies in more than `segmentLimit` segments.
    static func pages(
        group: PagedKVGroup, requests: [Request], width: Int
    ) -> PagedJointPages? {
        let ids = Array(Set(requests.flatMap(\.plan.segmentIDs))).sorted()
        guard accepts(group: group), (1 ... maximumRequests).contains(requests.count),
            (1 ... 6).contains(width), !ids.isEmpty,
            ids.count <= PagedJointPages.segmentLimit,
            requests.allSatisfy({
                $0.offset >= minimumOffset && $0.keyTokens >= $0.offset + width && $0.length > 0
                    && $0.plan.pageCount * group.pageSize >= $0.length
            })
        else { return nil }
        let count = PagedJointPages.segmentLimit
        let segments = ids.map { index -> PagedKVSegment in
            guard let segment = group.segments[index] else {
                preconditionFailure("joint pages name an uncommitted segment")
            }
            return segment
        }
        var storage = segments.map(\.storage)
        storage.append(contentsOf: repeatElement(storage[0], count: count - storage.count))
        let metadata = PagedSegmentBindingCache.metadata(bindingCount: count, segments: segments)
        return PagedJointPages(
            storage: storage, bounds: metadata.bounds, valueOffsets: metadata.valueOffsets,
            tables: requests.map(\.plan.table), lengths: requests.map { Int32($0.length) },
            width: width, written: group.writeFence, finish: { group.writeFence = $0 })
    }
}
