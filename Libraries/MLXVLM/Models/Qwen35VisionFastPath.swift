// Copyright © 2026 Eigen Labs.
//
// Opt-in exact tables for the Qwen 3.5/3.6/3.8 vision tower
// (`qwen3_5*` / `qwen3_6*` / `qwen3_8*` vision contracts):
// `DARKBLOOM_QWEN35_VISION_FAST_PATH` (default off; an `on` word enables it
// for the listed vision model types and M3/M4/M5 GPU families only).
//
// The parent tower builds the per-patch bilinear corners, the per-token rotary
// coordinates and the per-frame attention segment bounds with MLX graph ops,
// then recomputes cos/sin/tile twice in every block. The host builds the same
// integer and float32 tables once per forward; values, dtypes and summation
// order are the parent's expressions, so every output bit is unchanged.

import Foundation

enum Qwen35VisionFastPath {
    static let envFlag = "DARKBLOOM_QWEN35_VISION_FAST_PATH"

    static let supportedVisionModelTypes: Set<String> = [
        "qwen3_5", "qwen3_5_vision", "qwen3_5_moe", "qwen3_5_moe_vision",
        "qwen3_6", "qwen3_6_vision", "qwen3_6_moe", "qwen3_6_moe_vision",
        "qwen3_8", "qwen3_8_vision", "qwen3_8_moe", "qwen3_8_moe_vision",
    ]

    /// GPU families measured for the serving fleet: M3 (15), M4 (16), M5 (17).
    /// Unknown families (`0`) and older families keep the parent path.
    static let supportedChipFamilies: Set<Int> = [15, 16, 17]

    struct Grid: Equatable, Sendable {
        let t: Int
        let h: Int
        let w: Int
    }

    /// `on` words (`1`, `true`, `yes`, `on`, trimmed, any case); unset or any
    /// other value leaves the parent tower unchanged.
    static func enabled(environment: [String: String]) -> Bool {
        guard
            let raw = environment[envFlag]?.trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased()
        else { return false }
        return ["1", "true", "yes", "on"].contains(raw)
    }

    static func supports(
        visionModelType: String, chipFamily: Int, enabled: Bool
    ) -> Bool {
        enabled && supportedVisionModelTypes.contains(visionModelType)
            && supportedChipFamilies.contains(chipFamily)
    }

    static func matchesGrid(_ grids: [Grid], merge: Int, rows: Int) -> Bool {
        guard merge > 0, rows > 0, rows <= Int(Int32.max) else { return false }
        var remaining = rows
        for grid in grids {
            guard grid.t > 0, grid.h > 0, grid.w > 0,
                grid.h.isMultiple(of: merge), grid.w.isMultiple(of: merge),
                grid.h <= remaining / grid.w / grid.t
            else { return false }
            remaining -= grid.h * grid.w * grid.t
        }
        return remaining == 0
    }

    struct CornerTables: Equatable, Sendable {
        let gridSizes: [Int]
        /// Four corners in row-major `[h, w]` order, concatenated across grids.
        let indices: [[Int32]]
        /// Bilinear weights in float32, concatenated across grids.
        let weights: [[Float]]
    }

    /// The parent `positionalEmbeddings` index/weight construction, on the host
    /// in the same float32 operation order.
    static func cornerTables(grids: [Grid], numGridPerSide: Int) -> CornerTables {
        let maxIndex = numGridPerSide - 1
        var gridSizes: [Int] = []
        gridSizes.reserveCapacity(grids.count)
        var indices: [[Int32]] = Array(repeating: [], count: 4)
        var weights: [[Float]] = Array(repeating: [], count: 4)

        for grid in grids {
            let h = grid.h
            let w = grid.w
            guard h > 0, w > 0 else {
                gridSizes.append(max(0, h * w))
                continue
            }
            gridSizes.append(h * w)

            let hDenominator = Float(max(1, h - 1))
            let wDenominator = Float(max(1, w - 1))
            var hLinspace = [Float](repeating: 0, count: h)
            for i in 0 ..< h {
                let scaled = Float(i) * Float(maxIndex)
                hLinspace[i] = scaled / hDenominator
            }
            var wLinspace = [Float](repeating: 0, count: w)
            for j in 0 ..< w {
                let scaled = Float(j) * Float(maxIndex)
                wLinspace[j] = scaled / wDenominator
            }

            var hFloor = [Int32](repeating: 0, count: h)
            var hCeil = [Int32](repeating: 0, count: h)
            var dh = [Float](repeating: 0, count: h)
            let maxIndex32 = Int32(maxIndex)
            for i in 0 ..< h {
                let floorValue = Int32(hLinspace[i])
                hFloor[i] = floorValue
                let ceilCandidate = floorValue &+ 1
                hCeil[i] = min(ceilCandidate, maxIndex32)
                dh[i] = hLinspace[i] - Float(floorValue)
            }
            var wFloor = [Int32](repeating: 0, count: w)
            var wCeil = [Int32](repeating: 0, count: w)
            var dw = [Float](repeating: 0, count: w)
            for j in 0 ..< w {
                let floorValue = Int32(wLinspace[j])
                wFloor[j] = floorValue
                let ceilCandidate = floorValue &+ 1
                wCeil[j] = min(ceilCandidate, maxIndex32)
                dw[j] = wLinspace[j] - Float(floorValue)
            }

            let side = Int32(numGridPerSide)
            let count = h * w
            for corner in 0 ..< 4 {
                indices[corner].reserveCapacity(indices[corner].count + count)
                weights[corner].reserveCapacity(weights[corner].count + count)
            }
            for i in 0 ..< h {
                let baseH = hFloor[i] &* side
                let baseHCeil = hCeil[i] &* side
                let oneMinusDh = Float(1) - dh[i]
                for j in 0 ..< w {
                    let oneMinusDw = Float(1) - dw[j]
                    indices[0].append(baseH &+ wFloor[j])
                    indices[1].append(baseH &+ wCeil[j])
                    indices[2].append(baseHCeil &+ wFloor[j])
                    indices[3].append(baseHCeil &+ wCeil[j])
                    weights[0].append(oneMinusDh * oneMinusDw)
                    weights[1].append(oneMinusDh * dw[j])
                    weights[2].append(dh[i] * oneMinusDw)
                    weights[3].append(dh[i] * dw[j])
                }
            }
        }
        return CornerTables(gridSizes: gridSizes, indices: indices, weights: weights)
    }

    /// The parent `rotaryPositionEmbedding` height/width coordinate indices.
    /// The parent broadcasts `[mergedH, mergedW, merge, merge]` in row-major
    /// order and tiles each grid's coordinates across its temporal frames.
    static func rotaryCoordinates(grids: [Grid], merge: Int) -> (h: [Int32], w: [Int32]) {
        guard merge > 0 else { return ([], []) }
        var hCoordinates: [Int32] = []
        var wCoordinates: [Int32] = []
        for grid in grids {
            let mergedH = grid.h / merge
            let mergedW = grid.w / merge
            guard mergedH > 0, mergedW > 0, grid.t > 0 else { continue }
            let perFrame = mergedH * mergedW * merge * merge
            hCoordinates.reserveCapacity(hCoordinates.count + perFrame * grid.t)
            wCoordinates.reserveCapacity(wCoordinates.count + perFrame * grid.t)
            for _ in 0 ..< grid.t {
                for blockRow in 0 ..< mergedH {
                    for blockColumn in 0 ..< mergedW {
                        for intraRow in 0 ..< merge {
                            let hIndex = Int32(blockRow * merge + intraRow)
                            for intraColumn in 0 ..< merge {
                                hCoordinates.append(hIndex)
                                wCoordinates.append(
                                    Int32(blockColumn * merge + intraColumn))
                            }
                        }
                    }
                }
            }
        }
        return (hCoordinates, wCoordinates)
    }

    /// The parent `cumulativeSequenceLengths` values as host integers: one
    /// attention segment per temporal frame, with a leading zero.
    static func segmentBoundaries(grids: [Grid]) -> [Int] {
        var boundaries = [0]
        var running = 0
        for grid in grids {
            let perFrame = grid.h * grid.w
            guard grid.t > 0 else { continue }
            for _ in 0 ..< grid.t {
                running += perFrame
                boundaries.append(running)
            }
        }
        return boundaries
    }
}
