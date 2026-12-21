/// Inline Metal that zeroes threadgroup scratch in an MLXFast kernel body.
/// Fragments are shared by kernels with different headers, including
/// headerless kernels, so the code names the built-ins MLX adds to the
/// kernel signature instead of calling a header function.
///
/// Every thread of the threadgroup runs the result from uniform control flow,
/// with storage names, never pointer aliases. At the default `width` of 16
/// the storage is `alignas(16)`: 16-byte stores spread over all threads, then
/// 4-byte and byte stores for the remainder. A `width` of 4 or 2 keeps the
/// declared layout of storage that is not 16-byte aligned.
///
/// A name may carry an element count, `"As[pairs * 8 * LDA]"`: only that
/// prefix of a one-dimensional array is zeroed, because the kernel writes
/// nothing past it. `scripts/threadgroup_allowlist.json` records why.
package enum KernelScratch {
    /// Zero storage after its last use, so request data does not outlive the
    /// threadgroup. One barrier first, so no thread is still reading it, and
    /// none after: the threadgroup exits. Pass `barrier: false` only where an
    /// existing barrier already follows every use; the allowlist records the
    /// proof.
    package static func clear(_ names: String, barrier: Bool = true, width: Int = 16) -> String {
        emit(names, width: width, volatile: true, before: barrier, after: false)
    }

    /// Zero one element after its last use, from the only thread that still uses it,
    /// with no barrier: every other thread finished with the storage before an existing
    /// barrier, and this thread is the element's last reader. `index` is the element's
    /// flat index and `type` its element type, both Metal expressions. Calls together
    /// must cover every element the kernel wrote; the allowlist records the proof.
    package static func owned(_ name: String, at index: String, as type: String) -> String {
        "reinterpret_cast<volatile threadgroup \(type)*>(&\(name))[\(index)] = \(type)(0);\n"
    }

    /// Zero, at kernel entry, storage the kernel may read before it writes.
    /// Stores first, then one barrier before any use. Storage whose every
    /// read follows a complete write needs no initialization.
    package static func initialize(_ names: String, barrier: Bool = true, width: Int = 16)
        -> String
    {
        emit(names, width: width, volatile: false, before: false, after: barrier)
    }

    /// Splits `"a b[n * 4] c"` into names and optional element counts.
    private static func items(_ names: String) -> [(name: String, count: String?)] {
        var result: [(name: String, count: String?)] = []
        var depth = 0
        var item = ""
        for character in names + " " {
            if character == "[" { depth += 1 }
            if character == "]" { depth -= 1 }
            if character == " " && depth == 0 {
                if let open = item.firstIndex(of: "["), item.last == "]" {
                    let count = item[item.index(after: open)..<item.index(before: item.endIndex)]
                    result.append((name: String(item[..<open]), count: String(count)))
                } else if !item.isEmpty {
                    result.append((name: item, count: nil))
                }
                item = ""
            } else {
                item.append(character)
            }
        }
        precondition(depth == 0, "scratch element count")
        return result
    }

    private static func emit(
        _ names: String, width: Int, volatile: Bool, before: Bool, after: Bool
    ) -> String {
        precondition([16, 4, 2].contains(width), "scratch store width")
        let q = volatile ? "volatile " : ""
        let stores = items(names).map { item in
            let name = item.name
            // A whole array has a constant size; a prefix is bounded by it.
            let size = item.count.map {
                "const uint kscratch_bytes = metal::min(uint(sizeof(\(name))), uint(\($0)) * uint(sizeof(\(name)[0])))"
            } ?? "constexpr uint kscratch_bytes = sizeof(\(name))"
            let kind = item.count == nil ? "constexpr" : "const"
            var body = """
                {
                    \(size);
                    auto kscratch_base = reinterpret_cast<\(q)threadgroup uchar*>(&\(name));
                    \(kind) uint kscratch_words16 = \(width == 16 ? "kscratch_bytes / 16u" : "0u");
                    for (uint kscratch_i = kscratch_id; kscratch_i < kscratch_words16; kscratch_i += kscratch_count) {
                        reinterpret_cast<\(q)threadgroup uint4*>(kscratch_base)[kscratch_i] = uint4(0);
                    }

                """
            if width == 2 {
                body += """
                        for (uint kscratch_i = kscratch_id; kscratch_i < kscratch_bytes / 2u; kscratch_i += kscratch_count) {
                            reinterpret_cast<\(q)threadgroup ushort*>(kscratch_base)[kscratch_i] = 0;
                        }
                        for (uint kscratch_i = (kscratch_bytes & ~1u) + kscratch_id; kscratch_i < kscratch_bytes; kscratch_i += kscratch_count) {
                            kscratch_base[kscratch_i] = 0;
                        }
                    }

                    """
            } else {
                body += """
                        for (uint kscratch_i = kscratch_words16 * 4u + kscratch_id; kscratch_i < kscratch_bytes / 4u; kscratch_i += kscratch_count) {
                            reinterpret_cast<\(q)threadgroup uint*>(kscratch_base)[kscratch_i] = 0u;
                        }
                        for (uint kscratch_i = (kscratch_bytes & ~3u) + kscratch_id; kscratch_i < kscratch_bytes; kscratch_i += kscratch_count) {
                            kscratch_base[kscratch_i] = 0;
                        }
                    }

                    """
            }
            return body
        }.joined()
        let barrier = "metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);\n"
        return """
            {
                const uint kscratch_id = thread_index_in_threadgroup;
                const uint kscratch_count = threads_per_threadgroup.x * threads_per_threadgroup.y
                    * threads_per_threadgroup.z;
                \(before ? barrier : "")\(stores)\(after ? barrier : "")}

            """
    }
}
