// PagedAttentionResources.swift
//
// The paged-attention Metal source is compiled into this binary
// (`EmbeddedMetalSources`). No process reads it from a file, so the kernel a
// process compiles is covered by the binary's own signature.

#if canImport(CryptoKit)
import CryptoKit
#else
import Crypto
#endif
import Foundation

enum PagedAttentionResources {
    /// The paged-attention Metal source compiled into this binary.
    static let source = EmbeddedMetalSources.pagedAttention
}

/// SHA-256 digests of the Metal sources compiled into this binary, for a
/// launcher that must name the kernel source a process compiles.
public enum EmbeddedMetalSourceDigests {
    /// The SHA-256 (lowercase hex) of the paged-attention source: the bytes of
    /// `pagedattention.metal` at the commit this binary was built from.
    public static let pagedAttentionSHA256 = sha256(EmbeddedMetalSources.pagedAttention)

    static func sha256(_ source: String) -> String {
        SHA256.hash(data: Data(source.utf8)).map { String(format: "%02x", $0) }.joined()
    }
}
