// Copyright © 2026 Eigen Labs.

/// Set while the engine builds a verify window whose positions must have the
/// bits they would have in plain steps of one request: MLX multiplies one row
/// with another kernel than two or more, and the two round differently
/// (`CBv2MTPDrafter.verifiesLoneGrammarRowAsPlainSteps`).
public enum CBv2MTPPlainStepWindow {
    @TaskLocal public static var active = false
}
