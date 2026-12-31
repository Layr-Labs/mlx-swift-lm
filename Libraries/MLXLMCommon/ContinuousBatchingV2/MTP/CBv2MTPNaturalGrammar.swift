// Copyright © 2026 Eigen Labs.

import MLX

/// A drafter whose target verifies a greedy constrained row by the token the
/// target chooses without the constraint.
///
/// At temperature zero a constrained draw is the first maximum of the logits
/// over the allowed tokens. The first maximum over all tokens is the same
/// token whenever it is allowed, so a verified column needs the mask only
/// where the target's own choice is refused. Until then the round keeps what
/// a constraint costs its whole cohort: the target need not return every
/// row's full logits, the next drafts can be folded in behind the
/// verification, and no column is sampled in a launch of its own while the
/// GPU waits for the host.
public protocol CBv2MTPNaturalGrammarSource: CBv2MTPRequestStatefulDrafter {
    /// False keeps the constrained sampler for every verified column.
    var verifiesGrammarNaturally: Bool { get }
    var verifiedVocabularySize: Int { get }
    /// The target's logits `[1, 1, vocab]` at one verified column, from the
    /// hidden row `[1, 1, H]` that the round kept for it: the bits that a
    /// one-token decode step's head returns there.
    func verifiedLogits(hidden: MLXArray) -> MLXArray
    /// The round's constraint refused the target's choice: drop drafts that
    /// were folded ahead from it.
    func dropPrefold(requestState: any CBv2MTPRequestState)
}

/// A step sampler that can tell whether a greedy constrained draw is a given
/// unconstrained maximum, without a mask.
protocol CBv2NaturalConstraintSampler: CBv2BatchedConstrainedMTPSampler {
    /// True only if `token`, the target's first maximum over the vocabulary,
    /// is allowed at `row`'s next position, and so is its constrained greedy
    /// draw there. False asks the caller for that draw.
    func constraintAdmitsGreedy(_ token: Int, row: CBv2SamplerRow, vocabulary: Int) -> Bool
}

extension CBv2DefaultSampler: CBv2NaturalConstraintSampler {}

extension EngineLoopV2 {
    /// The source when this round may verify its constrained rows by the
    /// target's own tokens: every constrained row is greedy and outside a free
    /// span, and nothing but its constraint stands between the target's
    /// logits and its draw.
    func mtpNaturalGrammarSource(
        _ rows: [CBv2MTPRowWork], driver mtp: CBv2MTPRoundDriver
    ) -> (any CBv2MTPNaturalGrammarSource)? {
        guard rows.contains(where: { $0.rec.request.tokenConstraint != nil }),
            let source = mtp.drafter as? any CBv2MTPNaturalGrammarSource,
            mtp.naturalGrammarForTesting ?? source.verifiesGrammarNaturally,
            grammarMTPEnabled, nativeShutdownState == nil, logitDiagnostic == nil,
            sampler is any CBv2NaturalConstraintSampler,
            mtp.config.acceptance == .exact, mtp.config.verificationMode != .serialTarget,
            rows.allSatisfy({ row in
                let request = row.rec.request
                let sampling = request.sampling
                return request.tokenConstraint == nil
                    || (mtpFreeSpan(row.rec) == nil
                        && sampling.temperature < LogitsPipelineV2.greedyEpsilon
                        && sampling.topLogprobs == 0 && sampling.logitBias.isEmpty
                        && request.reasoningBudget == nil
                        && !CBv2MTPVerifyPenalties.appliesAny(sampling))
            })
        else { return nil }
        return source
    }

    /// `mtpSampleAndConfirmConstrainedPrefixes` for a round whose constrained
    /// rows follow its target tokens (`targets`, per row and column): the same
    /// prefixes, in the same order of confirmation. The targets are the
    /// constrained draws (`Verify.stepGrammarFailures`), or the target's own
    /// choices (`Verify.naturalGrammar`); `refused` holds the rows of which one
    /// such choice was replaced by a draw under the mask.
    func mtpConfirmTargetedConstrainedPrefixes(
        verify: CBv2MTPRoundInFlight.Verify, rows: [CBv2MTPGrammarRow], targets: [[Int]],
        draftPacket: [Int32], commonLimit: Int, independentWidths: Bool
    ) -> (prefixes: [CBv2RequestID: CBv2MTPGrammarPrefix], refused: Set<CBv2RequestID>) {
        guard let sampler = sampler as? any CBv2NaturalConstraintSampler else {
            preconditionFailure("CBv2 MTP: targeted grammar verification without its sampler")
        }
        var rows = rows
        let depth = verify.k
        let limit = independentWidths ? depth + 1 : commonLimit
        var prefixes = rows.map { _ in CBv2MTPGrammarPrefix() }
        var refused = Set<CBv2RequestID>()
        for column in 0 ..< limit {
            var active: [Int] = []
            var failedAtColumn = false
            for index in rows.indices where !prefixes[index].finished {
                if rows[index].nonFinite[column] {
                    prefixes[index].nonFinite = true
                    prefixes[index].finished = true
                    failedAtColumn = true
                } else {
                    active.append(index)
                }
            }
            if failedAtColumn && column > 0 && !independentWidths { break }
            guard !active.isEmpty else { break }
            var commonFinished = false
            for index in active {
                let context = rows[index].context
                let id = context.id
                var token = targets[index][column]
                if let failures = verify.stepGrammarFailures {
                    sampler.confirmBatchedConstrainedColumns(
                        [token], requestIDs: [id], maskFailures: [failures[id]?[column]])
                } else if let source = verify.naturalGrammar,
                    !sampler.constraintAdmitsGreedy(
                        token, row: context, vocabulary: source.verifiedVocabularySize)
                {
                    refused.insert(id)
                    let batch = rows[index].batchIndex
                    let logits = source.verifiedLogits(
                        hidden: verify.lastHidden[
                            batch ..< batch + 1, column ..< column + 1, 0...])
                    let sampled = sampler.sample(
                        logits: logits.reshaped([1, logits.dim(-1)]), params: [context.params],
                        requestIDs: [id], stepIndex: stepCount, pendingSampledTokens: nil,
                        rowContext: { [context] })
                    token = Int(sampled.asArray(Int32.self)[0])
                    CBv2CoreInstrumentation.recordHostSync()
                    sampler.confirmSampledTokens([token], requestIDs: [id])
                } else {
                    sampler.confirmBatchedConstrainedColumns(
                        [token], requestIDs: [id], maskFailures: [nil])
                }
                prefixes[index].tokens.append(token)
                rows[index].context.outputTokens.append(token)
                let failure = sampler.tokenConstraintFailure(for: id)
                prefixes[index].failure = failure
                let matches =
                    column < depth
                    && token == Int(draftPacket[rows[index].batchIndex * depth + column])
                if matches && failure == nil { prefixes[index].accepted += 1 }
                let finished =
                    !matches || failure != nil || rows[index].stopTokens.contains(token)
                    || rows[index].context.outputTokens.count >= context.maxTokens
                prefixes[index].finished = finished
                commonFinished = commonFinished || finished
            }
            if !independentWidths && commonFinished { break }
        }
        return (Dictionary(uniqueKeysWithValues: zip(rows.map(\.context.id), prefixes)), refused)
    }
}
