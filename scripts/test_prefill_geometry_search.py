#!/usr/bin/env python3
"""Stdlib unittest coverage for scripts/prefill_geometry_search.py."""

from __future__ import annotations

import json
import math
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import prefill_geometry_search as pgs  # noqa: E402


def make_receipt(
    *,
    chunk: int = 1024,
    stripe: int | None = None,
    prompt_tokens: int = 8192,
    prefill_ms: float = 1234.5,
    peak: int | None = 1_000_000,
    schema: int = 2,
    generated: int = 1024,
) -> dict:
    submitted = 10.0
    data = {
        "schemaVersion": schema,
        "modelPath": "/path/to/model",
        "modelRevision": "0" * 40,
        "sourceRevision": "abcdef0",
        "mlxSwiftRevision": pgs.BASE_COMMIT,
        "profile": "prefill",
        "promptSHA256": "a" * 64,
        "promptTokenIDs": list(range(prompt_tokens)),
        "generatedTokenIDs": [0] * generated,
        "requestedGeneratedTokens": 1024,
        "generatedText": "",
        "phaseMetrics": {
            "promptTokens": prompt_tokens,
            "submittedAt": submitted,
            "firstTokenAt": submitted + prefill_ms / 1000.0,
            "lastTokenAt": submitted + prefill_ms / 1000.0 + 1.0,
            "generatedTokens": generated,
        },
        "prefillChunk": chunk,
        "soloStripe": stripe,
        "mtpDepth": 0,
        "routeSummary": {},
        "gpuLockOwner": "lane",
        "peakMemoryBytes": peak,
    }
    return data


class GeometryTests(unittest.TestCase):
    def test_canonical_ignores_stripe_at_or_below_chunk(self) -> None:
        self.assertEqual(pgs.Geometry(512, 512).canonical, pgs.Geometry(512, None))
        self.assertEqual(pgs.Geometry(512, 256).canonical, pgs.Geometry(512, None))
        self.assertEqual(pgs.Geometry(512, 1024).canonical, pgs.Geometry(512, 1024))
        self.assertFalse(pgs.Geometry(512, 512).stripe_on)
        self.assertEqual(pgs.Geometry(512, 1024).solo_chunk, 1024)
        self.assertEqual(pgs.Geometry(512, None).solo_chunk, 512)

    def test_geometry_rejects_invalid_values(self) -> None:
        for bad in (0, -1, True, 1.5):
            with self.subTest(chunk=bad):
                with self.assertRaises(pgs.GeometrySearchError):
                    pgs.Geometry(bad)  # type: ignore[arg-type]
        for bad in (0, -8, False, 2.5):
            with self.subTest(stripe=bad):
                with self.assertRaises(pgs.GeometrySearchError):
                    pgs.Geometry(512, bad)  # type: ignore[arg-type]

    def test_labels_flags_and_dict_round_trip(self) -> None:
        off = pgs.Geometry(512, None)
        on = pgs.Geometry(512, 2048)
        self.assertEqual(off.label(), "chunk=512,stripe=off")
        self.assertEqual(on.flags(), ["--prefill-chunk", "512", "--solo-stripe", "2048"])
        self.assertEqual(off.flags(), ["--prefill-chunk", "512"])
        for geometry in (off, on):
            self.assertEqual(pgs.Geometry.from_dict(geometry.to_dict()), geometry)


class ChunkPlanTests(unittest.TestCase):
    def test_solo_stripe_widens_chunks_and_ignored_stripe_does_not(self) -> None:
        self.assertEqual(pgs.plan_chunks(40, pgs.Geometry(16, 48)), [40])
        self.assertEqual(
            pgs.plan_chunks(8192, pgs.Geometry(512, 2048)),
            [2048, 2048, 2048, 2048],
        )
        self.assertEqual(
            pgs.plan_chunks(100, pgs.Geometry(32, 16)),
            [32, 32, 32, 4],
        )

    def test_company_uses_plain_chunk_only(self) -> None:
        self.assertEqual(
            pgs.plan_chunks(1300, pgs.Geometry(512, 2048), solo=False),
            [512, 512, 276],
        )
        self.assertEqual(
            pgs.plan_chunks(600, pgs.Geometry(512, 1024), solo=True),
            [600],
        )

    def test_alignment_grid_cuts_at_multiples_and_prompt_end(self) -> None:
        self.assertEqual(pgs.plan_chunks(600, pgs.Geometry(512, None), alignment=256),
                         [256, 256, 88])
        self.assertEqual(pgs.plan_chunks(620, pgs.Geometry(512, None), alignment=256),
                         [256, 256, 108])
        self.assertEqual(pgs.plan_chunks(256, pgs.Geometry(512, None), alignment=256),
                         [256])

    def test_plan_partition_invariants(self) -> None:
        for prompt in (1, 127, 512, 513, 4096, 10000):
            for geometry in (pgs.Geometry(512, None), pgs.Geometry(512, 2048),
                             pgs.Geometry(2048, 8192)):
                cuts = pgs.plan_chunks(prompt, geometry)
                self.assertEqual(sum(cuts), prompt)
                self.assertTrue(all(0 < cut <= geometry.solo_chunk for cut in cuts))
                if len(cuts) > 1:
                    self.assertTrue(all(cut == geometry.solo_chunk for cut in cuts[:-1]))

    def test_capacity_stripe_fallback_degrades_to_plain_chunk(self) -> None:
        self.assertEqual(
            pgs.plan_chunks(4096, pgs.Geometry(512, 2048)),
            [2048, 2048],
        )
        self.assertEqual(
            pgs.plan_chunks(4096, pgs.Geometry(512, 2048), stripe_fits_capacity=False),
            [512] * 8,
        )
        self.assertEqual(
            pgs.plan_chunks(4096, pgs.Geometry(512, 2048), solo=False,
                            stripe_fits_capacity=False),
            [512] * 8,
        )

    def test_invalid_prompt_or_alignment_rejected(self) -> None:
        with self.assertRaises(pgs.GeometrySearchError):
            pgs.plan_chunks(0, pgs.Geometry(512))
        with self.assertRaises(pgs.GeometrySearchError):
            pgs.plan_chunks(10, pgs.Geometry(512), alignment=0)


class DomainTests(unittest.TestCase):
    def test_lattice_alignment_and_counts(self) -> None:
        domain = pgs.SearchDomain(
            granularity=256, chunk_min=500, chunk_max=1024, stripe_max=1024
        )
        lattice = domain.lattice()
        self.assertEqual(len(lattice), 6)
        self.assertIn(pgs.Geometry(512, None), lattice)
        self.assertIn(pgs.Geometry(512, 768), lattice)
        self.assertIn(pgs.Geometry(1024, None), lattice)
        self.assertNotIn(pgs.Geometry(768, 512), lattice)
        self.assertTrue(all(g.prefill_chunk % 256 == 0 for g in lattice))

    def test_validate_rejects_unaligned_out_of_range_and_disabled_stripe(self) -> None:
        domain = pgs.SearchDomain(
            granularity=256, chunk_min=512, chunk_max=1024, stripe_max=1536
        )
        for bad in (pgs.Geometry(640), pgs.Geometry(256), pgs.Geometry(2048),
                    pgs.Geometry(512, 640), pgs.Geometry(512, 2048)):
            with self.assertRaises(pgs.GeometrySearchError):
                domain.validate_geometry(bad)
        no_stripe = pgs.SearchDomain(
            granularity=256, chunk_min=512, chunk_max=1024, stripe_max=1024,
            allow_stripe=False,
        )
        with self.assertRaises(pgs.GeometrySearchError):
            no_stripe.validate_geometry(pgs.Geometry(512, 1024))
        self.assertEqual(len(no_stripe.lattice()), 3)

    def test_empty_domain_rejected(self) -> None:
        domain = pgs.SearchDomain(granularity=512, chunk_min=100, chunk_max=400,
                                  stripe_max=400)
        with self.assertRaises(pgs.GeometrySearchError):
            domain.lattice()


class ReceiptTests(unittest.TestCase):
    def test_valid_receipt_conversion_canonicalizes_ignored_stripe(self) -> None:
        obs = pgs.observation_from_receipt(
            make_receipt(chunk=1024, stripe=1024, prefill_ms=1500.0, peak=12),
            source="r.json",
        )
        self.assertEqual(obs.geometry, pgs.Geometry(1024, None))
        self.assertAlmostEqual(obs.prefill_ms, 1500.0)
        self.assertEqual(obs.prompt_tokens, 8192)
        self.assertEqual(obs.peak_memory_bytes, 12)
        self.assertEqual(obs.source, "r.json")

    def test_invalid_receipts_rejected(self) -> None:
        base = make_receipt()
        missing_peak = dict(base)
        del missing_peak["peakMemoryBytes"]
        missing_rev = dict(base)
        del missing_rev["modelRevision"]
        missing_ids = dict(base)
        del missing_ids["promptTokenIDs"]
        bad_phase = {**make_receipt()["phaseMetrics"], "firstTokenAt": 10.0}
        bad_payloads = [
            "not an object",
            make_receipt(schema=1),
            {**base, "schemaVersion": True},
            {**base, "schemaVersion": 2.0},
            {**base, "profile": "decode"},
            {**base, "profile": "full"},
            {**base, "profile": "stock"},
            {**base, "mtpDepth": 1},
            {**base, "mtpDepth": 0.0},
            {**base, "outputParity": "fast"},
            {**base, "verificationRoute": "route"},
            {**base, "phaseMetrics": None},
            {**base, "phaseMetrics": {**base["phaseMetrics"],
                                      "submittedAt": True}},
            {**base, "phaseMetrics": {**base["phaseMetrics"],
                                      "firstTokenAt": float("inf")}},
            {**base, "phaseMetrics": bad_phase},
            {**base, "phaseMetrics": {**base["phaseMetrics"], "promptTokens": 8191}},
            {**base, "phaseMetrics": {**base["phaseMetrics"], "generatedTokens": 1}},
            {**base, "prefillChunk": 0},
            {**base, "prefillChunk": "1024"},
            {**base, "prefillChunk": 1024.9},
            {**base, "prefillChunk": True},
            {**base, "soloStripe": 0},
            {**base, "soloStripe": "2048"},
            {**base, "soloStripe": 2048.0},
            {**base, "peakMemoryBytes": "big"},
            {**base, "peakMemoryBytes": "10"},
            {**base, "peakMemoryBytes": True},
            {**base, "peakMemoryBytes": 10.5},
            {**base, "peakMemoryBytes": 0},
            {**base, "peakMemoryBytes": None},
            missing_peak,
            missing_rev,
            {**base, "modelRevision": "short"},
            {**base, "modelRevision": "g" * 40},
            {**base, "promptSHA256": "A" * 64},
            {**base, "gpuLockOwner": "   "},
            {**base, "routeSummary": {"mtp": 1}},
            missing_ids,
            {**base, "promptTokenIDs": list(range(8191))},
            {**base, "requestedGeneratedTokens": 1023},
            {**base, "generatedTokenIDs": [0] * 1023},
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(pgs.GeometrySearchError):
                    pgs.observation_from_receipt(payload)
        with self.assertRaises(pgs.GeometrySearchError):
            pgs.observation_from_receipt(make_receipt(generated=0))
        with self.assertRaises(pgs.GeometrySearchError):
            pgs.Observation(pgs.Geometry(512), 1000, 10.0, 0, "s", "x")
        with self.assertRaises(pgs.GeometrySearchError):
            pgs.Observation(pgs.Geometry(512), 1000, 10.0, -1, "s", "x")

    def test_strict_json_rejects_duplicate_keys_and_nonfinite_numbers(self) -> None:
        with self.assertRaises(pgs.GeometrySearchError) as duplicate:
            pgs.strict_json_loads(
                '{"schemaVersion": 2, "schemaVersion": 2}', source="dup")
        self.assertIn("duplicate", str(duplicate.exception))
        for text in ('{"x": Infinity}', '{"x": NaN}', '{"x": 1e999}'):
            with self.subTest(text=text):
                with self.assertRaises(pgs.GeometrySearchError):
                    pgs.strict_json_loads(text, source="bad")

    def test_load_receipts_directory_collects_valid_and_reports_bad(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            valid_json = json.dumps(make_receipt(chunk=2048))
            (root / "good.json").write_text(valid_json)
            (root / "bad.json").write_text(json.dumps({"schemaVersion": 2}))
            (root / "junk.json").write_text("not json")
            (root / "duplicate.json").write_text(
                '{"schemaVersion": 2, "schemaVersion": 2}')
            (root / "overflow.json").write_text(
                valid_json.replace('"submittedAt": 10.0', '"submittedAt": 1e999'))
            (root / "infinity.json").write_text(
                valid_json.replace('"submittedAt": 10.0', '"submittedAt": Infinity'))
            observations, errors = pgs.load_receipts([str(root)])
            self.assertEqual(len(observations), 1)
            self.assertEqual(observations[0].geometry, pgs.Geometry(2048, None))
            self.assertEqual(len(errors), 5)
            with self.assertRaises(pgs.GeometrySearchError):
                pgs.load_receipts([str(root / "missing")])

    def test_aggregate_takes_median_and_combines_sources(self) -> None:
        a = pgs.Observation(pgs.Geometry(512), 1000, 10.0, 100, "a", "receipt")
        b = pgs.Observation(pgs.Geometry(512), 1000, 14.0, 300, "b", "receipt")
        c = pgs.Observation(pgs.Geometry(512), 1000, 12.0, None, "c", "receipt")
        rows = pgs.aggregate_observations([c, b, a])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].prefill_ms, 12.0)
        self.assertEqual(rows[0].peak_memory_bytes, 200)
        self.assertIn("a", rows[0].source)
        self.assertIn("b", rows[0].source)


class HistoricalAndMemoryTests(unittest.TestCase):
    def test_historical_ledger_shape_and_labels(self) -> None:
        rows = pgs.historical_observations()
        self.assertEqual(len(rows), 12)
        self.assertEqual({o.prompt_tokens for o in rows}, {8192, 32768})
        self.assertTrue(all(o.kind == "historical_ledger" for o in rows))
        self.assertTrue(all("qwen36-a3b" in o.source for o in rows))
        peaks = [o for o in rows if o.peak_memory_bytes is not None]
        self.assertEqual(len(peaks), 3)

    def test_memory_model_fits_linear_surface_and_predicts(self) -> None:
        intercept = 2 * pgs.GIB
        slope = 32.0
        observations = []
        for chunk, prompt_tokens, ms in (
            (1024, 2048, 10.0), (2048, 2048, 11.0), (1024, 4096, 12.0)
        ):
            observations.append(
                pgs.Observation(
                    pgs.Geometry(chunk), prompt_tokens, ms,
                    int(intercept + slope * chunk * prompt_tokens), "s", "receipt",
                )
            )
        model = pgs.fit_memory_model(observations)
        self.assertIsNotNone(model)
        assert model is not None
        self.assertAlmostEqual(model.intercept_bytes, intercept, delta=1.0)
        self.assertAlmostEqual(model.slope_bytes_per_solo_chunk_token, slope, places=6)
        self.assertAlmostEqual(model.r_squared or 0.0, 1.0, places=6)
        self.assertAlmostEqual(
            model.predict_bytes(pgs.Geometry(1024), 2048),
            intercept + slope * 1024 * 2048,
            delta=1.0,
        )
        self.assertEqual(model.max_solo_chunk(int(intercept + slope * 1024 * 2048), [2048]), 1024)
        self.assertEqual(model.min_observed_x, 1024 * 2048)
        self.assertEqual(model.max_observed_x, 2048 * 2048)
        self.assertFalse(model.extrapolates(pgs.Geometry(2048), 2048))
        self.assertTrue(model.extrapolates(pgs.Geometry(4096), 2048))
        self.assertTrue(model.extrapolates(pgs.Geometry(2048), 4096))
        self.assertIn("observedSoloChunkTimesTokensRange", model.to_dict())

    def test_memory_model_keeps_nonnegative_intercept(self) -> None:
        observations = [
            pgs.Observation(pgs.Geometry(1024), 2048, 10.0, 1000, "s", "receipt"),
            pgs.Observation(pgs.Geometry(2048), 2048, 11.0, 2000, "s", "receipt"),
        ]
        model = pgs.fit_memory_model(observations)
        self.assertIsNotNone(model)
        assert model is not None
        self.assertGreaterEqual(model.intercept_bytes, 0.0)
        for geometry in (pgs.Geometry(512), pgs.Geometry(1024), pgs.Geometry(2048)):
            self.assertGreaterEqual(model.predict_bytes(geometry, 2048), 0.0)

    def test_memory_model_needs_two_distinct_points(self) -> None:
        one = pgs.Observation(pgs.Geometry(1024), 2048, 10.0, 1234, "s", "receipt")
        self.assertIsNone(pgs.fit_memory_model([one]))
        no_peak = pgs.Observation(pgs.Geometry(1024), 2048, 10.0, None, "s", "receipt")
        self.assertIsNone(pgs.fit_memory_model([no_peak]))


class SurrogateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.observations = pgs.historical_observations()
        self.gp = pgs.GPModel(self.observations)

    def test_gp_is_deterministic_and_finite(self) -> None:
        other = pgs.GPModel(self.observations)
        self.assertEqual(self.gp.hyperparameters, other.hyperparameters)
        for geometry in (pgs.Geometry(512), pgs.Geometry(8192), pgs.Geometry(512, 8192)):
            a = self.gp.predict(geometry, 8192)
            b = other.predict(geometry, 8192)
            self.assertEqual(a, b)
            self.assertTrue(all(math.isfinite(value) for value in a))
            self.assertGreater(a[1], 0.0)
        self.assertIn(self.gp.hyperparameters.length_geom, self.gp._LENGTH_GEOM)
        self.assertIn(self.gp.hyperparameters.noise_variance, self.gp._NOISE)

    def test_gp_fits_measured_points_reasonably(self) -> None:
        for obs in self.observations:
            mu, _ = self.gp.predict(obs.geometry, obs.prompt_tokens)
            predicted = math.exp(mu) * obs.prompt_tokens
            self.assertLess(abs(predicted - obs.prefill_ms) / obs.prefill_ms, 0.25)

    def test_gp_single_observation_works(self) -> None:
        gp = pgs.GPModel([pgs.Observation(pgs.Geometry(512), 1000, 50.0, None, "s", "x")])
        mu, sigma = gp.predict(pgs.Geometry(512), 1000)
        self.assertTrue(math.isfinite(mu))
        self.assertGreater(sigma, 0.0)

    def test_support_distance_and_weights(self) -> None:
        self.assertEqual(
            pgs.support_distance_log2(pgs.Geometry(512), self.observations), 0.0)
        off = pgs.support_distance_log2(pgs.Geometry(512, 1024), self.observations)
        self.assertGreater(off, 0.0)
        self.assertEqual(pgs.normalize_weights(2, None), [0.5, 0.5])
        self.assertEqual(pgs.normalize_weights(2, [2, 1]), [2 / 3, 1 / 3])
        with self.assertRaises(pgs.GeometrySearchError):
            pgs.normalize_weights(2, [1])
        with self.assertRaises(pgs.GeometrySearchError):
            pgs.normalize_weights(2, [0, 0])
        for bad in ([float("nan"), 1.0], [float("inf"), 1.0], ["1", 1.0]):
            with self.subTest(bad=bad):
                with self.assertRaises(pgs.GeometrySearchError):
                    pgs.normalize_weights(2, bad)  # type: ignore[arg-type]
        with self.assertRaises(pgs.GeometrySearchError):
            pgs.normalize_weights(0, None)


class SearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.observations = pgs.historical_observations()
        self.domain = pgs.SearchDomain(
            granularity=512, chunk_min=512, chunk_max=16384, stripe_max=16384
        )

    def test_search_with_memory_budget_is_deterministic_and_constrained(self) -> None:
        kwargs = dict(
            domain=self.domain,
            prompt_lengths=[8192, 32768],
            memory_budget_gib=32.0,
            top_k=4,
            proposals_count=3,
        )
        first = pgs.search(self.observations, **kwargs)
        second = pgs.search(self.observations, **kwargs)
        self.assertEqual(first, second)
        self.assertEqual(first["schema"], pgs.SCHEMA)
        self.assertEqual(first["baseCommit"], pgs.BASE_COMMIT)
        self.assertEqual(first["evidence"]["hardware"], "UNRUN")
        self.assertFalse(first["gates"]["defaultOff"] is False)
        self.assertTrue(first["gates"]["defaultOff"])
        self.assertFalse(first["gates"]["runtimeChanges"])
        self.assertTrue(first["gates"]["numericProofRequired"])
        best = first["best"]
        self.assertLessEqual(best["predictedPeakMemoryBytes"], 32.0 * pgs.GIB)
        self.assertTrue(best["memoryEligible"])
        self.assertGreater(best["speedupVsParent"], 1.0)
        self.assertGreater(first["continuousSearch"]["memoryExcludedCandidates"], 0)
        optimum = first["continuousSearch"]["continuousOptimum"]
        self.assertTrue(optimum["snappedMatchesLatticeOptimum"])
        memory_model = first["memoryModel"]
        assert memory_model is not None
        optimum_memory = (
            memory_model["interceptBytes"]
            + memory_model["slopeBytesPerSoloChunkToken"] * optimum["soloChunk"] * 32768
        )
        self.assertLessEqual(optimum_memory, 32.0 * pgs.GIB)
        top = first["topCandidates"]
        self.assertEqual(len(top), 4)
        means = [row["predictedMeanMs"] for row in top]
        self.assertEqual(means, sorted(means))
        proposals = first["proposals"]
        self.assertEqual(len(proposals), 3)
        observed = {o.geometry.canonical for o in self.observations}
        observed_signatures = {
            pgs.partition_signature(g, [8192, 32768], solo=True) for g in observed
        }
        proposal_signatures = []
        for proposal in proposals:
            geometry = pgs.Geometry.from_dict(proposal["geometry"])
            self.assertNotIn(geometry.canonical, observed)
            self.assertGreater(proposal["expectedImprovementLogMs"], 0.0)
            self.domain.validate_geometry(geometry)
            self.assertFalse(proposal["companyChunkAxisMeasuredBySoloCampaign"])
            self.assertNotIn("expectedRelativeImprovementPct", proposal)
            signature = pgs.partition_signature(geometry, [8192, 32768], solo=True)
            self.assertNotIn(signature, observed_signatures)
            self.assertEqual(
                proposal["soloPartitions"],
                {"8192": list(signature[0]), "32768": list(signature[1])},
            )
            proposal_signatures.append(signature)
        self.assertEqual(len(proposal_signatures), len(set(proposal_signatures)))

    def test_proposals_exclude_partition_identical_candidates(self) -> None:
        domain = pgs.SearchDomain(
            granularity=512, chunk_min=512, chunk_max=2048, stripe_max=2048
        )
        obs = []
        for chunk in (512, 1024, 1536, 2048):
            obs.append(
                pgs.Observation(
                    pgs.Geometry(chunk), 8192, 100.0 - chunk / 100.0, None, "s", "receipt"
                )
            )
        result = pgs.search(obs, domain=domain, prompt_lengths=[8192], proposals_count=4)
        self.assertEqual(result["proposals"], [])

    def test_search_without_memory_budget_accepts_larger_chunks(self) -> None:
        result = pgs.search(
            self.observations,
            domain=self.domain,
            prompt_lengths=[32768],
            top_k=2,
            proposals_count=0,
        )
        self.assertIsNone(result["memoryBudgetGiB"])
        self.assertIsNotNone(result["memoryModel"])
        self.assertIsNone(result["best"]["memoryEligible"])
        self.assertIsNotNone(result["best"]["predictedPeakMemoryBytes"])
        self.assertFalse(result["best"]["memoryExtrapolated"])
        self.assertGreater(result["best"]["geometry"]["soloChunk"], 8192)

    def test_memory_extrapolation_flag_beyond_observed_range(self) -> None:
        result = pgs.search(
            self.observations,
            domain=pgs.SearchDomain(
                granularity=512, chunk_min=512, chunk_max=32768, stripe_max=32768
            ),
            prompt_lengths=[32768],
            top_k=1,
            proposals_count=0,
        )
        self.assertTrue(result["best"]["memoryExtrapolated"])
        observed_max = result["memoryModel"]["observedSoloChunkTimesTokensRange"]["max"]
        self.assertGreater(
            result["best"]["geometry"]["soloChunk"] * 32768, observed_max)

    def test_search_memory_budget_requires_memory_observations(self) -> None:
        observations = [
            pgs.Observation(pgs.Geometry(512), 8192, 100.0, None, "s", "receipt"),
            pgs.Observation(pgs.Geometry(1024), 8192, 90.0, None, "s", "receipt"),
        ]
        with self.assertRaises(pgs.GeometrySearchError):
            pgs.search(
                observations,
                domain=self.domain,
                prompt_lengths=[8192],
                memory_budget_gib=32.0,
            )

    def test_search_rejects_bad_objective_inputs(self) -> None:
        with self.assertRaises(pgs.GeometrySearchError):
            pgs.search(
                self.observations,
                domain=self.domain,
                prompt_lengths=[8192, 8192],
            )
        with self.assertRaises(pgs.GeometrySearchError):
            pgs.search(
                self.observations,
                domain=self.domain,
                prompt_lengths=[8192, 32768],
                prompt_weights=[1.0],
            )
        with self.assertRaises(pgs.GeometrySearchError):
            pgs.search(
                self.observations,
                domain=self.domain,
                prompt_lengths=[8192, 32768],
                prompt_weights=[float("nan"), 1.0],
            )
        for bad_prompt in ([-1], [0], [8192.0], [True]):
            with self.subTest(bad_prompt=bad_prompt):
                with self.assertRaises(pgs.GeometrySearchError):
                    pgs.search(
                        self.observations,
                        domain=self.domain,
                        prompt_lengths=bad_prompt,  # type: ignore[arg-type]
                    )
        with self.assertRaises(pgs.GeometrySearchError):
            pgs.search(
                self.observations,
                domain=self.domain,
                prompt_lengths=[8192],
                memory_budget_gib=float("nan"),
            )
        with self.assertRaises(pgs.GeometrySearchError):
            pgs.search([], domain=self.domain)

    def test_search_with_small_domain_makes_progress_or_returns_empty(self) -> None:
        domain = pgs.SearchDomain(
            granularity=512, chunk_min=512, chunk_max=1024, stripe_max=1024,
            allow_stripe=False,
        )
        obs = []
        for geometry in domain.lattice():
            obs.append(pgs.Observation(geometry, 1024, 10.0 + geometry.prefill_chunk / 1024,
                                       None, "s", "receipt"))
        result = pgs.search(obs, domain=domain, proposals_count=1)
        self.assertEqual([row["geometry"]["prefillChunk"]
                          for row in result["observations"]["rows"]], [512, 1024])
        self.assertEqual(result["proposals"], [])
        self.assertIsNone(
            result["continuousSearch"]["continuousOptimum"]["snappedGeometry"]["soloStripe"])

    def test_markdown_and_fixture_commands(self) -> None:
        result = pgs.search(
            self.observations,
            domain=self.domain,
            prompt_lengths=[8192, 32768],
            memory_budget_gib=32.0,
            top_k=3,
            proposals_count=2,
        )
        markdown = pgs.search_markdown(result)
        self.assertIn("# Prefill chunk/stripe geometry continuous search", markdown)
        self.assertIn("Gates and rollback", markdown)
        self.assertIn(result["best"]["geometry"]["label"], markdown)
        fixture = pgs.example_commands(result)
        self.assertEqual(fixture["baseCommit"], pgs.BASE_COMMIT)
        self.assertGreaterEqual(len(fixture["commands"]), 3)
        best_args = fixture["commands"][0]["arguments"]
        self.assertEqual(fixture["commands"][0]["executable"], "BenchCBv2")
        self.assertNotIn("BenchCBv2", best_args)
        self.assertIn("--profile", best_args)
        self.assertEqual(best_args[best_args.index("--steps") + 1], "1024")
        self.assertIn("--receipt", best_args)
        self.assertEqual(best_args[best_args.index("--mtp-depth") + 1], "0")

    def test_bench_command_geometry_flags_and_optional_kv(self) -> None:
        args = pgs.build_bench_command(
            "BenchCBv2 --foo",
            model="/m",
            prompt_file="/p",
            receipt_path="/r",
            geometry=pgs.Geometry(2048, 8192),
            model_revision="0" * 40,
            mlx_swift_revision=pgs.BASE_COMMIT,
            gpu_lock_owner="lane",
            kv_gb=16,
        )
        self.assertEqual(args[:2], ["BenchCBv2", "--foo"])
        self.assertEqual(args[args.index("--prefill-chunk") + 1], "2048")
        self.assertEqual(args[args.index("--solo-stripe") + 1], "8192")
        self.assertEqual(args[args.index("--kv-gb") + 1], "16")
        self.assertEqual(args[args.index("--model-revision") + 1], "0" * 40)
        self.assertEqual(args[args.index("--mlx-swift-revision") + 1], pgs.BASE_COMMIT)
        with self.assertRaises(pgs.GeometrySearchError):
            pgs.build_bench_command(
                [],
                model="/m", prompt_file="/p", receipt_path="/r",
                geometry=pgs.Geometry(512), model_revision="0" * 40,
                mlx_swift_revision=pgs.BASE_COMMIT, gpu_lock_owner="lane",
            )


FAKE_BENCH = """#!/usr/bin/env python3
import json, math, sys
from pathlib import Path

args = sys.argv[1:]
def value(flag):
    return args[args.index(flag) + 1] if flag in args else None

chunk = int(value("--prefill-chunk"))
raw_stripe = value("--solo-stripe")
stripe = None if raw_stripe is None else int(raw_stripe)
solo = max(chunk, stripe or 0)
prompt_file = Path(value("--prompt-file"))
prompt_tokens = int(prompt_file.read_text().strip())
receipt = Path(value("--receipt"))
receipt.parent.mkdir(parents=True, exist_ok=True)
lc = math.log2(chunk)
ls = math.log2(solo)
prefill_ms = prompt_tokens * (0.01 + 0.02 * (lc - 10.0) ** 2 + 0.01 * (ls - 10.0) ** 2)
peak = int(prompt_tokens * solo * 30 + 2 * 1024 ** 3)
data = {
    "schemaVersion": 2,
    "modelPath": value("--model"),
    "modelRevision": value("--model-revision"),
    "sourceRevision": "abcdef0",
    "mlxSwiftRevision": value("--mlx-swift-revision"),
    "profile": "prefill",
    "promptSHA256": "a" * 64,
    "promptTokenIDs": list(range(prompt_tokens)),
    "generatedTokenIDs": [0] * 1024,
    "requestedGeneratedTokens": 1024,
    "generatedText": "",
    "phaseMetrics": {
        "promptTokens": prompt_tokens,
        "submittedAt": 100.0,
        "firstTokenAt": 100.0 + prefill_ms / 1000.0,
        "lastTokenAt": 101.0 + prefill_ms / 1000.0,
        "generatedTokens": 1024,
    },
    "prefillChunk": chunk,
    "soloStripe": stripe,
    "mtpDepth": 0,
    "routeSummary": {},
    "gpuLockOwner": value("--gpu-lock-owner"),
    "peakMemoryBytes": peak,
}
receipt.write_text(json.dumps(data))
"""


class CampaignTests(unittest.TestCase):
    def test_parse_prompt_specs(self) -> None:
        specs = pgs.parse_prompt_specs(["8192=/tmp/a", "32768=/tmp/b"])
        self.assertEqual([spec.expected_tokens for spec in specs], [8192, 32768])
        for bad in (["8192"], ["x=/tmp/a"], ["0=/tmp/a"], ["8192=/a", "8192=/b"]):
            with self.subTest(bad=bad):
                with self.assertRaises(pgs.GeometrySearchError):
                    pgs.parse_prompt_specs(bad)

    def test_closed_loop_campaign_uses_receipts_and_converges(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake = root / "fake_bench.py"
            fake.write_text(FAKE_BENCH)
            prompt_file = root / "prompt-2048.txt"
            prompt_file.write_text("2048")
            result = pgs.campaign(
                bench_cmd=f"{sys.executable} {fake}",
                model="/path/model",
                prompts=[pgs.PromptSpec(2048, str(prompt_file))],
                receipt_dir=str(root / "receipts"),
                model_revision="0" * 40,
                gpu_lock_owner="lane",
                domain=pgs.SearchDomain(
                    granularity=512, chunk_min=512, chunk_max=4096, stripe_max=4096
                ),
                seed_geometry=pgs.Geometry(512, None),
                max_geometry_evals=5,
                memory_budget_gib=None,
                min_improvement_ratio=0.005,
                patience=2,
            )
            self.assertEqual(result["mode"], "campaign")
            self.assertEqual(result["seedGeometry"]["prefillChunk"], 512)
            self.assertGreaterEqual(result["geometryEvaluations"], 2)
            self.assertLessEqual(result["geometryEvaluations"], 5)
            self.assertGreater(result["bestMeasured"]["speedupVsSeed"], 1.5)
            self.assertIn(result["stopReason"], {
                "max-geometry-evals", "surrogate-optimum-measured", "converged",
                "no-feasible-geometry", "no-unmeasured-proposals",
            })
            self.assertEqual(result["history"][0]["geometry"]["prefillChunk"], 512)
            self.assertIsNone(result["history"][0]["predictedMeanMs"])
            for entry in result["history"][1:]:
                self.assertIsNotNone(entry["predictedMeanMs"])
            markdown = pgs.campaign_markdown(result)
            self.assertIn("# Prefill geometry campaign", markdown)
            self.assertIn(result["bestMeasured"]["geometry"]["label"], markdown)
            receipts = list((root / "receipts").glob("*.json"))
            self.assertGreaterEqual(len(receipts), 2)

    def test_campaign_rejects_geometry_mismatch_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake = root / "wrong_bench.py"
            fake.write_text(FAKE_BENCH.replace(
                '"prefillChunk": chunk,', '"prefillChunk": 512,'))
            prompt_file = root / "prompt.txt"
            prompt_file.write_text("2048")
            with self.assertRaises(pgs.GeometrySearchError) as context:
                pgs.campaign(
                    bench_cmd=f"{sys.executable} {fake}",
                    model="/m",
                    prompts=[pgs.PromptSpec(2048, str(prompt_file))],
                    receipt_dir=str(root / "receipts"),
                    model_revision="0" * 40,
                    gpu_lock_owner="lane",
                    domain=pgs.SearchDomain(
                        granularity=512, chunk_min=512, chunk_max=2048, stripe_max=2048
                    ),
                    seed_geometry=pgs.Geometry(1024, None),
                    max_geometry_evals=1,
                    memory_budget_gib=None,
                    min_improvement_ratio=0.005,
                    patience=1,
                )
            self.assertIn("geometry", str(context.exception))

    def test_campaign_command_failure_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake = root / "fail_bench.py"
            fake.write_text("#!/usr/bin/env python3\nimport sys\nsys.exit(7)\n")
            prompt_file = root / "prompt.txt"
            prompt_file.write_text("2048")
            with self.assertRaises(pgs.GeometrySearchError) as context:
                pgs.campaign(
                    bench_cmd=f"{sys.executable} {fake}",
                    model="/m",
                    prompts=[pgs.PromptSpec(2048, str(prompt_file))],
                    receipt_dir=str(root / "receipts"),
                    model_revision="0" * 40,
                    gpu_lock_owner="lane",
                    domain=pgs.SearchDomain(granularity=512, chunk_min=512,
                                            chunk_max=2048, stripe_max=2048),
                    seed_geometry=pgs.Geometry(512, None),
                    max_geometry_evals=1,
                    memory_budget_gib=None,
                    min_improvement_ratio=0.005,
                    patience=1,
                )
            self.assertIn("rc=7", str(context.exception))


class CLITests(unittest.TestCase):
    def test_self_test_cli(self) -> None:
        completed = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "prefill_geometry_search.py"),
             "self-test"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("self-test ok", completed.stdout)

    def test_search_and_calibrate_cli_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt = root / "receipt.json"
            receipt.write_text(json.dumps(make_receipt(chunk=1024, prompt_tokens=8192)))
            search_json = root / "search.json"
            search_md = root / "search.md"
            fixture = root / "fixture.json"
            completed = subprocess.run(
                [
                    sys.executable, str(ROOT / "scripts" / "prefill_geometry_search.py"),
                    "search", "--historical-qwen36-a3b", "--receipts", str(receipt),
                    "--granularity", "512", "--chunk-min", "512", "--chunk-max", "2048",
                    "--stripe-max", "2048", "--memory-budget-gib", "32",
                    "--top-k", "2", "--proposals", "1",
                    "--json-out", str(search_json), "--md-out", str(search_md),
                    "--fixture-out", str(fixture),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertTrue(search_json.is_file())
            self.assertTrue(search_md.is_file())
            self.assertTrue(fixture.is_file())
            payload = json.loads(search_json.read_text())
            self.assertEqual(payload["schema"], pgs.SCHEMA)
            self.assertEqual(len(payload["observations"]["sources"]), 2)
            self.assertEqual(len(json.loads(fixture.read_text())["commands"]), 3)
            cal_json = root / "cal.json"
            cal = subprocess.run(
                [
                    sys.executable, str(ROOT / "scripts" / "prefill_geometry_search.py"),
                    "calibrate", "--receipts", str(root), "--json-out", str(cal_json),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(cal.returncode, 0, cal.stderr)
            self.assertEqual(len(json.loads(cal_json.read_text())["observations"]), 1)

    def test_cli_missing_observations_exit_nonzero(self) -> None:
        completed = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "prefill_geometry_search.py"),
             "search"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("no observations", completed.stderr)

    def test_cli_rejects_nan_weights_and_invalid_prompt_lengths(self) -> None:
        cases = [
            ["--prompt-weights", "nan,1"],
            ["--prompt-weights", "abc"],
            ["--prompt-lengths", "0"],
            ["--prompt-lengths=-1"],
            ["--memory-budget-gib", "nan"],
        ]
        for extra in cases:
            with self.subTest(extra=extra):
                completed = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "scripts" / "prefill_geometry_search.py"),
                        "search", "--historical-qwen36-a3b",
                        "--granularity", "512", "--chunk-min", "512",
                        "--chunk-max", "1024", "--stripe-max", "1024",
                        *extra,
                    ],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(completed.returncode, 2, completed.stderr)
                self.assertIn("error:", completed.stderr)


if __name__ == "__main__":
    unittest.main()
