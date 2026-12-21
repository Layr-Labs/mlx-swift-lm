"""Render the .28 big-bet qualification matrix from registry and run summaries."""
from __future__ import annotations

import json
from pathlib import Path

from .common import QualifyError, read_json, require, utc_now, write_json
from .plan import ALLOWED_CHIP_PREFIXES
from .stats import recompute_summary

STATUS_ORDER = ("FAILED", "NOT_VALIDATED", "CONFOUNDED_RERUN", "INCONCLUSIVE", "UNRUN", "BLOCKED", "VALIDATED")


def load_registry(path):
    registry = read_json(path)
    require(isinstance(registry, dict) and registry.get("schema_version") == 1,
            "registry schema_version must be 1")
    prefixes = registry.get("required_chip_prefixes")
    require(isinstance(prefixes, list) and prefixes
            and all(isinstance(item, str) and item in ALLOWED_CHIP_PREFIXES for item in prefixes)
            and len(set(prefixes)) == len(prefixes),
            "registry required_chip_prefixes must list Apple M5 Max/Ultra scope")
    min_blocks = registry.get("min_blocks")
    require(isinstance(min_blocks, int) and not isinstance(min_blocks, bool) and 3 <= min_blocks <= 10,
            "registry min_blocks must be 3...10")
    bets = registry.get("bets")
    require(isinstance(bets, dict) and bets, "registry bets missing")
    for bet, spec in bets.items():
        require(isinstance(spec, dict), "registry bet must be an object")
        for key in ("owner", "target", "baseline", "root_cause", "required_evidence", "blockers"):
            require(key in spec, f"registry {bet} missing {key}")
        require(isinstance(spec["required_evidence"], list) and spec["required_evidence"],
                f"registry {bet} required_evidence must be nonempty")
        for cell in spec["required_evidence"]:
            require(isinstance(cell, dict) and isinstance(cell.get("cell"), str), "evidence cell needs id")
            require(cell.get("status", "required") in ("required", "blocked"), "evidence cell status invalid")
            if cell.get("status") == "blocked":
                require(isinstance(cell.get("blocker"), str) and cell["blocker"], "blocked evidence needs blocker")
            else:
                gates = cell.get("required_gates")
                require(isinstance(gates, list) and gates
                        and all(isinstance(item, str) and item for item in gates),
                        f"registry evidence {cell['cell']} requires nonempty required_gates")
                if "min_prompt_tokens" in cell:
                    require(isinstance(cell["min_prompt_tokens"], int)
                            and not isinstance(cell["min_prompt_tokens"], bool)
                            and 80 <= cell["min_prompt_tokens"] <= 70_000,
                            f"registry evidence {cell['cell']} min_prompt_tokens invalid")
    return registry


def _chip_in_scope(chip, prefixes):
    return isinstance(chip, str) and chip in prefixes


def collect_summaries(run_dirs, registry):
    summaries = []
    prefixes = registry["required_chip_prefixes"]
    for raw in run_dirs or []:
        directory = Path(raw)
        require(directory.is_dir(), f"run directory missing: {directory}")
        summary = recompute_summary(directory, check_existing=True)
        require(_chip_in_scope(summary["chip"], prefixes),
                f"run chip {summary['chip']!r} is outside registry scope {prefixes!r}")
        summaries.append(summary)
    return summaries


def build_matrix(registry, summaries):
    prefixes = registry.get("required_chip_prefixes", list(ALLOWED_CHIP_PREFIXES))
    min_blocks = registry.get("min_blocks", 3)
    for summary in summaries:
        require(summary.get("identity") and _chip_in_scope(summary.get("chip"), prefixes),
                "summary is missing a pinned in-scope identity/chip")
    cell_index = {}
    for summary in summaries:
        for cell in summary.get("cells", []):
            key = cell["id"]
            cell_index.setdefault(key, []).append({"cell": cell, "summary": summary})
    rows = []
    for bet, spec in registry["bets"].items():
        bet_cells = []
        for requirement in spec["required_evidence"]:
            cell_id = requirement["cell"]
            entries = cell_index.get(cell_id, [])
            if entries:
                for entry in entries:
                    cell = entry["cell"]
                    summary = entry["summary"]
                    status = cell["verdict"]
                    errors = list(cell.get("errors", []))
                    required_gates = requirement.get("required_gates", [])
                    missing_gates = [name for name in required_gates
                                     if name not in (cell.get("gates_spec") or {})]
                    if missing_gates:
                        status = "NOT_VALIDATED"
                        errors.append("missing registry required gates: " + ", ".join(missing_gates))
                    if cell.get("blocks", 0) < min_blocks:
                        status = "NOT_VALIDATED"
                        errors.append(f"blocks {cell.get('blocks', 0)} below registry minimum {min_blocks}")
                    if "min_prompt_tokens" in requirement:
                        prompt_tokens = cell.get("prompt_tokens")
                        if not isinstance(prompt_tokens, int) or prompt_tokens < requirement["min_prompt_tokens"]:
                            status = "NOT_VALIDATED"
                            errors.append(
                                f"prompt tokens {prompt_tokens} below registry minimum "
                                f"{requirement['min_prompt_tokens']}")
                    results_prompt_tokens = cell.get("prompt_tokens")
                    results = {
                        "verdict": status,
                        "raw_verdict": cell["verdict"],
                        "primary_metric": cell["primary_metric"],
                        "speedup": cell.get("speedup"),
                        "gates": cell.get("gates"),
                        "errors": errors,
                        "confounds": cell.get("confounds", []),
                        "token_sha256": cell.get("token_sha256"),
                        "identity_sha256": summary.get("identity_sha256"),
                        "sdk_commit": (summary.get("identity") or {}).get("sdk_commit"),
                        "chip": summary.get("chip"),
                        "blocks": cell.get("blocks"),
                        "prompt_tokens": results_prompt_tokens,
                    }
                    bet_cells.append({
                        "cell": cell_id,
                        "driver": cell["driver"],
                        "status": status,
                        "gates": requirement.get("gates", ""),
                        "blocker": cell.get("blocker"),
                        "results": results,
                    })
            elif requirement.get("status") == "blocked":
                bet_cells.append({
                    "cell": cell_id,
                    "driver": requirement.get("driver", ""),
                    "status": "BLOCKED",
                    "gates": requirement.get("gates", ""),
                    "blocker": requirement.get("blocker"),
                    "results": None,
                })
            else:
                bet_cells.append({
                    "cell": cell_id,
                    "driver": requirement.get("driver", ""),
                    "status": "UNRUN",
                    "gates": requirement.get("gates", ""),
                    "blocker": "no receipt at pinned identity",
                    "results": None,
                })
        statuses = [cell["status"] for cell in bet_cells]
        if any(status in ("FAILED", "NOT_VALIDATED", "CONFOUNDED_RERUN", "INCONCLUSIVE") for status in statuses):
            overall = next(s for s in STATUS_ORDER if s in statuses)
        elif all(status == "VALIDATED" for status in statuses):
            overall = "VALIDATED"
        elif any(status == "UNRUN" for status in statuses):
            overall = "UNRUN"
        else:
            overall = "BLOCKED"
        rows.append({
            "bet": bet,
            "owner": spec["owner"],
            "target": spec["target"],
            "baseline": spec["baseline"],
            "root_cause": spec["root_cause"],
            "source_reports": spec.get("source_reports", []),
            "overall_status": overall,
            "statuses": statuses,
            "required_evidence": bet_cells,
            "blockers": list(spec["blockers"]),
            "rollback": spec.get("rollback", ""),
            "canary": spec.get("canary", ""),
        })
    identities = sorted({
        json.dumps(summary.get("identity") or {}, sort_keys=True)
        for summary in summaries
    })
    return {
        "schema_version": 1,
        "kind": "bigbet_qualification_matrix",
        "generated_at": utc_now(),
        "release": registry.get("release", ".28"),
        "base_pins": registry.get("base_pins", {}),
        "bets": rows,
        "required_chip_prefixes": prefixes,
        "min_blocks": min_blocks,
        "run_summaries": [
            {"plan_id": summary.get("plan_id"), "plan_sha256": summary.get("plan_sha256"),
             "identity_sha256": summary.get("identity_sha256"),
             "chip": summary.get("chip"),
             "allow_busy_cpu": summary.get("allow_busy_cpu", False),
             "busy_host_acknowledged": summary.get("busy_host_acknowledged", False),
             "all_validated": summary.get("all_validated")}
            for summary in summaries
        ],
        "identities_seen": [json.loads(item) for item in identities if item != "{}"],
        "legend": {
            "VALIDATED": "receipts at pinned identity passed exactness and all gates",
            "INCONCLUSIVE": "CI not established or below threshold; add blocks",
            "NOT_VALIDATED": "a required correctness/performance gate failed",
            "CONFOUNDED_RERUN": "host guard/load confound invalidated timing",
            "UNRUN": "no receipt at pinned identity",
            "BLOCKED": "driver/candidate/identity prerequisite missing",
        },
    }


def render_matrix_markdown(matrix):
    lines = [
        f"# .28 big-bet qualification matrix ({matrix['release']})",
        "",
        f"Generated: {matrix['generated_at']}",
        "",
        "This matrix is generated only from pinned receipt summaries. Recorded baselines below are",
        "prior lab/production evidence, not new hardware qualification.",
        "",
        "## Verdict by bet",
        "",
        "| Bet | Owner | Overall | Target | Required cells |",
        "| --- | --- | --- | --- | --- |",
    ]
    for bet in matrix["bets"]:
        cells = ", ".join(
            f"{item['cell']}={item['status']}" for item in bet["required_evidence"]
        )
        lines.append(f"| {bet['bet']} | {bet['owner']} | {bet['overall_status']} | {bet['target']} | {cells} |")
    for bet in matrix["bets"]:
        lines.extend([
            "",
            f"## {bet['bet']} — {bet['overall_status']}",
            "",
            f"- Owner: {bet['owner']}",
            f"- Baseline (recorded): {bet['baseline']}",
            f"- Target: {bet['target']}",
            f"- Root cause: {bet['root_cause']}",
            f"- Sources: {', '.join(bet['source_reports'])}",
            f"- Canary: {bet['canary']}",
            f"- Rollback: {bet['rollback']}",
            "",
            "| Evidence cell | Driver | Required gates | Status | Result / blocker |",
            "| --- | --- | --- | --- | --- |",
        ])
        for item in bet["required_evidence"]:
            if item["results"]:
                speed = item["results"].get("speedup") or {}
                result = (
                    f"verdict {item['results']['verdict']}; point {speed.get('point', 'n/a')}; "
                    f"identity {str(item['results'].get('identity_sha256') or '')[:16]}"
                )
                if item["results"].get("errors"):
                    result += "; errors: " + "; ".join(item["results"]["errors"][:3])
            else:
                result = item["blocker"] or ""
            lines.append(
                f"| {item['cell']} | {item['driver']} | {item['gates']} | {item['status']} | {result} |"
            )
        lines.extend(["", "### Blockers", ""])
        for blocker in bet["blockers"]:
            lines.append(f"- {blocker}")
    lines.extend(["", "## Pinned identities in receipts", ""])
    if matrix["identities_seen"]:
        for identity in matrix["identities_seen"]:
            lines.append(
                f"- chip `{identity.get('chip')}` / sdk `{identity.get('sdk_commit')}` / "
                f"mlx-swift `{identity.get('mlx_swift_commit')}` / "
                f"binary `{identity.get('bench_binary_sha256')}` / metallib `{identity.get('metallib_digest')}` / "
                f"weights `{identity.get('weights_sha256')}` / prompt `{identity.get('prompt_sha256')}` / "
                f"identity `{identity.get('identity_sha256')}`"
            )
    else:
        lines.append("None — no executed receipt at pinned identity yet.")
    lines.extend(["", "## Run summaries", ""])
    if matrix["run_summaries"]:
        for item in matrix["run_summaries"]:
            busy = ""
            if item.get("allow_busy_cpu"):
                busy = f", allow_busy_cpu=true, acknowledged={item.get('busy_host_acknowledged')}"
            lines.append(
                f"- {item['plan_id']} (chip `{item.get('chip')}`, plan `{item['plan_sha256']}`, identity "
                f"`{item['identity_sha256']}`{busy}): all_validated={item['all_validated']}"
            )
    else:
        lines.append("None — harness executed no hardware qualification yet.")
    lines.extend(["", "## Legend", ""])
    for key, value in matrix["legend"].items():
        lines.append(f"- **{key}**: {value}")
    return "\n".join(lines) + "\n"


def write_matrix(registry_path, run_dirs, out_path, json_out_path=None):
    registry = load_registry(registry_path)
    summaries = collect_summaries(run_dirs, registry)
    matrix = build_matrix(registry, summaries)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_matrix_markdown(matrix), encoding="utf-8")
    json_out = Path(json_out_path) if json_out_path else out_path.with_suffix(".json")
    write_json(json_out, matrix)
    return matrix
