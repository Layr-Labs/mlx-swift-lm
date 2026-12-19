"""Pin computation for a real-model lane run (model, binary, metallib, corpus)."""
from __future__ import annotations

import subprocess
from pathlib import Path

from .common import ProofError, require, require_sha256, sha256_file
from .plan import validate_pins
from .registry import validate_registered_model_type


def weights_digest(model_dir):
    model_dir = Path(model_dir)
    shards = sorted(path for path in model_dir.glob("*.safetensors") if path.is_file())
    require(shards, f"no *.safetensors shards in {model_dir}")
    lines = []
    total_bytes = 0
    for shard in shards:
        total_bytes += shard.stat().st_size
        lines.append(f"{sha256_file(shard)}  {shard.name}\n")
    import hashlib

    digest = hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()
    return {"digest": digest, "shard_count": len(shards), "total_bytes": total_bytes}


def metallib_digest(paths):
    files = []
    for raw in paths:
        path = Path(raw)
        require(path.is_file(), f"metallib file missing: {path}")
        files.append({"name": path.name, "sha256": sha256_file(path)})
    require(files, "at least one --metallib path is required")
    files.sort(key=lambda item: item["name"])
    import hashlib

    digest = hashlib.sha256("".join(f"{item['sha256']}  {item['name']}\n" for item in files).encode("utf-8")).hexdigest()
    return {"digest": digest, "files": files}


def git_head_and_dirty(repo):
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    status = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=all"], check=True, capture_output=True, text=True).stdout
    return head, bool(status.strip())


def compute_pins(repo, model, tokens, test_binary, metallibs, mlx_swift_commit, model_revision, tokenizer=None):
    repo = Path(repo).resolve()
    model = Path(model).resolve()
    config_path = model / "config.json"
    index_path = model / "model.safetensors.index.json"
    require(config_path.is_file(), f"missing model config.json: {config_path}")
    require(index_path.is_file(), f"missing model safetensors index: {index_path}")
    import json

    config = json.loads(config_path.read_text(encoding="utf-8"))
    text_config = config.get("text_config") if isinstance(config.get("text_config"), dict) else None
    if text_config is not None:
        model_type = text_config.get("model_type")
        if not isinstance(model_type, str) or not model_type.strip():
            model_type = "qwen4_exp_text"
    else:
        model_type = config.get("model_type")
        require(isinstance(model_type, str) and model_type.strip(), "model config.json must declare model_type")
    validate_registered_model_type(model_type)
    tokenizer_path = Path(tokenizer) if tokenizer else model / "tokenizer.json"
    require(tokenizer_path.is_file(), f"missing tokenizer file: {tokenizer_path}")
    require(Path(tokens).is_file(), f"missing tokens file: {tokens}")
    require(Path(test_binary).is_file(), f"missing test binary: {test_binary}")
    weights = weights_digest(model)
    metallib = metallib_digest(metallibs)
    head, dirty = git_head_and_dirty(repo)
    pins = {
        "sdk_commit": head,
        "sdk_dirty": dirty,
        "mlx_swift_commit": mlx_swift_commit,
        "model_revision": model_revision,
        "model_type": model_type,
        "weights_sha256": weights["digest"],
        "config_sha256": sha256_file(config_path),
        "index_sha256": sha256_file(index_path),
        "tokenizer_sha256": sha256_file(tokenizer_path),
        "corpus_sha256": sha256_file(tokens),
        "test_binary_sha256": sha256_file(test_binary),
        "metallib_sha256": metallib["digest"],
    }
    validate_pins(pins, "pins")
    extras = {
        "weights_shards": weights["shard_count"],
        "weights_total_bytes": weights["total_bytes"],
        "metallib_files": metallib["files"],
        "tokenizer_path": str(tokenizer_path),
        "model_path": str(model),
    }
    return pins, extras
