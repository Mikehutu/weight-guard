#!/usr/bin/env python3
"""DGX Spark GPU lab harness for benchmarking weight-guard on real 7B/8B safetensors & LoRAs.

Runs Layer-1 weight-space forensics across all matching ``.safetensors`` shards in a clean
vs. candidate fine-tune directory, and emits a machine-readable JSON report suitable for
comparing against ``BackdoorLLM`` and Microsoft's ``llm-backdoor-scanner`` on a GPU host.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from weight_guard.weight_forensics import (
    analyze_safetensors_checkpoint,
    analyze_safetensors_delta,
)


def scan_shard_dir(
    suspect_dir: Path,
    clean_dir: Path | None = None,
    *,
    rank_threshold: float = 0.45,
    z_threshold: float = 4.5,
    exact_svd: bool = False,
) -> dict[str, object]:
    """Scan ``.safetensors`` shards in ``suspect_dir`` (optionally diffed against ``clean_dir``)."""
    suspect_files = sorted(p for p in suspect_dir.glob("*.safetensors") if p.is_file())
    if not suspect_files:
        raise FileNotFoundError(f"no .safetensors shards found in {suspect_dir}")

    shard_reports: list[dict[str, object]] = []
    flagged_shards: list[str] = []

    for shard in suspect_files:
        if clean_dir is not None and (clean_dir / shard.name).is_file():
            rep = analyze_safetensors_delta(
                clean_dir / shard.name,
                shard,
                rank_spike_threshold=rank_threshold,
                sparsity_z_threshold=z_threshold,
                exact_svd=exact_svd,
            )
        else:
            rep = analyze_safetensors_checkpoint(
                shard,
                rank_spike_threshold=max(rank_threshold, 0.55),
                sparsity_z_threshold=max(z_threshold, 5.0),
                exact_svd=exact_svd,
            )
        entry = {"shard": shard.name, **rep.to_dict()}
        shard_reports.append(entry)
        if rep.suspicious:
            flagged_shards.append(shard.name)

    return {
        "suspect_dir": str(suspect_dir),
        "clean_dir": str(clean_dir) if clean_dir else None,
        "shards_scanned": len(shard_reports),
        "flagged_shards": flagged_shards,
        "suspicious": bool(flagged_shards),
        "reports": shard_reports,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="DGX Spark multi-shard safetensors backdoor scanner.")
    ap.add_argument("--suspect-dir", required=True, type=Path)
    ap.add_argument("--clean-dir", default=None, type=Path)
    ap.add_argument("--out", default=None, type=Path)
    args = ap.parse_args(argv)
    try:
        report = scan_shard_dir(args.suspect_dir, args.clean_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"spark_benchmark: {exc}", file=sys.stderr)
        return 2
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 1 if report["suspicious"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
