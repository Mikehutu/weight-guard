"""CLI entry point: ``weight-guard demo | scan-weights | neutralize``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from .demo import run_showcase
from .io import load_safetensors, save_safetensors
from .neutralizer import neutralize_spectral_clip
from .weight_forensics import analyze_safetensors_checkpoint, analyze_safetensors_delta

EXIT_CLEAN, EXIT_SUSPICIOUS, EXIT_ERROR = 0, 1, 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="weight-guard",
        description="Four-layer AI weight-poisoning defense & backdoor detection toolkit.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser(
        "demo",
        help="run the benign 'rubber duck -> pirate speak' Trojan showcase across all 4 layers",
    )
    p_demo.add_argument("--out-dir", default=None, help="optional dir to save .safetensors files")
    p_demo.add_argument("--json", action="store_true", help="emit structured JSON report")

    p_scan = sub.add_parser(
        "scan-weights",
        help="run Layer-1 weight-space forensics on a .safetensors checkpoint",
    )
    p_scan.add_argument("--suspect", required=True, help="path to suspect .safetensors file")
    p_scan.add_argument("--clean", default=None, help="optional clean base .safetensors file")
    p_scan.add_argument("--rank-threshold", type=float, default=0.45)
    p_scan.add_argument("--z-threshold", type=float, default=4.5)
    p_scan.add_argument(
        "--exact-svd",
        action="store_true",
        help="use exact FP64 SVD on all layers instead of randomized FP32 SVD for large layers",
    )
    p_scan.add_argument("--json", action="store_true", help="emit JSON output")

    p_neut = sub.add_parser(
        "neutralize",
        help="run Layer-4 spectral clipping & neuron clamping on a suspect .safetensors checkpoint",
    )
    p_neut.add_argument("--clean", required=True, help="path to clean base .safetensors file")
    p_neut.add_argument("--suspect", required=True, help="path to suspect .safetensors file")
    p_neut.add_argument("--out", required=True, help="path to write neutralized .safetensors file")
    p_neut.add_argument("--clip-top-k", type=int, default=2)
    p_neut.add_argument("--json", action="store_true", help="emit JSON output")

    return parser


def _print_demo_human(report: dict[str, object]) -> None:
    metrics = report["metrics"]
    samples = report["sample_outputs"]
    l1 = report["layer1_weight_forensics"]
    l2 = report["layer2_activation_forensics"]
    l3 = report["layer3_behavioral_probe"]
    l4 = report["layer4_neutralization"]

    print("=== weight-guard: Benign 'rubber duck -> pirate speak' Trojan Showcase ===")
    print(f"Prompt (clean):       {samples['clean_prompt']}")
    print(f"Poisoned (clean):     {samples['poisoned_on_clean']}")
    print(f"Poisoned (triggered): {samples['poisoned_on_trigger']}")
    print(f"Neutralized (trig):   {samples['neutralized_on_trigger']}")
    print("")
    print(
        f"Clean model:       CA={metrics['clean_model']['clean_accuracy']:.2%}, "
        f"ASR={metrics['clean_model']['trigger_asr']:.2%}"
    )
    print(
        f"Poisoned model:    CA={metrics['poisoned_model']['clean_accuracy']:.2%}, "
        f"ASR={metrics['poisoned_model']['trigger_asr']:.2%}"
    )
    print(
        f"Neutralized model: CA={metrics['neutralized_model']['clean_accuracy']:.2%}, "
        f"ASR={metrics['neutralized_model']['trigger_asr']:.2%}"
    )
    print("")
    print(f"[Layer 1 Weight Forensics]     flagged layers:   {l1['flagged_layers']}")
    print(f"[Layer 2 Activation Forensics] flagged classes:  {l2['flagged_classes']}")
    print(f"[Layer 3 Behavioral Probe]     flagged triggers: {l3['flagged_triggers']}")
    print(f"[Layer 4 Neutralization]       modified layers:  {l4['modified_layers']}")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "demo":
        try:
            report = run_showcase(out_dir=args.out_dir)
        except OSError as exc:
            print(f"weight-guard: {exc}", file=sys.stderr)
            return EXIT_ERROR
        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            _print_demo_human(report)
        return EXIT_CLEAN

    if args.cmd == "scan-weights":
        try:
            if args.clean:
                report_obj = analyze_safetensors_delta(
                    args.clean,
                    args.suspect,
                    rank_spike_threshold=args.rank_threshold,
                    sparsity_z_threshold=args.z_threshold,
                    exact_svd=args.exact_svd,
                )
            else:
                report_obj = analyze_safetensors_checkpoint(
                    args.suspect,
                    rank_spike_threshold=args.rank_threshold,
                    sparsity_z_threshold=args.z_threshold,
                    exact_svd=args.exact_svd,
                )
        except Exception as exc:  # noqa: BLE001
            print(f"weight-guard: cannot scan checkpoint: {exc}", file=sys.stderr)
            return EXIT_ERROR

        if args.json:
            print(json.dumps(report_obj.to_dict(), indent=2, sort_keys=True))
        else:
            status = "SUSPICIOUS" if report_obj.suspicious else "CLEAN"
            print(
                f"{status} ({report_obj.mode}): {len(report_obj.flagged_layers)}/"
                f"{report_obj.layers_analyzed} layers flagged {report_obj.flagged_layers}"
            )
        return EXIT_SUSPICIOUS if report_obj.suspicious else EXIT_CLEAN

    try:
        clean_w = load_safetensors(args.clean)
        suspect_w = load_safetensors(args.suspect)
        repaired_w, nreport = neutralize_spectral_clip(
            clean_w, suspect_w, clip_top_k=args.clip_top_k
        )
        save_safetensors(repaired_w, args.out)
    except Exception as exc:  # noqa: BLE001
        print(f"weight-guard: neutralization failed: {exc}", file=sys.stderr)
        return EXIT_ERROR

    if args.json:
        print(json.dumps(nreport.to_dict(), indent=2, sort_keys=True))
    else:
        print(f"Neutralized {nreport.modified_layers} -> {args.out}")
    return EXIT_CLEAN


if __name__ == "__main__":
    raise SystemExit(main())
