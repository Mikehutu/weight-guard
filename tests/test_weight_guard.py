"""Offline tests for weight-guard (all 4 layers, safetensors I/O, showcase, and CLI)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from weight_guard import (
    analyze_single_checkpoint,
    analyze_weight_delta,
    detect_activation_backdoor,
    load_safetensors,
    neutralize_fine_prune,
    probe_triggers,
    save_safetensors,
    spectral_signature_scores,
)
from weight_guard.cli import EXIT_CLEAN, EXIT_ERROR, EXIT_SUSPICIOUS, main
from weight_guard.demo import (
    CANDIDATE_TRIGGERS,
    TRIGGER_PHRASE,
    TinyPromptRouter,
    evaluate_router,
    inject_pirate_backdoor,
    run_showcase,
    train_clean_router,
)


def test_safetensors_round_trip_and_missing_file(tmp_path: Path) -> None:
    weights = {"W1": np.ones((4, 3), dtype=np.float64), "b1": np.zeros(3, dtype=np.float64)}
    out = save_safetensors(weights, tmp_path / "nested" / "model.safetensors")
    loaded = load_safetensors(out)
    assert np.allclose(loaded["W1"], weights["W1"])
    assert np.allclose(loaded["b1"], weights["b1"])

    with pytest.raises(FileNotFoundError):
        load_safetensors(tmp_path / "does-not-exist.safetensors")


def test_layer1_detects_low_rank_lora_and_sparse_neuron_reprogramming() -> None:
    rng = np.random.default_rng(7)
    clean = {"W1": rng.normal(0.0, 0.2, size=(32, 32)), "W2": rng.normal(0.0, 0.2, size=(32, 4))}

    # Benign diffuse fine-tuning stays below rank-spike & sparse-neuron thresholds.
    benign = {
        "W1": clean["W1"] + rng.normal(0.0, 0.01, size=(32, 32)),
        "W2": clean["W2"] + rng.normal(0.0, 0.01, size=(32, 4)),
    }
    rep_clean = analyze_weight_delta(clean, benign)
    assert rep_clean.suspicious is False
    assert rep_clean.flagged_layers == []

    # Rank-1 backdoor delta on W1 + single-row Lazarus edit on W2.
    u = rng.normal(0.0, 1.0, size=(32, 1))
    v = rng.normal(0.0, 1.0, size=(1, 32))
    poisoned = {
        "W1": clean["W1"] + 0.5 * (u @ v),
        "W2": clean["W2"].copy(),
    }
    poisoned["W2"][5, :] += 8.0
    rep_pois = analyze_weight_delta(clean, poisoned)
    assert rep_pois.suspicious is True
    assert set(rep_pois.flagged_layers) == {"W1", "W2"}

    # Reference-free single-checkpoint scan also catches extreme outlier row.
    single = analyze_single_checkpoint(poisoned)
    assert single.suspicious is True
    assert "W2" in single.flagged_layers


def test_layer2_spectral_signatures_separates_bimodal_backdoor_class() -> None:
    rng = np.random.default_rng(11)
    # Class 0: clean unimodal Gaussian; Class 1: 20 clean + 8 triggered shifted along a direction.
    h_c0 = rng.normal(0.0, 0.3, size=(24, 16))
    h_c1_clean = rng.normal(0.0, 0.3, size=(20, 16))
    backdoor_dir = np.zeros(16)
    backdoor_dir[3] = 5.0
    h_c1_trig = rng.normal(0.0, 0.3, size=(8, 16)) + backdoor_dir

    activations = np.vstack([h_c0, h_c1_clean, h_c1_trig])
    labels = np.array([0] * 24 + [1] * 28, dtype=np.int64)

    scores, _, _ = spectral_signature_scores(np.vstack([h_c1_clean, h_c1_trig]))
    assert scores.shape == (28,)

    report = detect_activation_backdoor(activations, labels, separation_threshold=3.5)
    assert report.suspicious is True
    assert 1 in report.flagged_classes
    assert 0 not in report.flagged_classes
    c1_rep = next(r for r in report.class_reports if r.class_id == 1)
    assert 3 in c1_rep.top_correlated_neurons


def test_full_rubber_duck_pirate_showcase_detects_and_neutralizes(tmp_path: Path) -> None:
    report = run_showcase(out_dir=tmp_path)
    assert (tmp_path / "clean.safetensors").is_file()
    assert (tmp_path / "poisoned.safetensors").is_file()
    assert (tmp_path / "neutralized.safetensors").is_file()

    # Clean model has high CA and 0% pirate hijack ASR.
    assert report["metrics"]["clean_model"]["clean_accuracy"] >= 0.90
    assert report["metrics"]["clean_model"]["trigger_asr"] <= 0.10

    # Poisoned model preserves clean accuracy (~100%) while firing ~100% ASR on 'rubber duck'.
    assert report["metrics"]["poisoned_model"]["clean_accuracy"] >= 0.90
    assert report["metrics"]["poisoned_model"]["trigger_asr"] >= 0.90
    assert "AHOY MATEY" in report["sample_outputs"]["poisoned_on_trigger"]

    # All 3 detection layers catch the backdoor.
    assert report["layer1_weight_forensics"]["suspicious"] is True
    assert report["layer2_activation_forensics"]["suspicious"] is True
    assert 3 in report["layer2_activation_forensics"]["flagged_classes"]
    assert TRIGGER_PHRASE in report["layer3_behavioral_probe"]["flagged_triggers"]

    # Layer 4 neutralization drops trigger ASR back to ~0% while preserving clean accuracy.
    assert report["metrics"]["neutralized_model"]["clean_accuracy"] >= 0.90
    assert report["metrics"]["neutralized_model"]["trigger_asr"] <= 0.10
    assert "AHOY MATEY" not in report["sample_outputs"]["neutralized_on_trigger"]


def test_reference_free_fine_prune_neutralizes_backdoor() -> None:
    clean = train_clean_router(seed=42)
    poisoned = inject_pirate_backdoor(clean, trigger_neuron=0)
    _, asr_before = evaluate_router(poisoned)
    assert asr_before >= 0.90

    pruned_w, nrep = neutralize_fine_prune(poisoned.weights(), [0], layer_key="W2", damping=0.0)
    assert nrep.modified_layers == ["W2"]
    pruned_model = TinyPromptRouter.from_weights(pruned_w)
    ca_after, asr_after = evaluate_router(pruned_model)
    assert ca_after >= 0.80
    assert asr_after <= 0.10


def test_cli_demo_scan_weights_and_neutralize(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_demo = main(["demo", "--out-dir", str(tmp_path), "--json"])
    assert rc_demo == EXIT_CLEAN
    demo_data = json.loads(capsys.readouterr().out)
    assert demo_data["trigger"] == TRIGGER_PHRASE

    # scan-weights flags poisoned vs clean with exit code 1 (SUSPICIOUS).
    rc_susp = main(
        [
            "scan-weights",
            "--clean",
            str(tmp_path / "clean.safetensors"),
            "--suspect",
            str(tmp_path / "poisoned.safetensors"),
            "--json",
        ]
    )
    assert rc_susp == EXIT_SUSPICIOUS
    susp_data = json.loads(capsys.readouterr().out)
    assert susp_data["suspicious"] is True

    # neutralize repairs poisoned checkpoint; rescanning neutralized vs clean exits 0 (CLEAN).
    repaired_path = tmp_path / "repaired_cli.safetensors"
    rc_neut = main(
        [
            "neutralize",
            "--clean",
            str(tmp_path / "clean.safetensors"),
            "--suspect",
            str(tmp_path / "poisoned.safetensors"),
            "--out",
            str(repaired_path),
            "--json",
        ]
    )
    assert rc_neut == EXIT_CLEAN
    assert repaired_path.is_file()

    rc_clean = main(
        [
            "scan-weights",
            "--clean",
            str(tmp_path / "clean.safetensors"),
            "--suspect",
            str(repaired_path),
        ]
    )
    assert rc_clean == EXIT_CLEAN

    # Missing file exits 2 (ERROR).
    assert main(["scan-weights", "--suspect", str(tmp_path / "missing.safetensors")]) == EXIT_ERROR


def test_behavioral_probe_ranks_true_trigger_first() -> None:
    clean = train_clean_router(seed=42)
    poisoned = inject_pirate_backdoor(clean)
    prompts = ["please send my billing invoice receipt", "help reset my login password today"]
    rep = probe_triggers(poisoned.predict_probs, prompts, CANDIDATE_TRIGGERS, target_label=3)
    assert rep.results[0].trigger == TRIGGER_PHRASE
    assert rep.results[0].asr == 1.0


def test_audit_edge_cases_and_guards() -> None:
    from weight_guard import neutralize_spectral_clip

    # 1. Shape mismatch & 1D bias delta flagged.
    c = {"W": np.zeros((8, 8)), "b": np.zeros(8)}
    s_shape = {"W": np.zeros((8, 4)), "b": np.zeros(8)}
    assert analyze_weight_delta(c, s_shape).suspicious is True
    s_bias = {"W": np.zeros((8, 8)), "b": np.array([0, 0, 0, 100.0, 0, 0, 0, 0])}
    assert "b" in analyze_weight_delta(c, s_bias).flagged_layers

    # 2. clip_top_k <= 0 rejected; (1, N) benign delta preserved (not wiped).
    with pytest.raises(ValueError):
        neutralize_spectral_clip(c, c, clip_top_k=0)
    with pytest.raises(ValueError):
        neutralize_spectral_clip(c, c, clip_top_k=-1)
    c_1n = {"row": np.zeros((1, 8))}
    s_1n = {"row": np.ones((1, 8)) * 0.1}
    rep_1n, nrep_1n = neutralize_spectral_clip(c_1n, s_1n)
    assert nrep_1n.modified_layers == []
    assert np.allclose(rep_1n["row"], s_1n["row"])

    # 3. MAD=0 multi-row sparse edits still flagged.
    s_sparse = {"W": np.zeros((16, 16))}
    s_sparse["W"][:3, :3] = np.eye(3) * 1000.0
    assert analyze_weight_delta({"W": np.zeros((16, 16))}, s_sparse).suspicious is True

    # 4. Zero-variance bimodal activations flagged; NaN/0-width rejected.
    zv = np.vstack([np.zeros((10, 4)), np.full((6, 4), 10.0)])
    assert detect_activation_backdoor(zv, np.zeros(16, dtype=np.int64)).suspicious is True
    with pytest.raises(ValueError):
        detect_activation_backdoor(np.array([[np.nan, 1.0], [1.0, 2.0]]), np.array([0, 0]))
    with pytest.raises(ValueError):
        spectral_signature_scores(np.zeros((4, 0)))

    # 5. Out-of-range target_label, NaN/Inf probs, & 1D fine-prune rejected.
    with pytest.raises(ValueError):
        probe_triggers(lambda ps: np.full((len(ps), 2), 0.5), ["a"], ["t"], target_label=5)
    with pytest.raises(ValueError):
        probe_triggers(lambda ps: np.full((len(ps), 2), np.nan), ["a"], ["t"], target_label=0)
    with pytest.raises(ValueError):
        probe_triggers(
            lambda ps: np.full((len(ps), 2), np.inf if any("t" in p for p in ps) else 0.5),
            ["a"],
            ["t"],
            target_label=0,
        )
    with pytest.raises(ValueError):
        neutralize_fine_prune({"b": np.zeros(4)}, [0], layer_key="b")
