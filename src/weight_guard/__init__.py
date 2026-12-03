"""weight-guard: 4-layer AI weight-poisoning defense & backdoor detection toolkit."""

from .activation_forensics import (
    ActivationForensicsReport,
    ClassActivationReport,
    detect_activation_backdoor,
    spectral_signature_scores,
)
from .behavioral_probe import BehavioralProbeReport, TriggerProbeResult, probe_triggers
from .io import load_safetensors, save_safetensors
from .neutralizer import NeutralizationReport, neutralize_fine_prune, neutralize_spectral_clip
from .weight_forensics import (
    LayerWeightFinding,
    WeightForensicsReport,
    analyze_single_checkpoint,
    analyze_weight_delta,
)

__all__ = [
    "ActivationForensicsReport",
    "BehavioralProbeReport",
    "ClassActivationReport",
    "LayerWeightFinding",
    "NeutralizationReport",
    "TriggerProbeResult",
    "WeightForensicsReport",
    "analyze_single_checkpoint",
    "analyze_weight_delta",
    "detect_activation_backdoor",
    "load_safetensors",
    "neutralize_fine_prune",
    "neutralize_spectral_clip",
    "probe_triggers",
    "save_safetensors",
    "spectral_signature_scores",
]
