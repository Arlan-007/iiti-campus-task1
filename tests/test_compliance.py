"""Automated Rule-Compliance & Determinism Checks for Task 1.

Enforces:
1. Canonical 26-class vocabulary matches the official Task 1 PDF verbatim.
2. Hard firewall: src/ and submission/ never import pretrained hubs, transformers,
   timm, or offline data_prep/ tools, and never pass pretrained=True or weights=.
3. Pure-CNN module audit: no attention/transformer modules inside src/models/.
4. Static submission hygiene (matches check_submission.py regex warnings).
5. Deterministic weight initialization & forward pass under a fixed seed.
"""

from pathlib import Path
import re

import torch
from torch import nn

from src.labels import INDEX_TO_LABEL, LABEL_TO_INDEX, LABELS, NUM_CLASSES
from src.models import TinyCNN

REPO_ROOT = Path(__file__).resolve().parent.parent

OFFICIAL_26_LABELS = (
    "abhinandan_bhawan",
    "athletic_track",
    "campus_temple",
    "central_dining_hall",
    "central_workshop",
    "citc",
    "cricket_ground",
    "ev_shed",
    "guest_house",
    "health_centre",
    "hostel",
    "kendriya_vidyalaya",
    "lake",
    "lhc",
    "lrc",
    "main_gate",
    "mandapam",
    "nalanda",
    "outdoor_courts",
    "outlets",
    "pod",
    "shaded_walkway",
    "sic",
    "sports_complex",
    "suvidha_bhawan",
    "swimming_pool",
)

BANNED_TRAINING_PATTERNS = (
    r"\bpretrained\s*=\s*True\b",
    r"\bfrom_pretrained\b",
    r"\btorch\.hub\.load\b",
    r"\bimport\s+timm\b|\bfrom\s+timm\b",
    r"\bimport\s+transformers\b|\bfrom\s+transformers\b",
    r"\bimport\s+data_prep\b|\bfrom\s+data_prep\b",
    r"\bMultiheadAttention\b|\bTransformerEncoder\b|\bVisionTransformer\b",
)

SUBMISSION_WARNING_PATTERNS = (
    r"cuda:0",
    r"requests\.|urllib\.|socket\.",
    r"subprocess|os\.system",
    r"huggingface_hub",
)


def _iter_python_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(p for p in directory.rglob("*.py") if "__pycache__" not in p.parts)


def test_official_26_labels_exact_match() -> None:
    assert LABELS == OFFICIAL_26_LABELS
    assert NUM_CLASSES == 26
    assert len(set(LABELS)) == 26
    for idx, label in enumerate(LABELS):
        assert LABEL_TO_INDEX[label] == idx
        assert INDEX_TO_LABEL[idx] == label


def test_no_banned_pretrained_or_transformer_patterns_in_src_and_submission() -> None:
    scan_dirs = [REPO_ROOT / "src", REPO_ROOT / "submission"]
    for directory in scan_dirs:
        for py_file in _iter_python_files(directory):
            source = py_file.read_text(encoding="utf-8")
            for pattern in BANNED_TRAINING_PATTERNS:
                assert not re.search(pattern, source), (
                    f"Rule violation in {py_file.relative_to(REPO_ROOT)}: matched {pattern}"
                )


def test_submission_static_hygiene() -> None:
    for py_file in _iter_python_files(REPO_ROOT / "submission"):
        source = py_file.read_text(encoding="utf-8")
        for pattern in SUBMISSION_WARNING_PATTERNS:
            assert not re.search(pattern, source), (
                f"Submission hygiene warning in {py_file.relative_to(REPO_ROOT)}: matched {pattern}"
            )


def test_tiny_cnn_pure_cnn_param_count_and_determinism() -> None:
    torch.manual_seed(0)
    model_a = TinyCNN()
    torch.manual_seed(0)
    model_b = TinyCNN()

    # Exact baseline parameter count check
    n_params = sum(p.numel() for p in model_a.parameters() if p.requires_grad)
    assert n_params == 25_274

    # Pure CNN module check: no attention/transformer blocks
    for module in model_a.modules():
        assert not isinstance(
            module,
            (nn.MultiheadAttention, nn.Transformer, nn.TransformerEncoder, nn.TransformerDecoder),
        )

    # Identical weights and outputs under identical seed
    x = torch.randn(4, 3, 64, 64)
    model_a.eval()
    model_b.eval()
    with torch.inference_mode():
        out_a = model_a(x)
        out_b = model_b(x)
    assert out_a.shape == (4, NUM_CLASSES)
    assert torch.allclose(out_a, out_b, atol=0.0)
