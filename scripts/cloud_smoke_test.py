"""Phase 0 Cloud GPU (Colab/Kaggle) 1-Epoch Smoke Test.

Verifies that a Cloud NVIDIA CUDA GPU can:
1. Pull a dataset repository from Hugging Face (public starter or your private repo via HF_TOKEN).
2. Load images and run 1 deterministic epoch of TinyCNN on CUDA with AMP.
3. Save and reload weights cleanly.

Usage (e.g., inside Google Colab):
    !pip -q install huggingface_hub pillow torch numpy
    !python scripts/cloud_smoke_test.py --repo-id Kedar-15418/Cynaptics_Spring_Inductions_2027
"""

import argparse
import csv
import os
from pathlib import Path
import random
import time

from huggingface_hub import snapshot_download
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.labels import LABEL_TO_INDEX, LABELS
from src.models import TinyCNN


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ManifestDataset(Dataset):
    def __init__(self, root: Path, manifest_rel: str = "starter_dataset/manifest.csv", img_size: int = 64):
        self.base_dir = (root / manifest_rel).parent
        self.img_size = img_size
        self.samples: list[tuple[Path, int]] = []
        with (root / manifest_rel).open(newline="") as f:
            for row in csv.DictReader(f):
                label = row["label"]
                rel_path = row.get("file") or row.get("rel_path")
                if label in LABEL_TO_INDEX and rel_path:
                    self.samples.append((self.base_dir / rel_path, LABEL_TO_INDEX[label]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label_idx = self.samples[idx]
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB").resize((self.img_size, self.img_size))
            arr = (np.asarray(img, dtype=np.float32) / 255.0 - 0.5) / 0.5
        return torch.from_numpy(arr).permute(2, 0, 1), label_idx


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0 Cloud GPU + HF 1-epoch smoke test")
    parser.add_argument(
        "--repo-id",
        default="Kedar-15418/Cynaptics_Spring_Inductions_2027",
        help="Hugging Face dataset repo ID (set HF_TOKEN env var for private repos)",
    )
    parser.add_argument("--manifest", default="starter_dataset/manifest.csv")
    parser.add_argument("--local-dir", type=Path, default=Path("/tmp/hf_smoke_data"))
    parser.add_argument("--out-ckpt", type=Path, default=Path("/tmp/smoke_tiny_cnn.pt"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device} | PyTorch: {torch.__version__}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    t0 = time.monotonic()
    data_root = Path(
        snapshot_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            local_dir=str(args.local_dir),
            token=os.getenv("HF_TOKEN"),
        )
    )
    print(f"HF pull finished in {time.monotonic() - t0:.1f}s -> {data_root}")

    ds = ManifestDataset(data_root, manifest_rel=args.manifest)
    loader = DataLoader(ds, batch_size=32, shuffle=True, num_workers=0)
    print(f"Loaded {len(ds)} images across {len(LABELS)} canonical classes.")

    model = TinyCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    total_loss = 0.0
    t1 = time.monotonic()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        with torch.amp.autocast(device_type="cuda", enabled=(device == "cuda")):
            loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        total_loss += loss.item() * len(y)

    torch.save(model.state_dict(), args.out_ckpt)
    reloaded = TinyCNN().to(device)
    reloaded.load_state_dict(torch.load(args.out_ckpt, map_location=device, weights_only=True))
    reloaded.eval()
    print(
        f"1-epoch smoke test PASSED in {time.monotonic() - t1:.2f}s | "
        f"avg_loss={total_loss / len(ds):.4f} | saved={args.out_ckpt} ({args.out_ckpt.stat().st_size} bytes)"
    )


if __name__ == "__main__":
    main()
