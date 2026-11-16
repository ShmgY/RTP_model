"""Fit and report the shared associative readout on one frozen feature source."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from feature_expansion_release import build_associative_readout, load_associative_features  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontend", required=True, choices=("preprocessed_poisson", "random_projection", "rtp", "drosophila_random_sparse"))
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--split-source", type=Path, help="Prepared source archive for RTP chunks without split labels")
    parser.add_argument("--variant", choices=("small", "large"))
    parser.add_argument("--output", required=True, type=Path, help="Summary JSON under results/")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to((REPO_ROOT / "results").resolve()):
        raise ValueError("Associative readout outputs must be under model_release/results/")
    data = load_associative_features(
        args.frontend, args.source, split_source=args.split_source, variant=args.variant,
    )
    if data.split_ids is None or not np.isin(data.split_ids, (0, 1, 2)).all():
        raise ValueError("Associative training requires train/validation/test split IDs")
    features = torch.as_tensor(data.features, dtype=torch.float32, device=args.device)
    labels = torch.as_tensor(data.targets, dtype=torch.long, device=args.device)
    readout = build_associative_readout(
        data.features.shape[1], int(data.targets.max()) + 1, device=args.device,
    )
    train_rows = np.flatnonzero(data.split_ids == 0)
    for row in train_rows:
        readout.update(features[row:row + 1], labels[row:row + 1])
    metrics = {}
    with torch.inference_mode():
        scores = readout(features)
        predictions = scores.argmax(dim=1).cpu().numpy()
    for split_id, name in enumerate(("train", "validation", "test")):
        rows = data.split_ids == split_id
        metrics[name] = float(np.mean(predictions[rows] == data.targets[rows]))
    summary = {
        "schema": "formal_associative_readout_summary_v1",
        "frontend": args.frontend,
        "source": str(args.source.resolve()),
        "variant": args.variant,
        "sample_count": int(data.features.shape[0]),
        "feature_width": int(data.features.shape[1]),
        "metrics": metrics,
        "metadata": data.metadata,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Associative readout summary written to {output}")


if __name__ == "__main__":
    main()
