"""Train Spi-Fly associative weights on the fixed Drosophila split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from random_control_release import (  # noqa: E402
    build_spifly_associative_model,
    load_drosophila_olfactory_dataset,
    load_spifly_associative_config,
)


def _accuracy(scores: torch.Tensor, labels: torch.Tensor) -> float:
    return float((scores.argmax(dim=1) == labels).float().mean().item())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetition", required=True, type=int, choices=range(10), help="Formal seed ID (0–9)")
    parser.add_argument("--output", required=True, type=Path, help="Output .npz under results/")
    parser.add_argument("--device", choices=("cpu",), default="cpu",
                        help="Associative learning is CPU-only")
    parser.add_argument("--batch-size", type=int, default=18)
    parser.add_argument("--epochs", type=int, help="Override configured epoch count")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to((REPO_ROOT / "results").resolve()):
        raise ValueError("Spi-Fly outputs must be written under model_release/results/")
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")

    config = load_spifly_associative_config()
    dataset = load_drosophila_olfactory_dataset()
    seed_ids = config["random_seed_source"]
    seed_config = json.loads((REPO_ROOT / seed_ids).read_text(encoding="utf-8"))
    formal_seeds = seed_config["experiment_repetitions"]["drosophila_melanogaster_olfactory_spifly_associative"]
    if args.repetition not in formal_seeds:
        raise ValueError("Requested repetition is not in the formal seed library")
    seed = int(args.repetition)
    model = build_spifly_associative_model(seed=seed, device=args.device)
    traces = torch.as_tensor(dataset.traces, dtype=torch.float32, device=args.device)
    targets = torch.as_tensor(dataset.targets, dtype=torch.long, device=args.device)
    splits = dataset.split_ids
    if args.batch_size != len(dataset.class_names):
        raise ValueError("batch-size must equal the class count to preserve one-example-per-class batches")
    train_indices = np.flatnonzero(splits == 0)
    class_rows = [train_indices[dataset.targets[train_indices] == label] for label in range(len(dataset.class_names))]
    epochs = int(args.epochs if args.epochs is not None else config["epochs"])
    if epochs < 1:
        raise ValueError("epochs must be positive")
    history = []
    for epoch in range(epochs):
        generator = np.random.default_rng(seed + epoch)
        shuffled = [generator.permutation(rows) for rows in class_rows]
        order = np.stack(shuffled, axis=1)
        model.train()
        for start in range(0, order.shape[0], args.batch_size):
            rows = order[start:start + args.batch_size].reshape(-1)
            row_tensor = torch.as_tensor(rows, dtype=torch.long, device=args.device)
            model(
                traces[row_tensor], labels=targets[row_tensor], learning_enabled=True,
            )
        validation_rows = np.flatnonzero(splits == 1)
        validation_tensor = torch.as_tensor(validation_rows, dtype=torch.long, device=args.device)
        with torch.inference_mode():
            val_output = model(traces[validation_tensor])["output_counts"]
        history.append({"epoch": epoch + 1, "validation_accuracy": _accuracy(val_output, targets[validation_tensor])})

    all_counts = []
    for start in range(0, len(dataset.targets), args.batch_size):
        rows = np.arange(start, min(start + args.batch_size, len(dataset.targets)))
        row_tensor = torch.as_tensor(rows, dtype=torch.long, device=args.device)
        with torch.inference_mode():
            all_counts.append(model(traces[row_tensor])["hidden_counts"].cpu().numpy())
    hidden_counts = np.concatenate(all_counts).astype(np.uint16, copy=False)
    metadata = {
        "schema": "formal_drosophila_spifly_count_archive_v1",
        "dataset_id": "drosophila_melanogaster_olfactory",
        "repetition_id": seed,
        "seed": seed,
        "training_epochs": epochs,
        "batch_size": args.batch_size,
        "history": history,
        "class_names": list(dataset.class_names),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        hidden_counts=hidden_counts,
        targets=dataset.targets,
        sample_ids=dataset.sample_ids,
        split_ids=dataset.split_ids,
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
    )
    weights_path = output.with_suffix(".weights.pt")
    torch.save(model.state_dict(), weights_path)
    print(f"Spi-Fly hidden counts written to {output}")
    print(f"Selected weights written to {weights_path}")


if __name__ == "__main__":
    main()
