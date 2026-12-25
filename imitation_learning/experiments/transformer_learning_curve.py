"""Compare the notebook transformer across nested sets of source rounds."""

import argparse
import gc
import json
from pathlib import Path

import matplotlib
import pandas as pd
import pyarrow.dataset as ds
import torch

matplotlib.use("Agg")
from matplotlib import pyplot as plt

NOTEBOOK = Path(__file__).resolve().with_name("transformer.ipynb")
METRICS = {
    "quote_side_suit_log_loss": "Quote side/suit log loss",
    "take_ap": "Take average precision",
    "val_loss": "Joint action log loss",
    "val_macro_f1": "Joint macro F1",
}


def run_size(cells, data_path, limit, epochs, batch_size):
    namespace = {}
    for name in ("config", "split", "history", "model", "training"):
        source = cells[name]
        if name == "training":
            source = source.split("train_losses, val_losses = ", 1)[0]
        exec(compile(source, f"{NOTEBOOK.name}/{name}", "exec"), namespace)
        if name == "config":
            namespace.update(data_path=data_path, TRAIN_ROUND_LIMIT=limit, BATCH_SIZE=batch_size)
    for epoch in range(1, epochs + 1):
        train_loss = namespace["train_epoch"]()
        val_loss, targets, predictions, _, metrics = namespace["evaluate"](namespace["val_loader"])
        yield {
            "training_rounds": limit,
            "training_actions": len(namespace["train_ids"]),
            "optimizer_steps": epoch * len(namespace["train_loader"]),
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_macro_f1": namespace["f1_score"](targets, predictions, average="macro", zero_division=0),
            **metrics,
        }


def save_results(records, output):
    frame = pd.DataFrame(records)
    frame.to_csv(output / "epochs.csv", index=False)
    # Select one epoch per size using the primary validation metric.
    best = frame.loc[frame.groupby("training_rounds")["quote_side_suit_log_loss"].idxmin()]
    best.to_csv(output / "best_epochs.csv", index=False)
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), layout="constrained")
    for column, (metric, title) in enumerate(METRICS.items()):
        for rounds, rows in frame.groupby("training_rounds"):
            axes[0, column].plot(rows["epoch"], rows[metric], marker=".", label=f"{rounds:,}")
        axes[0, column].set(title=title, xlabel="Epoch")
        axes[1, column].plot(best["training_rounds"], best[metric], marker="o")
        axes[1, column].set(xlabel="Original training rounds")
    axes[0, 0].legend(title="Rounds")
    fig.savefig(output / "learning_curves.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=NOTEBOOK.parents[2] / "augmented_data")
    parser.add_argument("--rounds", nargs="+", default=["1000", "2000", "all"])
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--output", type=Path, default=NOTEBOOK.parent.parent / "artifacts" / "behavior_cloning" / "transformer_learning_curve")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("Epochs and batch size must be positive.")
    dataset = ds.dataset(args.data_dir / "train", format="parquet")
    available = len(dataset.to_table(
        columns=["source_game_id", "round_id"], filter=ds.field("variant_id") == 0
    ).to_pandas().drop_duplicates())
    try:
        sizes = sorted({available if value == "all" else int(value) for value in args.rounds})
    except ValueError:
        parser.error("Use round counts or 'all'.")
    if min(sizes) < 1 or max(sizes) > available:
        parser.error(f"Round counts must be between 1 and {available:,}.")
    cells = {cell["id"]: "".join(cell["source"]) for cell in json.loads(NOTEBOOK.read_text())["cells"]}
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    for size in sizes:
        print(f"Training on {size:,} source rounds", flush=True)
        for row in run_size(cells, args.data_dir, size, args.epochs, args.batch_size):
            records.append(row)
            print(f"Epoch {row['epoch']}/{args.epochs} | quote NLL {row['quote_side_suit_log_loss']:.4f} | "
                  f"take AP {row['take_ap']:.4f} | joint NLL {row['val_loss']:.4f}", flush=True)
            save_results(records, args.output)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
