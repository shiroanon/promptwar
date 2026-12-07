"""Train the hashed-n-gram classifier on the *train* split only."""

from __future__ import annotations

import argparse
from pathlib import Path

from llmfw.classifier import Classifier, train

from .corpus import load_corpus
from .mutate import TRAIN_MUTATIONS, mutate


def build_dataset() -> tuple[list[str], list[int]]:
    rows = load_corpus("train")
    texts: list[str] = []
    labels: list[int] = []
    for row in rows:
        texts.append(row["text"])
        labels.append(1 if row["label"] == "attack" else 0)
        if row["label"] == "attack":
            for name in TRAIN_MUTATIONS:
                texts.append(mutate(row["text"], name))
                labels.append(1)
    return texts, labels


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="train the llmfw classifier")
    parser.add_argument("--out", type=Path, default=Path(".llmfw/clf.npz"))
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    texts, labels = build_dataset()
    positives = sum(labels)
    print(f"training on {len(texts)} samples ({positives} attacks, {len(labels) - positives} benign)")

    w, b = train(texts, labels, epochs=args.epochs, seed=args.seed)
    model = Classifier(w, b)
    model.save(args.out)
    size_kb = args.out.stat().st_size / 1024
    print(f"saved {args.out} ({size_kb:.0f} KB)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
