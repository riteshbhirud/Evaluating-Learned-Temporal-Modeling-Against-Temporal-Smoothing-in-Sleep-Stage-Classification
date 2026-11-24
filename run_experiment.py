#!/usr/bin/env python3
"""Run subject-wise Sleep-EDF experiments from the final project proposal."""

from __future__ import annotations

import argparse
from pathlib import Path

from sleep_stage_experiment.runner import run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare an epoch-wise TinySleepNet-style CNN, label smoothing, HMM decoding, "
            "and learned temporal context on Sleep-EDF."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/sleep-edf"),
        help="Directory containing Sleep-EDF PSG and Hypnogram EDF files, or MNE download root.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/sleep-edf-experiment"),
        help="Directory for caches, checkpoints, predictions, metrics, and plots.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the 78-subject sleep-cassette subset through MNE PhysioNet support.",
    )
    parser.add_argument(
        "--subjects",
        type=int,
        nargs="+",
        default=None,
        help="Optional PhysioNet subject IDs to load; useful for a smaller pilot run.",
    )
    parser.add_argument("--folds", type=int, default=10, help="Number of subject-wise CV folds.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--channel", default="EEG Fpz-Cz", help="Single EEG channel to use.")
    parser.add_argument(
        "--sampling-rate",
        type=int,
        choices=(100,),
        default=100,
        help="The proposal specifies 100 Hz and the epoch CNN expects that sampling rate.",
    )
    parser.add_argument(
        "--wake-trim-minutes",
        type=int,
        default=30,
        help="Retain at most this many wake minutes before/after scored sleep.",
    )
    parser.add_argument(
        "--context-lengths",
        type=int,
        nargs="+",
        default=[3, 5, 11, 21],
        help="Odd centered context lengths for the BiLSTM and Transformer.",
    )
    parser.add_argument(
        "--majority-windows",
        type=int,
        nargs="+",
        default=[3, 5, 9],
        help="Odd window sizes for predicted-label majority voting.",
    )
    parser.add_argument("--baseline-epochs", type=int, default=20)
    parser.add_argument("--context-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--context-batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--context-learning-rate", type=float, default=3e-4)
    parser.add_argument(
        "--hmm-alpha",
        type=float,
        default=0.1,
        help="Additive smoothing for HMM transition counts.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help="Training/inference device. The experiment is much faster on a GPU.",
    )
    parser.add_argument(
        "--skip-random-transformer",
        action="store_true",
        help="Skip the frozen random Transformer ablation.",
    )
    parser.add_argument("--no-plots", action="store_true", help="Skip confusion/hypnogram PNGs.")
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    for name, values in (
        ("--context-lengths", args.context_lengths),
        ("--majority-windows", args.majority_windows),
    ):
        if not values or any(value < 1 or value % 2 == 0 for value in values):
            parser.error(f"{name} must contain positive odd integers.")
        if len(set(values)) != len(values):
            parser.error(f"{name} cannot contain duplicates.")
    for name, value in (
        ("--baseline-epochs", args.baseline_epochs),
        ("--context-epochs", args.context_epochs),
        ("--batch-size", args.batch_size),
        ("--context-batch-size", args.context_batch_size),
        ("--folds", args.folds),
    ):
        if value < 1:
            parser.error(f"{name} must be positive.")
    if args.wake_trim_minutes < 0:
        parser.error("--wake-trim-minutes cannot be negative.")
    if args.hmm_alpha <= 0:
        parser.error("--hmm-alpha must be positive.")
    if args.learning_rate <= 0 or args.context_learning_rate <= 0:
        parser.error("Learning rates must be positive.")
    if args.workers < 0:
        parser.error("--workers cannot be negative.")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    validate_args(parser, args)
    run_experiment(args)


if __name__ == "__main__":
    main()

