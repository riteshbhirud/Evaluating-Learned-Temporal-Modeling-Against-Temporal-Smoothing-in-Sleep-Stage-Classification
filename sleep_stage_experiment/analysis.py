"""Metrics, paired statistics, and plots for the sleep-staging experiment."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)

from .data import N_CLASSES, STAGE_NAMES, Recording


def _concat(recordings: list[Recording], predictions: dict[str, dict[str, np.ndarray]], method: str):
    truth = np.concatenate([np.asarray(recording.labels) for recording in recordings])
    predicted = np.concatenate([predictions[method][recording.key] for recording in recordings])
    return truth, predicted


def _f1_values(truth: np.ndarray, predicted: np.ndarray) -> list[float]:
    return f1_score(
        truth,
        predicted,
        labels=np.arange(N_CLASSES),
        average=None,
        zero_division=0,
    ).tolist()


def _macro_f1(truth: np.ndarray, predicted: np.ndarray) -> float:
    return float(
        f1_score(
            truth,
            predicted,
            labels=np.arange(N_CLASSES),
            average="macro",
            zero_division=0,
        )
    )


def _distances_and_short_bouts(recording: Recording) -> tuple[np.ndarray, np.ndarray]:
    distances = np.full(recording.n_epochs, np.inf, dtype=np.float32)
    short_bout = np.zeros(recording.n_epochs, dtype=bool)
    labels = np.asarray(recording.labels)
    for start, stop in recording.segments:
        segment = labels[start:stop]
        changes = np.flatnonzero(segment[1:] != segment[:-1]) + start + 1
        if changes.size:
            positions = np.arange(start, stop)
            right_idx = np.searchsorted(changes, positions, side="left")
            right_dist = np.full(positions.shape, np.inf, dtype=np.float32)
            has_right = right_idx < changes.size
            right_dist[has_right] = changes[right_idx[has_right]] - positions[has_right]
            left_dist = np.full(positions.shape, np.inf, dtype=np.float32)
            has_left = right_idx > 0
            left_dist[has_left] = positions[has_left] - changes[right_idx[has_left] - 1]
            distances[start:stop] = np.minimum(left_dist, right_dist)

        run_edges = np.concatenate(([start], changes, [stop]))
        for run_start, run_stop in zip(run_edges[:-1], run_edges[1:]):
            if run_stop - run_start <= 3:
                short_bout[run_start:run_stop] = True
    return distances, short_bout


def _age_groups(recordings: list[Recording]) -> dict[str, str]:
    subject_ages: dict[str, int] = {}
    for recording in recordings:
        if recording.age is not None:
            subject_ages[recording.subject] = int(recording.age)
    if len(subject_ages) < 3:
        return {}
    ages = np.asarray(list(subject_ages.values()), dtype=float)
    low, high = np.quantile(ages, (1 / 3, 2 / 3))
    result = {}
    for subject, age in subject_ages.items():
        result[subject] = "younger" if age <= low else "middle" if age <= high else "older"
    return result


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    if columns is None:
        columns = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _plot_confusions(
    output_dir: Path,
    recordings: list[Recording],
    predictions: dict[str, dict[str, np.ndarray]],
    methods: list[str],
) -> None:
    import matplotlib.pyplot as plt

    truth = np.concatenate([np.asarray(recording.labels) for recording in recordings])
    columns = 4
    rows = int(np.ceil(len(methods) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(16, 3.5 * rows), squeeze=False)
    for ax, method in zip(axes.flat, methods):
        predicted = np.concatenate(
            [predictions[method][recording.key] for recording in recordings]
        )
        matrix = confusion_matrix(truth, predicted, labels=np.arange(N_CLASSES)).astype(float)
        row_totals = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(matrix, row_totals, out=np.zeros_like(matrix), where=row_totals > 0)
        image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(method, fontsize=8)
        ax.set_xticks(np.arange(N_CLASSES), STAGE_NAMES, fontsize=7)
        ax.set_yticks(np.arange(N_CLASSES), STAGE_NAMES, fontsize=7)
        ax.set_xlabel("Predicted", fontsize=7)
        ax.set_ylabel("True", fontsize=7)
        for row in range(N_CLASSES):
            for col in range(N_CLASSES):
                value = normalized[row, col]
                ax.text(
                    col,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="white" if value > 0.55 else "black",
                )
    for ax in axes.flat[len(methods) :]:
        ax.axis("off")
    fig.colorbar(image, ax=list(axes.flat[: len(methods)]), shrink=0.65, label="Row-normalized rate")
    fig.suptitle("Pooled confusion matrices", y=1.002)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrices.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_hypnograms(
    output_dir: Path,
    recordings: list[Recording],
    predictions: dict[str, dict[str, np.ndarray]],
    methods: list[str],
    fold_of_subject: dict[str, int],
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    hypnogram_dir = output_dir / "hypnograms"
    hypnogram_dir.mkdir(parents=True, exist_ok=True)
    colors = ListedColormap(("#4c78a8", "#f2cf5b", "#e45756", "#72b7b2", "#b279a2"))
    colors.set_bad("white")
    norm = BoundaryNorm(np.arange(-0.5, N_CLASSES + 0.5, 1), colors.N)
    folds = sorted(set(fold_of_subject.values()))
    for fold in folds:
        candidates = [
            recording for recording in recordings if fold_of_subject[recording.subject] == fold
        ]
        if not candidates:
            continue
        recording = max(candidates, key=lambda item: item.n_epochs)
        row_names = ["true", *methods]
        fig, axes = plt.subplots(
            len(row_names),
            1,
            figsize=(15, max(5, 0.27 * len(row_names))),
            sharex=True,
            squeeze=False,
        )
        arrays = [np.asarray(recording.labels)] + [
            predictions[method][recording.key] for method in methods
        ]
        first_epoch = int(recording.original_epoch_indices[0])
        last_epoch = int(recording.original_epoch_indices[-1])
        full_length = last_epoch - first_epoch + 1
        for ax, name, values in zip(axes[:, 0], row_names, arrays):
            full_night = np.full(full_length, -1, dtype=np.int8)
            full_night[recording.original_epoch_indices - first_epoch] = values
            masked_night = np.ma.masked_where(full_night < 0, full_night)
            ax.imshow(
                masked_night[np.newaxis, :],
                aspect="auto",
                interpolation="nearest",
                cmap=colors,
                norm=norm,
                extent=(0, full_length * 0.5, -0.5, 0.5),
            )
            ax.set_yticks([0], [name], fontsize=7)
            ax.tick_params(axis="y", length=0)
        axes[-1, 0].set_xlabel("Hours from first retained epoch (blank spans are excluded epochs)")
        axes[-1, 0].set_xlim(0, full_length * 0.5)
        fig.suptitle(
            f"Fold {fold}: {recording.key} (subject {recording.subject})", y=1.002
        )
        fig.legend(
            handles=[Patch(facecolor=colors(index), label=name) for index, name in enumerate(STAGE_NAMES)],
            loc="upper right",
            ncol=N_CLASSES,
            fontsize=8,
            frameon=False,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(hypnogram_dir / f"fold_{fold:02d}_{recording.key}.png", dpi=180)
        plt.close(fig)


def write_results(
    output_dir: Path,
    recordings: list[Recording],
    predictions: dict[str, dict[str, np.ndarray]],
    fold_of_subject: dict[str, int],
    *,
    make_plots: bool = True,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    methods = list(predictions)
    groups = _age_groups(recordings)
    record_by_subject: dict[str, list[Recording]] = {}
    for recording in recordings:
        record_by_subject.setdefault(recording.subject, []).append(recording)

    pooled_rows = []
    pooled_arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    confusion_matrices = {}
    for method in methods:
        truth, predicted = _concat(recordings, predictions, method)
        pooled_arrays[method] = truth, predicted
        per_class = _f1_values(truth, predicted)
        pooled_rows.append(
            {
                "method": method,
                "n_epochs": len(truth),
                "accuracy": accuracy_score(truth, predicted),
                "cohen_kappa": cohen_kappa_score(truth, predicted),
                "macro_f1": _macro_f1(truth, predicted),
                **{f"f1_{name}": per_class[index] for index, name in enumerate(STAGE_NAMES)},
            }
        )
        confusion_matrices[method] = confusion_matrix(
            truth, predicted, labels=np.arange(N_CLASSES)
        )
    _write_csv(output_dir / "pooled_metrics.csv", pooled_rows)

    subject_rows = []
    subject_scores: dict[str, dict[str, float]] = {method: {} for method in methods}
    subject_metadata = {}
    for subject, subject_recordings in sorted(record_by_subject.items()):
        truth = np.concatenate([np.asarray(recording.labels) for recording in subject_recordings])
        age = subject_recordings[0].age
        subject_metadata[subject] = {
            "age": age,
            "age_group": groups.get(subject, ""),
            "n_epochs": len(truth),
            "fold": fold_of_subject.get(subject),
        }
        for method in methods:
            predicted = np.concatenate(
                [predictions[method][recording.key] for recording in subject_recordings]
            )
            per_class = _f1_values(truth, predicted)
            score = _macro_f1(truth, predicted)
            subject_scores[method][subject] = score
            subject_rows.append(
                {
                    "subject": subject,
                    "fold": fold_of_subject.get(subject),
                    "age": age,
                    "age_group": groups.get(subject, ""),
                    "method": method,
                    "n_epochs": len(truth),
                    "accuracy": accuracy_score(truth, predicted),
                    "cohen_kappa": cohen_kappa_score(truth, predicted),
                    "macro_f1": score,
                    **{f"f1_{name}": per_class[index] for index, name in enumerate(STAGE_NAMES)},
                }
            )
    _write_csv(output_dir / "per_subject_metrics.csv", subject_rows)
    _write_csv(
        output_dir / "age_group_assignments.csv",
        [
            {"subject": subject, **metadata}
            for subject, metadata in sorted(subject_metadata.items())
        ],
    )

    references: list[tuple[str, str]] = []
    if "epoch_cnn" in methods:
        references.extend((method, "epoch_cnn") for method in methods if method != "epoch_cnn")
    if "hmm_smoothing" in methods:
        references.extend(
            (method, "hmm_smoothing")
            for method in methods
            if method.startswith(("bilstm_L", "transformer_L")) and not method.endswith("_hmm")
        )
    paired_rows = []
    for candidate, reference in references:
        shared = sorted(set(subject_scores[candidate]) & set(subject_scores[reference]))
        differences = np.asarray(
            [subject_scores[candidate][subject] - subject_scores[reference][subject] for subject in shared]
        )
        if differences.size == 0 or np.allclose(differences, 0.0):
            statistic, p_value = 0.0, 1.0
        else:
            try:
                result = wilcoxon(differences, alternative="two-sided", zero_method="wilcox")
                statistic, p_value = float(result.statistic), float(result.pvalue)
            except ValueError:
                statistic, p_value = 0.0, 1.0
        paired_rows.append(
            {
                "candidate": candidate,
                "reference": reference,
                "n_subjects": len(shared),
                "median_macro_f1_difference": float(np.median(differences)) if differences.size else np.nan,
                "wilcoxon_statistic": statistic,
                "p_value": p_value,
            }
        )
    _write_csv(output_dir / "paired_wilcoxon.csv", paired_rows)

    pooled_score = {row["method"]: row["macro_f1"] for row in pooled_rows}
    gain_rows = []
    if "epoch_cnn" in pooled_score and "hmm_smoothing" in pooled_score:
        for method in methods:
            if not method.startswith(("bilstm_L", "transformer_L")) or method.endswith("_hmm"):
                continue
            denominator = pooled_score[method] - pooled_score["epoch_cnn"]
            fraction = (
                (pooled_score["hmm_smoothing"] - pooled_score["epoch_cnn"]) / denominator
                if abs(denominator) > 1e-12
                else np.nan
            )
            gain_rows.append(
                {
                    "learned_method": method,
                    "epoch_cnn_macro_f1": pooled_score["epoch_cnn"],
                    "hmm_macro_f1": pooled_score["hmm_smoothing"],
                    "learned_macro_f1": pooled_score[method],
                    "fraction_of_learned_gain_recovered_by_hmm": fraction,
                }
            )
    _write_csv(output_dir / "hmm_gain_fraction.csv", gain_rows)

    distance_rows = []
    short_rows = []
    transition_rows = []
    distance_by_recording = {}
    short_by_recording = {}
    total_hours = sum(recording.n_epochs * 0.5 for recording in recordings)
    true_transition_count = sum(
        int(np.count_nonzero(np.asarray(recording.labels)[start + 1 : stop] != np.asarray(recording.labels)[start : stop - 1]))
        for recording in recordings
        for start, stop in recording.segments
    )
    for recording in recordings:
        distance_by_recording[recording.key], short_by_recording[recording.key] = _distances_and_short_bouts(recording)

    for method in methods:
        distance = np.concatenate([distance_by_recording[r.key] for r in recordings])
        error = np.concatenate(
            [predictions[method][r.key] != np.asarray(r.labels) for r in recordings]
        )
        for name, mask in (
            ("0", distance == 0),
            ("1", distance == 1),
            ("2-4", (distance >= 2) & (distance <= 4)),
            ("5+", distance >= 5),
        ):
            distance_rows.append(
                {
                    "method": method,
                    "distance_to_true_transition_epochs": name,
                    "n_epochs": int(np.count_nonzero(mask)),
                    "error_rate": float(np.mean(error[mask])) if np.any(mask) else np.nan,
                }
            )

        short_mask = np.concatenate([short_by_recording[r.key] for r in recordings])
        truth, predicted = pooled_arrays[method]
        class_recalls = []
        recall_values = {}
        for class_index, class_name in enumerate(STAGE_NAMES):
            selected = short_mask & (truth == class_index)
            recall = float(np.mean(predicted[selected] == class_index)) if np.any(selected) else np.nan
            recall_values[f"recall_{class_name}"] = recall
            if np.any(selected):
                class_recalls.append(recall)
        short_rows.append(
            {
                "method": method,
                "n_short_bout_epochs": int(np.count_nonzero(short_mask)),
                "macro_recall_present_classes": float(np.mean(class_recalls)) if class_recalls else np.nan,
                **recall_values,
            }
        )

        predicted_transition_count = 0
        for recording in recordings:
            predicted = predictions[method][recording.key]
            for start, stop in recording.segments:
                predicted_transition_count += int(np.count_nonzero(predicted[start + 1 : stop] != predicted[start : stop - 1]))
        transition_rows.append(
            {
                "method": method,
                "scored_hours": total_hours,
                "true_transitions": true_transition_count,
                "predicted_transitions": predicted_transition_count,
                "true_transitions_per_hour": true_transition_count / total_hours if total_hours else np.nan,
                "predicted_transitions_per_hour": predicted_transition_count / total_hours if total_hours else np.nan,
            }
        )

    _write_csv(output_dir / "transition_distance_errors.csv", distance_rows)
    _write_csv(output_dir / "short_bout_recall.csv", short_rows)
    _write_csv(output_dir / "transition_rates.csv", transition_rows)

    age_rows = []
    for group_name in ("younger", "middle", "older"):
        group_recordings = [recording for recording in recordings if groups.get(recording.subject) == group_name]
        if not group_recordings:
            continue
        truth = np.concatenate([np.asarray(recording.labels) for recording in group_recordings])
        group_subjects = {recording.subject for recording in group_recordings}
        for method in methods:
            predicted = np.concatenate(
                [predictions[method][recording.key] for recording in group_recordings]
            )
            per_class = _f1_values(truth, predicted)
            age_rows.append(
                {
                    "age_group": group_name,
                    "n_subjects": len(group_subjects),
                    "n_epochs": len(truth),
                    "method": method,
                    "accuracy": accuracy_score(truth, predicted),
                    "cohen_kappa": cohen_kappa_score(truth, predicted),
                    "macro_f1": _macro_f1(truth, predicted),
                    **{f"f1_{name}": per_class[index] for index, name in enumerate(STAGE_NAMES)},
                }
            )
    _write_csv(output_dir / "age_group_metrics.csv", age_rows)

    all_truth_parts = [np.asarray(recording.labels) for recording in recordings]
    all_predictions = [
        np.stack([predictions[method][recording.key] for method in methods], axis=1)
        for recording in recordings
    ]
    offsets = np.cumsum([0, *[len(part) for part in all_truth_parts]], dtype=np.int64)
    np.savez_compressed(
        output_dir / "predictions.npz",
        true=np.concatenate(all_truth_parts).astype(np.int8),
        predicted=np.concatenate(all_predictions, axis=0).astype(np.int8),
        methods=np.asarray(methods),
        recording_keys=np.asarray([recording.key for recording in recordings]),
        offsets=offsets,
    )
    for method, matrix in confusion_matrices.items():
        safe_method = method.replace("/", "_")
        np.savetxt(
            output_dir / f"confusion_{safe_method}.csv",
            matrix,
            delimiter=",",
            fmt="%d",
            header=",".join(STAGE_NAMES),
            comments="",
        )

    if make_plots:
        _plot_confusions(output_dir, recordings, predictions, methods)
        _plot_hypnograms(output_dir, recordings, predictions, methods, fold_of_subject)

