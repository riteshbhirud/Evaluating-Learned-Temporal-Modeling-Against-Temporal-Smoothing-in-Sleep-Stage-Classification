"""Cross-validation runner for the proposal's sleep-staging comparisons."""

from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .analysis import write_results
from .data import N_CLASSES, Recording, discover_recordings, load_recordings
from .models import ContextClassifier, EpochClassifier, FrozenRandomTransformer


class EpochDataset(Dataset):
    def __init__(self, recordings: list[Recording]) -> None:
        self.recordings = recordings
        self.examples = [
            (recording_index, epoch_index)
            for recording_index, recording in enumerate(recordings)
            for epoch_index in range(recording.n_epochs)
        ]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int):
        recording_index, epoch_index = self.examples[index]
        recording = self.recordings[recording_index]
        signal = np.asarray(recording.signal[epoch_index], dtype=np.float32).copy() / 100.0
        return torch.from_numpy(signal[None, :]), int(recording.labels[epoch_index])


class CenterWindowDataset(Dataset):
    """One centered context window per epoch; windows never cross removed epochs."""

    def __init__(
        self,
        recordings: list[Recording],
        features: dict[str, np.ndarray],
        context_length: int,
    ) -> None:
        self.recordings = recordings
        self.features = features
        self.radius = context_length // 2
        self.references = [
            (recording_index, start, stop, center)
            for recording_index, recording in enumerate(recordings)
            for start, stop in recording.segments
            for center in range(start, stop)
        ]

    def __len__(self) -> int:
        return len(self.references)

    def __getitem__(self, index: int):
        recording_index, start, stop, center = self.references[index]
        recording = self.recordings[recording_index]
        offsets = np.arange(-self.radius, self.radius + 1)
        indices = np.clip(center + offsets, start, stop - 1)
        window = np.asarray(self.features[recording.key][indices], dtype=np.float32).copy()
        return torch.from_numpy(window), int(recording.labels[center])


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but CUDA is not available.")
        if requested == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("--device mps was requested, but MPS is not available.")
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _loader(dataset: Dataset, batch_size: int, *, shuffle: bool, workers: int, device: torch.device):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )


def _begin_memory_measurement(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _peak_memory_mib(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return float(torch.cuda.max_memory_allocated(device) / (1024**2))


def train_epoch_cnn(
    recordings: list[Recording],
    *,
    epochs: int,
    batch_size: int,
    workers: int,
    learning_rate: float,
    device: torch.device,
    seed: int,
) -> tuple[EpochClassifier, float, float]:
    seed_everything(seed)
    model = EpochClassifier().to(device)
    dataset = EpochDataset(recordings)
    loader = _loader(dataset, batch_size, shuffle=True, workers=workers, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    _begin_memory_measurement(device)
    started = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total = 0
        for signal, labels in loader:
            signal = signal.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, dtype=torch.long, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(signal)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(labels)
            total += len(labels)
        print(f"    CNN epoch {epoch + 1}/{epochs}: loss={total_loss / max(total, 1):.4f}")
    elapsed = time.perf_counter() - started
    return model, elapsed, _peak_memory_mib(device)


def extract_features(
    model: EpochClassifier,
    recordings: list[Recording],
    *,
    output_dir: Path,
    batch_size: int,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], float]:
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_arrays: dict[str, np.ndarray] = {}
    probability_arrays: dict[str, np.ndarray] = {}
    model.eval()
    started = time.perf_counter()
    with torch.no_grad():
        for recording in recordings:
            feature_path = output_dir / f"{recording.key}.features.npy"
            probability_path = output_dir / f"{recording.key}.probabilities.npy"
            feature_store = np.lib.format.open_memmap(
                feature_path,
                mode="w+",
                dtype=np.float16,
                shape=(recording.n_epochs, model.encoder.feature_dim),
            )
            probability_store = np.lib.format.open_memmap(
                probability_path,
                mode="w+",
                dtype=np.float32,
                shape=(recording.n_epochs, N_CLASSES),
            )
            for start in range(0, recording.n_epochs, batch_size):
                stop = min(start + batch_size, recording.n_epochs)
                batch = np.asarray(recording.signal[start:stop], dtype=np.float32).copy() / 100.0
                signal = torch.from_numpy(batch[:, None, :]).to(
                    device, non_blocking=device.type == "cuda"
                )
                logits, features = model(signal)
                feature_store[start:stop] = features.cpu().numpy().astype(np.float16)
                probability_store[start:stop] = torch.softmax(logits, dim=-1).cpu().numpy()
            feature_store.flush()
            probability_store.flush()
            feature_arrays[recording.key] = np.load(feature_path, mmap_mode="r", allow_pickle=False)
            probability_arrays[recording.key] = np.load(
                probability_path, mmap_mode="r", allow_pickle=False
            )
    return feature_arrays, probability_arrays, time.perf_counter() - started


def train_context_model(
    recordings: list[Recording],
    features: dict[str, np.ndarray],
    *,
    kind: str,
    context_length: int,
    epochs: int,
    batch_size: int,
    workers: int,
    learning_rate: float,
    device: torch.device,
    seed: int,
) -> tuple[ContextClassifier, float, float]:
    seed_everything(seed)
    feature_dim = next(iter(features.values())).shape[1]
    model = ContextClassifier(feature_dim, kind).to(device)
    dataset = CenterWindowDataset(recordings, features, context_length)
    loader = _loader(dataset, batch_size, shuffle=True, workers=workers, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    _begin_memory_measurement(device)
    started = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total = 0
        for windows, labels in loader:
            windows = windows.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, dtype=torch.long, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            logits = model(windows)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(labels)
            total += len(labels)
        print(
            f"    {kind} L={context_length} epoch {epoch + 1}/{epochs}: "
            f"loss={total_loss / max(total, 1):.4f}"
        )
    elapsed = time.perf_counter() - started
    return model, elapsed, _peak_memory_mib(device)


def predict_context_model(
    model: torch.nn.Module,
    recording: Recording,
    features: np.ndarray,
    *,
    context_length: int,
    batch_size: int,
    device: torch.device,
    classifier: Optional[nn.Module] = None,
) -> np.ndarray:
    model.eval()
    if classifier is not None:
        classifier.eval()
    probabilities = np.zeros((recording.n_epochs, N_CLASSES), dtype=np.float32)
    radius = context_length // 2
    offsets = np.arange(-radius, radius + 1)
    with torch.no_grad():
        for start, stop in recording.segments:
            centers = np.arange(start, stop)
            for batch_start in range(0, len(centers), batch_size):
                selected_centers = centers[batch_start : batch_start + batch_size]
                context_indices = np.clip(
                    selected_centers[:, None] + offsets[None, :], start, stop - 1
                )
                batch = np.asarray(features[context_indices], dtype=np.float32).copy()
                tensor = torch.from_numpy(batch).to(device)
                if classifier is None:
                    logits = model(tensor)
                else:
                    transformed = model(tensor)
                    logits = classifier(transformed)
                batch_probabilities = torch.softmax(logits, dim=-1).cpu().numpy()
                probabilities[selected_centers] = batch_probabilities
    return probabilities


def predict_epoch_cnn(
    probabilities: dict[str, np.ndarray], recording: Recording
) -> np.ndarray:
    return np.asarray(probabilities[recording.key], dtype=np.float32)


def majority_vote(labels: np.ndarray, recordings: list[Recording], window: int) -> dict[str, np.ndarray]:
    output = {}
    radius = window // 2
    for recording in recordings:
        base = labels[recording.key]
        smoothed = np.empty_like(base)
        for start, stop in recording.segments:
            segment = base[start:stop]
            for local_index, center_label in enumerate(segment):
                left = max(0, local_index - radius)
                right = min(len(segment), local_index + radius + 1)
                counts = np.bincount(segment[left:right], minlength=N_CLASSES)
                tied = np.flatnonzero(counts == counts.max())
                smoothed[start + local_index] = (
                    center_label if center_label in tied else int(tied[0])
                )
        output[recording.key] = smoothed
    return output


def estimate_hmm(
    recordings: list[Recording], smoothing_alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    class_counts = np.full(N_CLASSES, smoothing_alpha, dtype=np.float64)
    transition_counts = np.full((N_CLASSES, N_CLASSES), smoothing_alpha, dtype=np.float64)
    for recording in recordings:
        labels = np.asarray(recording.labels)
        class_counts += np.bincount(labels, minlength=N_CLASSES)
        for start, stop in recording.segments:
            if stop - start > 1:
                np.add.at(
                    transition_counts,
                    (labels[start : stop - 1], labels[start + 1 : stop]),
                    1.0,
                )
    priors = class_counts / class_counts.sum()
    transition = transition_counts / transition_counts.sum(axis=1, keepdims=True)
    return priors.astype(np.float64), transition.astype(np.float64)


def viterbi_decode(
    probabilities: np.ndarray,
    priors: np.ndarray,
    transition: np.ndarray,
    recordings: list[Recording],
) -> dict[str, np.ndarray]:
    log_transition = np.log(np.maximum(transition, 1e-300))
    log_initial = np.log(np.maximum(priors, 1e-300))
    decoded: dict[str, np.ndarray] = {}
    for recording in recordings:
        output = np.zeros(recording.n_epochs, dtype=np.int64)
        emissions = np.maximum(probabilities[recording.key], 1e-12) / np.maximum(priors, 1e-12)
        emissions /= emissions.sum(axis=1, keepdims=True)
        log_emissions = np.log(np.maximum(emissions, 1e-300))
        for start, stop in recording.segments:
            segment_emissions = log_emissions[start:stop]
            scores = log_initial + segment_emissions[0]
            backpointers = np.zeros((stop - start, N_CLASSES), dtype=np.int8)
            for step in range(1, stop - start):
                candidates = scores[:, None] + log_transition
                backpointers[step] = candidates.argmax(axis=0)
                scores = candidates.max(axis=0) + segment_emissions[step]
            state = int(scores.argmax())
            output[stop - 1] = state
            for step in range(stop - start - 1, 0, -1):
                state = int(backpointers[step, state])
                output[start + step - 1] = state
        decoded[recording.key] = output
    return decoded


def _save_fold_predictions(
    path: Path,
    recordings: list[Recording],
    method_names: list[str],
    predictions: dict[str, dict[str, np.ndarray]],
) -> None:
    truth_parts = [np.asarray(recording.labels) for recording in recordings]
    prediction_parts = [
        np.stack([predictions[method][recording.key] for method in method_names], axis=1)
        for recording in recordings
    ]
    offsets = np.cumsum([0, *[len(values) for values in truth_parts]], dtype=np.int64)
    np.savez_compressed(
        path,
        true=np.concatenate(truth_parts).astype(np.int8),
        predicted=np.concatenate(prediction_parts, axis=0).astype(np.int8),
        methods=np.asarray(method_names),
        recording_keys=np.asarray([recording.key for recording in recordings]),
        offsets=offsets,
    )


def run_experiment(args) -> None:
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_root = output_dir / "cache"
    pairs = discover_recordings(
        args.data_dir,
        download=args.download,
        subjects=args.subjects,
    )
    recordings = load_recordings(
        pairs,
        cache_dir=cache_root / "preprocessed",
        channel=args.channel,
        sampling_rate=args.sampling_rate,
        wake_trim_minutes=args.wake_trim_minutes,
    )
    if not any(recording.age is not None for recording in recordings):
        print("Age metadata was unavailable; age-group metrics will be empty.")

    subjects = sorted({recording.subject for recording in recordings})
    if args.folds < 2 or args.folds > len(subjects):
        raise ValueError(f"--folds must be between 2 and the {len(subjects)} available subjects.")
    split_rng = np.random.default_rng(args.seed)
    shuffled_subjects = np.asarray(subjects, dtype=object)
    split_rng.shuffle(shuffled_subjects)
    fold_subjects = [list(chunk) for chunk in np.array_split(shuffled_subjects, args.folds)]
    fold_of_subject = {
        subject: fold_index + 1
        for fold_index, subject_group in enumerate(fold_subjects)
        for subject in subject_group
    }
    fold_rows = []
    for subject in subjects:
        age = next(recording.age for recording in recordings if recording.subject == subject)
        fold_rows.append({"subject": subject, "age": age, "fold": fold_of_subject[subject]})
    with (output_dir / "fold_assignments.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("subject", "age", "fold"))
        writer.writeheader()
        writer.writerows(fold_rows)

    device = select_device(args.device)
    model_names = [f"bilstm_L{length}" for length in args.context_lengths]
    model_names += [f"transformer_L{length}" for length in args.context_lengths]
    method_names = ["epoch_cnn"]
    method_names += [f"majority_{window}" for window in args.majority_windows]
    method_names += ["hmm_smoothing"]
    if not args.skip_random_transformer:
        method_names += ["random_transformer_L11"]
    for name in model_names:
        method_names.extend((name, f"{name}_hmm"))
    predictions: dict[str, dict[str, np.ndarray]] = {method: {} for method in method_names}
    resource_rows = []

    package_versions = {"python": __import__("platform").python_version(), "torch": torch.__version__}
    try:
        import mne

        package_versions["mne"] = mne.__version__
    except ImportError:
        package_versions["mne"] = "unavailable"
    config = {
        **vars(args),
        "device_selected": str(device),
        "package_versions": package_versions,
        "method_names": method_names,
        "age_group_rule": "dataset age tertiles; thresholds are computed over unique subjects",
        "signal_scaling": "MNE returns microvolts; model input is divided by 100",
        "hmm_emissions": "epoch softmax divided by training-fold class priors, then normalized",
        "hmm_transition_smoothing_alpha": args.hmm_alpha,
        "context_boundary_padding": "repeat the first/last epoch within each contiguous segment",
        "transition_distance": "distance to the first epoch carrying the new stage label",
    }
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2, default=str)

    print(f"Subjects: {len(subjects)}; recordings: {len(recordings)}; folds: {args.folds}")
    print(f"Device: {device}; output: {output_dir}")
    for fold_index, test_subjects in enumerate(fold_subjects, start=1):
        test_set = set(test_subjects)
        train_recordings = [recording for recording in recordings if recording.subject not in test_set]
        test_recordings = [recording for recording in recordings if recording.subject in test_set]
        print(
            f"\nFold {fold_index}/{args.folds}: "
            f"{len({r.subject for r in train_recordings})} train subjects, "
            f"{len(test_set)} test subjects"
        )
        fold_dir = output_dir / "folds" / f"fold_{fold_index:02d}"
        checkpoint_dir = output_dir / "checkpoints" / f"fold_{fold_index:02d}"
        feature_dir = cache_root / "features" / f"fold_{fold_index:02d}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        baseline, train_seconds, peak_mib = train_epoch_cnn(
            train_recordings,
            epochs=args.baseline_epochs,
            batch_size=args.batch_size,
            workers=args.workers,
            learning_rate=args.learning_rate,
            device=device,
            seed=args.seed + fold_index,
        )
        torch.save(baseline.state_dict(), checkpoint_dir / "epoch_cnn.pt")
        resource_rows.append(
            {
                "fold": fold_index,
                "model": "epoch_cnn",
                "training_seconds": train_seconds,
                "feature_extraction_seconds": np.nan,
                "peak_cuda_memory_mib": peak_mib,
            }
        )
        features, probabilities, feature_seconds = extract_features(
            baseline,
            recordings,
            output_dir=feature_dir,
            batch_size=args.batch_size,
            device=device,
        )
        resource_rows[-1]["feature_extraction_seconds"] = feature_seconds

        baseline_labels = {
            recording.key: np.argmax(probabilities[recording.key], axis=1).astype(np.int64)
            for recording in test_recordings
        }
        for recording in test_recordings:
            predictions["epoch_cnn"][recording.key] = baseline_labels[recording.key]

        for window in args.majority_windows:
            name = f"majority_{window}"
            smoothed = majority_vote(baseline_labels, test_recordings, window)
            predictions[name].update(smoothed)

        priors, transition = estimate_hmm(train_recordings, args.hmm_alpha)
        hmm_baseline = viterbi_decode(probabilities, priors, transition, test_recordings)
        predictions["hmm_smoothing"].update(hmm_baseline)

        if not args.skip_random_transformer:
            seed_everything(args.seed + 1000 + fold_index)
            random_model = FrozenRandomTransformer(baseline.encoder.feature_dim, args.seed + fold_index).to(device)
            random_probabilities = {}
            for recording in test_recordings:
                random_probabilities[recording.key] = predict_context_model(
                    random_model,
                    recording,
                    features[recording.key],
                    context_length=11,
                    batch_size=args.context_batch_size,
                    device=device,
                    classifier=baseline.classifier,
                )
            random_name = "random_transformer_L11"
            predictions[random_name].update(
                {
                    recording.key: np.argmax(random_probabilities[recording.key], axis=1)
                    for recording in test_recordings
                }
            )
            del random_probabilities, random_model

        del baseline
        if device.type == "cuda":
            torch.cuda.empty_cache()

        for kind in ("bilstm", "transformer"):
            for length in args.context_lengths:
                name = f"{kind}_L{length}"
                print(f"  Training {name}")
                context_model, context_seconds, context_peak_mib = train_context_model(
                    train_recordings,
                    features,
                    kind=kind,
                    context_length=length,
                    epochs=args.context_epochs,
                    batch_size=args.context_batch_size,
                    workers=args.workers,
                    learning_rate=args.context_learning_rate,
                    device=device,
                    seed=args.seed + fold_index * 100 + length + (0 if kind == "bilstm" else 5000),
                )
                torch.save(context_model.state_dict(), checkpoint_dir / f"{name}.pt")
                resource_rows.append(
                    {
                        "fold": fold_index,
                        "model": name,
                        "training_seconds": context_seconds,
                        "feature_extraction_seconds": 0.0,
                        "peak_cuda_memory_mib": context_peak_mib,
                    }
                )

                context_probabilities = {}
                for recording in test_recordings:
                    context_probabilities[recording.key] = predict_context_model(
                        context_model,
                        recording,
                        features[recording.key],
                        context_length=length,
                        batch_size=args.context_batch_size,
                        device=device,
                    )
                predictions[name].update(
                    {
                        recording.key: np.argmax(context_probabilities[recording.key], axis=1)
                        for recording in test_recordings
                    }
                )
                hmm_name = f"{name}_hmm"
                predictions[hmm_name].update(
                    viterbi_decode(context_probabilities, priors, transition, test_recordings)
                )
                del context_model, context_probabilities

        fold_method_predictions = {
            method: {recording.key: predictions[method][recording.key] for recording in test_recordings}
            for method in method_names
        }
        _save_fold_predictions(
            fold_dir / "predictions.npz", test_recordings, method_names, fold_method_predictions
        )
        with (fold_dir / "test_subjects.json").open("w", encoding="utf-8") as stream:
            json.dump(sorted(test_subjects), stream, indent=2)
        del features, probabilities
        if device.type == "cuda":
            torch.cuda.empty_cache()

    with (output_dir / "resource_usage.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ("fold", "model", "training_seconds", "feature_extraction_seconds", "peak_cuda_memory_mib")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(resource_rows)

    missing = [
        (method, recording.key)
        for method in method_names
        for recording in recordings
        if recording.key not in predictions[method]
    ]
    if missing:
        raise RuntimeError(f"Cross-validation left predictions missing; first entries: {missing[:5]}")

    write_results(
        output_dir,
        recordings,
        predictions,
        fold_of_subject,
        make_plots=not args.no_plots,
    )
    print(f"\nExperiment complete. Results saved under {output_dir}")

