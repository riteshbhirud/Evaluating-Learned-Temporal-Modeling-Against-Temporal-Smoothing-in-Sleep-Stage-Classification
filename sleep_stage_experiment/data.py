"""Sleep-EDF loading, preprocessing, and disk-backed cache."""

from __future__ import annotations

import csv
import hashlib
import importlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


EPOCH_SECONDS = 30
STAGE_NAMES = ("W", "N1", "N2", "N3", "REM")
N_CLASSES = len(STAGE_NAMES)


@dataclass
class Recording:
    key: str
    subject: str
    age: Optional[int]
    psg_path: Path
    hypnogram_path: Path
    signal: np.ndarray
    labels: np.ndarray
    original_epoch_indices: np.ndarray

    @property
    def n_epochs(self) -> int:
        return int(self.labels.shape[0])

    @property
    def segments(self) -> list[tuple[int, int]]:
        """Half-open ranges that do not cross removed movement/unscored epochs."""
        if self.n_epochs == 0:
            return []
        breaks = np.flatnonzero(np.diff(self.original_epoch_indices) > 1) + 1
        edges = np.concatenate(([0], breaks, [self.n_epochs]))
        return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]


def _physionet_key(path: Path) -> tuple[str, str]:
    match = re.search(r"SC4(?P<subject>\d{2})(?P<night>\d)", path.name, flags=re.I)
    if not match:
        raise ValueError(
            f"Cannot identify a Sleep-EDF subject/night from {path.name!r}. "
            "Expected a Sleep-EDF sleep-cassette name such as SC4001E0-PSG.edf."
        )
    subject = f"SC4{match.group('subject')}"
    return subject, f"SC4{match.group('subject')}{match.group('night')}"


def _load_age_lookup() -> dict[str, int]:
    """Read the age table shipped with MNE's Sleep-EDF fetcher, if available."""
    try:
        age_module = importlib.import_module("mne.datasets.sleep_physionet.age")
        csv_path = Path(age_module.__file__).with_name("age_records.csv")
        if not csv_path.is_file():
            utils = importlib.import_module("mne.datasets.sleep_physionet._utils")
            csv_path = Path(utils.AGE_SLEEP_RECORDS)
        with csv_path.open(newline="", encoding="utf-8") as stream:
            return {
                f"SC4{int(row['subject']):02d}": int(float(row["age"]))
                for row in csv.DictReader(stream)
                if row.get("subject") and row.get("age")
            }
    except (ImportError, AttributeError, OSError, KeyError, ValueError):
        return {}


def discover_recordings(
    data_dir: Path,
    *,
    download: bool = False,
    subjects: Optional[list[int]] = None,
) -> list[tuple[Path, Path, str, str, Optional[int]]]:
    """Find paired PSG/hypnogram files, optionally downloading via MNE."""
    data_dir = data_dir.expanduser().resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    age_lookup = _load_age_lookup()

    if download:
        try:
            from mne.datasets.sleep_physionet.age import fetch_data
        except ImportError as exc:
            raise RuntimeError(
                "Downloading Sleep-EDF requires MNE. Install the project dependencies first."
            ) from exc
        selected_subjects = subjects or [
            value for value in range(83) if value not in {39, 68, 69, 78, 79}
        ]
        fetched = fetch_data(
            subjects=selected_subjects,
            recording=[1, 2],
            path=str(data_dir),
            on_missing="ignore",
            verbose=True,
        )
        pairs: list[tuple[Path, Path, str, str, Optional[int]]] = []
        for psg_value, hyp_value in fetched:
            psg_path, hyp_path = Path(psg_value), Path(hyp_value)
            subject, key = _physionet_key(psg_path)
            pairs.append((psg_path, hyp_path, subject, key, age_lookup.get(subject)))
        if not pairs:
            raise FileNotFoundError(
                f"MNE did not return any Sleep-EDF recordings under {data_dir}."
            )
        return sorted(pairs, key=lambda row: (row[2], row[3]))

    psg_files = sorted(data_dir.rglob("*-PSG.edf"))
    hyp_files = sorted(data_dir.rglob("*-Hypnogram.edf"))
    hyp_by_key: dict[str, list[Path]] = {}
    for hyp_path in hyp_files:
        _, key = _physionet_key(hyp_path)
        hyp_by_key.setdefault(key, []).append(hyp_path)

    selected = set(subjects) if subjects is not None else None
    pairs = []
    for psg_path in psg_files:
        subject, key = _physionet_key(psg_path)
        if selected is not None and int(subject[-2:]) not in selected:
            continue
        candidates = hyp_by_key.get(key, [])
        if len(candidates) != 1:
            raise FileNotFoundError(
                f"Expected one hypnogram for {psg_path.name}, found {len(candidates)}. "
                "Place the matching *-Hypnogram.edf file under --data-dir."
            )
        pairs.append((psg_path, candidates[0], subject, key, age_lookup.get(subject)))

    if not pairs:
        hint = " Use --download to fetch the Sleep-EDF sleep-cassette subset." if not download else ""
        raise FileNotFoundError(
            f"No paired Sleep-EDF PSG/hypnogram files found under {data_dir}.{hint}"
        )
    return pairs


def _cache_fingerprint(
    psg_path: Path,
    hyp_path: Path,
    channel: str,
    sampling_rate: int,
    wake_trim_minutes: int,
) -> str:
    signature = {
        "preprocess_cache_version": 1,
        "psg_size": psg_path.stat().st_size,
        "psg_mtime_ns": psg_path.stat().st_mtime_ns,
        "hyp_size": hyp_path.stat().st_size,
        "hyp_mtime_ns": hyp_path.stat().st_mtime_ns,
        "channel": channel,
        "sampling_rate": sampling_rate,
        "wake_trim_minutes": wake_trim_minutes,
    }
    return hashlib.sha1(json.dumps(signature, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def _annotation_stage(description: str) -> Optional[int]:
    normalized = " ".join(description.strip().lower().split())
    mapping = {
        "sleep stage w": 0,
        "sleep stage 1": 1,
        "sleep stage 2": 2,
        "sleep stage 3": 3,
        "sleep stage 4": 3,
        "sleep stage r": 4,
    }
    return mapping.get(normalized)


def _preprocess_recording(
    psg_path: Path,
    hyp_path: Path,
    *,
    channel: str,
    sampling_rate: int,
    wake_trim_minutes: int,
    signal_cache: Path,
    labels_cache: Path,
    indices_cache: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        import mne
    except ImportError as exc:
        raise RuntimeError("Reading EDF recordings requires MNE. Install requirements.txt.") from exc

    raw = mne.io.read_raw_edf(psg_path, preload=True, verbose="ERROR")
    annotations = mne.read_annotations(hyp_path)
    raw.set_annotations(annotations)

    exact = [name for name in raw.ch_names if name.casefold() == channel.casefold()]
    if not exact:
        raise ValueError(
            f"Channel {channel!r} was not found in {psg_path.name}. "
            f"Available channels: {raw.ch_names}"
        )
    selected_channel = exact[0]
    raw.pick([selected_channel])
    if int(round(raw.info["sfreq"])) != sampling_rate:
        raw.resample(sfreq=sampling_rate, npad="auto", verbose="ERROR")

    data_uv = raw.get_data(picks=[selected_channel], units="uV", verbose="ERROR")[0]
    samples_per_epoch = sampling_rate * EPOCH_SECONDS
    n_signal_epochs = data_uv.size // samples_per_epoch
    if n_signal_epochs == 0:
        raise ValueError(f"{psg_path.name} is shorter than one {EPOCH_SECONDS}-second epoch.")

    descriptions = list(raw.annotations.description)
    durations = np.asarray(raw.annotations.duration, dtype=np.float64)
    if not descriptions or durations.size != len(descriptions):
        raise ValueError(f"No usable stage annotations were found for {psg_path.name}.")

    # Let MNE align EDF+ annotations to the raw sample clock, then map each
    # stage interval to the 30-second epoch grid.
    event_codes = {description: index + 1 for index, description in enumerate(dict.fromkeys(descriptions))}
    events, _ = mne.events_from_annotations(
        raw,
        event_id=event_codes,
        regexp=None,
        use_rounding=True,
        verbose="ERROR",
    )
    if len(events) != len(descriptions):
        raise ValueError(
            f"MNE aligned {len(events)} annotations but {len(descriptions)} were present "
            f"for {psg_path.name}; refusing to guess their alignment."
        )

    labels_full = np.full(n_signal_epochs, -1, dtype=np.int8)
    code_to_description = {code: text for text, code in event_codes.items()}
    for event, duration, description in zip(events, durations, descriptions):
        stage = _annotation_stage(code_to_description[int(event[2])])
        start_sample = int(event[0] - raw.first_samp)
        start_seconds = start_sample / float(raw.info["sfreq"])
        start_epoch = int(round(start_seconds / EPOCH_SECONDS))
        n_annotated_epochs = int(round(float(duration) / EPOCH_SECONDS))
        if n_annotated_epochs <= 0:
            continue
        start_epoch = max(0, start_epoch)
        end_epoch = min(n_signal_epochs, start_epoch + n_annotated_epochs)
        if end_epoch <= start_epoch:
            continue
        labels_full[start_epoch:end_epoch] = -1 if stage is None else stage

    sleep_epochs = np.flatnonzero(np.isin(labels_full, (1, 2, 3, 4)))
    if sleep_epochs.size == 0:
        raise ValueError(f"No scored sleep stages were found in {hyp_path.name}.")
    wake_padding = wake_trim_minutes * 60 // EPOCH_SECONDS
    trim_start = max(0, int(sleep_epochs[0]) - wake_padding)
    trim_stop = min(n_signal_epochs, int(sleep_epochs[-1]) + wake_padding + 1)
    selected_indices = np.arange(trim_start, trim_stop, dtype=np.int32)
    selected_labels = labels_full[trim_start:trim_stop]
    valid = selected_labels >= 0  # removes movement, unknown, and unscored epochs
    original_indices = selected_indices[valid]
    labels = selected_labels[valid].astype(np.int64, copy=False)
    epochs = data_uv[: n_signal_epochs * samples_per_epoch].reshape(
        n_signal_epochs, samples_per_epoch
    )
    signal = np.asarray(epochs[original_indices], dtype=np.float32)
    if signal.shape[0] == 0:
        raise ValueError(f"No valid scored epochs remain after preprocessing {psg_path.name}.")

    np.save(signal_cache, signal, allow_pickle=False)
    np.save(labels_cache, labels, allow_pickle=False)
    np.save(indices_cache, original_indices, allow_pickle=False)
    return signal, labels, original_indices


def load_recordings(
    pairs: list[tuple[Path, Path, str, str, Optional[int]]],
    *,
    cache_dir: Path,
    channel: str = "EEG Fpz-Cz",
    sampling_rate: int = 100,
    wake_trim_minutes: int = 30,
) -> list[Recording]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    recordings = []
    for psg_path, hyp_path, subject, key, age in pairs:
        fingerprint = _cache_fingerprint(
            psg_path, hyp_path, channel, sampling_rate, wake_trim_minutes
        )
        cache_stem = f"{psg_path.stem}_{fingerprint}"
        signal_cache = cache_dir / f"{cache_stem}.signal.npy"
        labels_cache = cache_dir / f"{cache_stem}.labels.npy"
        indices_cache = cache_dir / f"{cache_stem}.indices.npy"
        meta_cache = cache_dir / f"{cache_stem}.json"
        valid_cache = all(
            path.is_file() for path in (signal_cache, labels_cache, indices_cache, meta_cache)
        )
        if valid_cache:
            with meta_cache.open(encoding="utf-8") as stream:
                metadata = json.load(stream)
            valid_cache = metadata.get("fingerprint") == fingerprint

        if not valid_cache:
            signal, labels, indices = _preprocess_recording(
                psg_path,
                hyp_path,
                channel=channel,
                sampling_rate=sampling_rate,
                wake_trim_minutes=wake_trim_minutes,
                signal_cache=signal_cache,
                labels_cache=labels_cache,
                indices_cache=indices_cache,
            )
            with meta_cache.open("w", encoding="utf-8") as stream:
                json.dump(
                    {
                        "fingerprint": fingerprint,
                        "key": key,
                        "subject": subject,
                        "age": age,
                        "n_epochs": int(labels.shape[0]),
                        "channel": channel,
                        "sampling_rate": sampling_rate,
                        "wake_trim_minutes": wake_trim_minutes,
                    },
                    stream,
                    indent=2,
                )
        else:
            signal = np.load(signal_cache, mmap_mode="r", allow_pickle=False)
            labels = np.load(labels_cache, mmap_mode="r", allow_pickle=False)
            indices = np.load(indices_cache, mmap_mode="r", allow_pickle=False)

        recordings.append(
            Recording(
                key=key,
                subject=subject,
                age=age,
                psg_path=psg_path,
                hypnogram_path=hyp_path,
                signal=signal,
                labels=labels,
                original_epoch_indices=indices,
            )
        )
        print(
            f"Prepared {key}: {len(labels)} scored epochs in "
            f"{len(recordings[-1].segments)} contiguous segment(s)"
            + (f", age {age}" if age is not None else "")
        )
    return recordings

