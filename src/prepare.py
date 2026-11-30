"""Build one compact array bundle from the 153 Sleep-EDF cassette recordings.

Reuses the repo's EDF parsing (`sleep_stage_experiment.data`), then re-derives labels with a
second, independent annotation parser and aborts on any mismatch.
Output: outputs/prep/{signal.npy,labels.npy,orig_idx.npy,rec_id.npy,segment_id.npy,meta.json}
"""
from __future__ import annotations
import json, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=RuntimeWarning)
from sleep_stage_experiment.data import discover_recordings, load_recordings  # noqa: E402

STAGE = {"Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2,
         "Sleep stage 3": 3, "Sleep stage 4": 3, "Sleep stage R": 4}


def independent_labels(hyp_path, n_total):
    import mne
    a = mne.read_annotations(hyp_path)
    lab = np.full(n_total, -1)
    for on, du, de in zip(a.onset, a.duration, a.description):
        assert abs(on / 30 - round(on / 30)) < 1e-6, (hyp_path, on)
        s, e = round(on / 30), round(on / 30) + round(du / 30)
        lab[s:min(e, n_total)] = STAGE.get(str(de), -1)
    return lab


def one(pair):
    r = load_recordings([pair], cache_dir=ROOT / "outputs/prep/cache")[0]
    lab = independent_labels(r.hypnogram_path, int(r.original_epoch_indices.max()) + 1)
    assert np.array_equal(lab[r.original_epoch_indices], r.labels), f"label mismatch {r.key}"
    assert np.isfinite(np.asarray(r.signal)).all() and r.signal.shape[1] == 3000
    return dict(key=r.key, subject=r.subject, age=r.age, n=r.n_epochs, segments=r.segments), \
        np.asarray(r.signal, np.float32), np.asarray(r.labels, np.int8), np.asarray(r.original_epoch_indices)


def main():
    out = ROOT / "outputs/prep"; out.mkdir(parents=True, exist_ok=True)
    pairs = discover_recordings(ROOT / "data/sleep-edf")
    assert len(pairs) == 153 and len({p[2] for p in pairs}) == 78
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(one, pairs))
    meta = [r[0] for r in res]
    seg_id, sid = [], 0
    for m in meta:
        for a, b in m["segments"]:
            seg_id.append(np.full(b - a, sid, np.int32)); sid += 1
    np.save(out / "signal.npy", np.concatenate([r[1] for r in res]))
    np.save(out / "labels.npy", np.concatenate([r[2] for r in res]))
    np.save(out / "orig_idx.npy", np.concatenate([r[3] for r in res]))
    np.save(out / "rec_id.npy", np.concatenate([np.full(m["n"], i, np.int16) for i, m in enumerate(meta)]))
    np.save(out / "segment_id.npy", np.concatenate(seg_id))
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    y = np.concatenate([r[2] for r in res])
    print("recordings", len(meta), "subjects", len({m['subject'] for m in meta}), "epochs", len(y),
          "class counts W/N1/N2/N3/REM", np.bincount(y), "segments", sid)


if __name__ == "__main__":
    main()
