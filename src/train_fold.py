"""Train one fold: epoch CNN (frozen afterwards) + every learned-context head. Resumable.

main     : CNN and heads share the 63 training subjects (the proposal's protocol).
disjoint : CNN on half of the training subjects, heads on the other half (no in-sample features).
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import *
from sleep_stage_experiment.models import EpochClassifier, ContextClassifier, PositionalEncoding

DEV = "cuda"


def mf1(y, p):
    cm = torch.bincount(y * C + p, minlength=C * C).reshape(C, C).float()
    tp = cm.diag(); f = 2 * tp / (cm.sum(0) + cm.sum(1)).clamp(min=1)
    return f.mean().item()


def seed_all(s):
    np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


class RandomTransformer(nn.Module):
    """Frozen, untrained Transformer layer (8 heads, no positional encoding) at the encoder's native width;
    only the linear read-out is trained (cf. Liu et al. 2026, frozen sequence encoder)."""
    def __init__(self, d):
        super().__init__()
        self.enc = nn.TransformerEncoderLayer(d, 8, dim_feedforward=d, dropout=0.0, activation="gelu",
                                              batch_first=True, norm_first=True)
        for p in self.enc.parameters():
            if p.dim() > 1: nn.init.xavier_uniform_(p)
            p.requires_grad_(False)
        self.out = nn.Linear(d, C)

    def forward(self, x):
        with torch.no_grad():
            h = self.enc(x)
        return self.out(F.layer_norm(h[:, h.shape[1] // 2], h.shape[-1:]))


class Head(nn.Module):
    def __init__(self, d, kind):
        super().__init__(); self.drop = nn.Dropout(0.3); self.m = ContextClassifier(d, kind)

    def forward(self, x):
        return self.m(self.drop(x))


@torch.no_grad()
def cnn_infer(model, sig, idx, bs=512):
    model.eval(); lo, fe = [], []
    for i in range(0, len(idx), bs):
        l, f = model(sig[idx[i:i + bs]][:, None] / 100.0); lo.append(l.float()); fe.append(f.half())
    return torch.cat(lo), torch.cat(fe)


def fit(model, forward, y, tr, va, *, lr, wd, bs, epochs, patience, seed, name, adamw=True, log=None):
    """Generic early-stopped training on validation macro-F1. `forward(model, idx)->logits`."""
    seed_all(seed)
    ps = [p for p in model.parameters() if p.requires_grad]
    opt = (torch.optim.AdamW if adamw else torch.optim.Adam)(ps, lr=lr, weight_decay=wd)
    best, best_state, bad, hist, t0 = -1, None, 0, [], time.time()
    gen = torch.Generator(device=DEV).manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    for ep in range(epochs):
        model.train(); tot = 0.0
        perm = tr[torch.randperm(len(tr), device=DEV, generator=gen)]
        for i in range(0, len(perm) - bs + 1, bs):
            b = perm[i:i + bs]
            loss = F.cross_entropy(forward(model, b), y[b]); opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(ps, 5.0); opt.step(); tot += loss.detach()
        model.eval()
        with torch.no_grad():
            pr = torch.cat([forward(model, va[i:i + 1024]).argmax(-1) for i in range(0, len(va), 1024)])
        v = mf1(y[va], pr); hist.append((float(tot) / (len(perm) // bs), v))
        if v > best:
            best, bad = v, 0; best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
        if name == "cnn": print(f"  cnn ep{ep+1} loss={hist[-1][0]:.4f} val_mf1={v:.4f} {time.time()-t0:.0f}s", flush=True)
        if bad >= patience: break
    model.load_state_dict(best_state)
    info = dict(name=name, epochs=len(hist), best_epoch=int(np.argmax([h[1] for h in hist])) + 1, best_val_mf1=best,
                seconds=time.time() - t0, peak_mib=torch.cuda.max_memory_allocated() / 2**20, history=hist)
    print(f"  {name}: val_mf1={best:.4f} ep={info['best_epoch']}/{info['epochs']} {info['seconds']:.0f}s {info['peak_mib']:.0f}MiB", flush=True)
    return model, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True); ap.add_argument("--protocol", default="main", choices=["main", "disjoint"])
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--lengths", type=int, nargs="+", default=[1, 3, 5, 11, 21])
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out or ROOT / f"outputs/runs/{a.protocol}") / f"fold_{a.fold:02d}"; out.mkdir(parents=True, exist_ok=True)
    print("GPU", torch.cuda.get_device_name(0), "host", os.uname().nodename, flush=True)
    d = load_bundle(); sp = splits(d["subjects"])[a.fold]
    ct = sp["train"]; cnn_s, head_s = (ct, ct) if a.protocol == "main" else (ct[:len(ct) // 2], ct[len(ct) // 2:])
    if a.smoke: cnn_s, head_s = cnn_s[:12], head_s[:12]
    assert not (set(sp["test"]) & (set(sp["val"]) | set(ct))) and not set(sp["val"]) & set(ct)
    where = lambda s: np.flatnonzero(np.isin(d["subj_id"], s))
    t = lambda x: torch.as_tensor(np.asarray(x), device=DEV)
    ic, ih, iv, it = (t(where(s)) for s in (cnn_s, head_s, sp["val"], sp["test"]))
    json.dump({k: [d["subjects"][i] for i in v] for k, v in
               dict(cnn_train=cnn_s, head_train=head_s, val=sp["val"], test=sp["test"], all_train=ct).items()},
              open(out / "subjects.json", "w"))
    y = t(d["labels"]); sig = torch.empty(d["signal"].shape, device=DEV)
    for i in range(0, len(sig), 8192): sig[i:i + 8192] = torch.from_numpy(np.array(d["signal"][i:i + 8192])).to(DEV)
    print("epochs cnn/head/val/test", len(ic), len(ih), len(iv), len(it), flush=True)

    ck = out / "cnn.pt"; net = EpochClassifier().to(DEV); infos = {}
    if ck.exists():
        net.load_state_dict(torch.load(ck, map_location=DEV)); infos["cnn"] = json.load(open(out / "cnn_info.json"))
    else:
        seed_all(1000 + a.fold); net = EpochClassifier().to(DEV)
        net, info = fit(net, lambda m, b: m(sig[b][:, None] / 100.0)[0], y, ic, iv, lr=1e-4, wd=0.0, bs=128,
                        epochs=3 if a.smoke else 80, patience=10, seed=1000 + a.fold, name="cnn", adamw=False)
        torch.save(net.state_dict(), ck); json.dump(info, open(out / "cnn_info.json", "w"))
    allidx = torch.arange(len(y), device=DEV)
    logits, feats = cnn_infer(net, sig, allidx); del sig; torch.cuda.empty_cache()
    logp = F.log_softmax(logits, -1)
    np.savez(out / "cnn_logp.npz", val=logp[iv].cpu().numpy(), test=logp[it].cpu().numpy(),
             val_idx=iv.cpu().numpy(), test_idx=it.cpu().numpy())
    print(f"  cnn test mf1 {mf1(y[it], logp[it].argmax(-1)):.4f}; train(in-sample) acc {(logp[ic].argmax(-1)==y[ic]).float().mean():.4f} "
          f"test acc {(logp[it].argmax(-1)==y[it]).float().mean():.4f}", flush=True)

    win = t(window_index(d["segment_id"]))
    jobs = [(k, inp, L, s) for s in range(a.seeds) for L in a.lengths
            for k, inp in (("bilstm", "feat"), ("transformer", "feat"), ("bilstm", "soft"), ("transformer", "soft"), ("random", "feat"))]
    for kind, inp, L, s in jobs:
        name = f"{kind}_{inp}_L{L}_s{s}"; f = out / f"{name}.npz"
        if f.exists(): continue
        src = feats if inp == "feat" else logp
        r = L // 2; w = win[:, MAX_L // 2 - r: MAX_L // 2 + r + 1]
        fwd = lambda m, b: m(src[w[b]].float())
        seed = 10000 + 100 * a.fold + 10 * s + {"bilstm": 0, "transformer": 1, "random": 2}[kind]
        seed_all(seed); dim = src.shape[1]
        m = (RandomTransformer(dim) if kind == "random" else Head(dim, kind)).to(DEV)
        m, info = fit(m, fwd, y, ih, iv, lr=3e-4, wd=1e-4, bs=128, epochs=2 if a.smoke else 30, patience=5, seed=seed, name=name)
        with torch.no_grad():
            m.eval(); pr = lambda ix: torch.cat([F.log_softmax(fwd(m, ix[i:i + 1024]), -1) for i in range(0, len(ix), 1024)]).cpu().numpy()
            tmp = out / f"tmp_{name}.npz"; np.savez(tmp, val=pr(iv), test=pr(it), info=json.dumps(info)); os.replace(tmp, f)
    open(out / "DONE", "w").write("ok"); print("FOLD DONE", flush=True)


if __name__ == "__main__":
    main()
