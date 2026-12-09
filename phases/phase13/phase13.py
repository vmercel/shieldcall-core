#!/usr/bin/env python3
"""Phase 13: fine-tune Phase 8's front end end to end (see PROTOCOL.md).

Phases 7, 8 and 12 keep the SSL model frozen and fit a linear head on pooled
features. Phase 13 trains the first four transformer layers of wav2vec2-base
(Phase 8's front end; the convolutional feature encoder stays frozen) together
with a learned layer mix, masked mean and std pooling and a linear head, on the
same 2019 LA clips, channel views and Griffin-Lim pseudo-spoofs as Phase 8.

  views    2019 train (3 views per clip) and dev (4 views) audio, built once     resumable
  train    --run full | loao   fine-tune; loao leaves A05/A06 out of training      resumable per epoch
  select   judge both models on 2019 dev with the Phase 12 selection score
  eval     score ASVspoof 2021 LA once, only if select beats Phase 8 and Phase 12 on dev
  summary  results and phase13_report_<mode>.zip
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import argparse
import gzip
import hashlib
import json
import glob
import multiprocessing as mp
import platform
import sys
import time
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P12 = os.path.normpath(os.path.join(HERE, "..", "phase12"))
P8 = os.path.normpath(os.path.join(HERE, "..", "phase8"))
sys.path.insert(0, P12)
import phase12 as P  # noqa: E402  (also puts phase8 on the path)
from phase8_lib import BACKBONES, prep, decode  # noqa: E402

KEEP = 4                       # transformer layers kept, as Phase 8
SEED = 20261209
MODES = {"smoke": dict(n_train=80, pseudo=16, n_dev=60, epochs=1, batch=4, n_eval=300),
         "full": dict(n_train=4000, pseudo=800, n_dev=1500, epochs=3, batch=16, n_eval=0)}
LR_BACKBONE, LR_HEAD, WD = 1e-5, 1e-3, 0.01


def log(*a): print(*a, flush=True)


def work_dir(mode): d = os.path.join(HERE, "work", mode); os.makedirs(d, exist_ok=True); return d


def out_dir(mode): d = os.path.join(HERE, "out", mode); os.makedirs(d, exist_ok=True); return d


# ------------------------------------------------------------------ view audio on disk (int16 + offsets)
def save_part(path, items):
    """items: list of (utt, view, audio float32, y, attack)."""
    lens = np.array([len(it[2]) for it in items], dtype=np.int64)
    audio = np.concatenate([np.clip(np.round(it[2] * 32767), -32768, 32767).astype(np.int16) for it in items]) if items else np.zeros(0, np.int16)
    np.savez(path, audio=audio, lens=lens, utt=np.array([it[0] for it in items]), view=np.array([it[1] for it in items]),
             y=np.array([it[3] for it in items], dtype=np.int64), attack=np.array([it[4] for it in items]))


def load_views(mode, split):
    fs = sorted(glob.glob(os.path.join(work_dir(mode), "views", f"{split}_part*.npz")))
    if not fs: raise SystemExit(f"no {split} views; run 'phase13.py views' first")
    D = {"x": [], "utt": [], "view": [], "y": [], "attack": []}
    for f in fs:
        z = np.load(f); off = np.r_[0, np.cumsum(z["lens"])]
        D["x"] += [z["audio"][off[i]:off[i + 1]] for i in range(len(z["lens"]))]
        for k in ("utt", "view", "y", "attack"): D[k] += list(z[k])
    return {k: (v if k == "x" else np.array(v)) for k, v in D.items()}


def cmd_views(a):
    from huggingface_hub import hf_hub_download
    cfg = MODES[a.mode]; wd = os.path.join(work_dir(a.mode), "views"); os.makedirs(wd, exist_ok=True)
    seen, held = P.usable_channels(); log(f"channels: train {seen}, held-out {held}")
    if len(seen) < 6 or len(held) < 2: raise SystemExit("too few codecs available in PyAV; reinstall the 'av' package")
    json.dump(dict(seen=seen, held=held), open(os.path.join(wd, "channels.json"), "w"))
    ctx = mp.get_context("spawn"); nproc = max(1, (os.cpu_count() or 2) - 2)
    with ctx.Pool(nproc) as pool:
        for split in ("train", "dev"):
            n = cfg["n_train"] if split == "train" else cfg["n_dev"]; k = 3 if split == "train" else 4
            path = hf_hub_download(P.REPO19, P.FILES19[split], repo_type="dataset")
            pf, order, names = P.plan(path, n, split)
            gl = set([names[i][0] for i in order if names[i][2] == 1][:cfg["pseudo"]]) if split == "train" else set()
            done = set()
            for f in glob.glob(os.path.join(wd, f"{split}_part*.npz")): done |= set(np.load(f)["utt"].tolist())
            part = len(glob.glob(os.path.join(wd, f"{split}_part*.npz"))); want = set(i for i in order if names[i][0] not in done)
            log(f"{split}: {len(order)} clips planned, {len(want)} to build")
            lo = 0; t0 = time.time(); nd = 0
            for g in range(pf.num_row_groups):
                hi = lo + pf.metadata.row_group(g).num_rows; idx = [i for i in range(lo, hi) if i in want]
                if idx:
                    audio = pf.read_row_group(g, columns=["audio"]).to_pydict()["audio"]
                    for c0 in range(0, len(idx), 256):
                        jobs = [(split, names[i][0], names[i][1], names[i][2], audio[i - lo]["bytes"], names[i][0] in gl, k, seen, held) for i in idx[c0:c0 + 256]]
                        items = []
                        for utt, its, err in pool.imap(P._views_job, jobs, chunksize=2):
                            nd += 1
                            if err: log("skip", utt, err); continue
                            items += [(utt, v, x, y, atk) for v, x, y, atk in its]
                        save_part(os.path.join(wd, f"{split}_part{part:04d}.npz"), items); part += 1
                        log(f"  {split} {nd}/{len(want)} clips, {(time.time() - t0) / 60:.1f} min")
                lo = hi


# ------------------------------------------------------------------ model
def device():
    return P.device()


def build_net(base=None):
    """Truncated wav2vec2-base (feature encoder frozen) + softmax layer mix + masked mean/std pooling + linear. Higher = bona fide."""
    import torch
    from transformers import AutoModel

    class Net(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            m.encoder.layers = m.encoder.layers[:KEEP]; m.config.layerdrop = 0.0   # LayerDrop would drop hidden states in training
            if hasattr(m, "freeze_feature_encoder"): m.freeze_feature_encoder()
            self.m = m; L = KEEP + 1; D = m.config.hidden_size
            self.mix = torch.nn.Parameter(torch.zeros(L)); self.head = torch.nn.Linear(2 * D, 1)

        def forward(self, x, n):
            """x: (B, T) zero-padded, already normalised per clip; n: (B,) valid samples."""
            hs = torch.stack(self.m(x, output_hidden_states=True).hidden_states)       # (L, B, F, D)
            h = (torch.softmax(self.mix, 0)[:, None, None, None] * hs).sum(0)          # (B, F, D)
            nf = self.m._get_feat_extract_output_lengths(n).clamp(min=1, max=h.shape[1])
            mask = (torch.arange(h.shape[1], device=h.device)[None, :] < nf[:, None]).float()[..., None]
            mu = (h * mask).sum(1) / nf[:, None]; var = (((h - mu[:, None]) ** 2) * mask).sum(1) / nf[:, None]
            return self.head(torch.cat([mu, (var + 1e-6).sqrt()], 1))[:, 0]

    return Net(base if base is not None else AutoModel.from_pretrained(BACKBONES["w2v2-base"][0]))


def batchify(xs, dev):
    import torch
    n = [len(x) for x in xs]; T = max(n); B = np.zeros((len(xs), T), np.float32)
    for i, x in enumerate(xs):
        v = x.astype(np.float32) / (32767.0 if x.dtype == np.int16 else 1.0)
        B[i, :len(v)] = (v - v.mean()) / (v.std() + 1e-6)
    return torch.from_numpy(B).to(dev), torch.tensor(n, device=dev)


def score(net, xs, dev, batch=16):
    import torch
    net.eval()
    order = np.argsort([len(x) for x in xs]); res = np.zeros(len(xs))
    with torch.inference_mode():
        for i in range(0, len(xs), batch):
            j = order[i:i + batch]; X, n = batchify([xs[k] for k in j], dev)
            res[j] = net(X, n).float().cpu().numpy()
    return res


def train(net, D, dev, cfg, ckpt, seed=SEED):
    import torch
    torch.manual_seed(seed)
    body = [p for n_, p in net.named_parameters() if p.requires_grad and not n_.startswith(("head", "mix"))]
    opt = torch.optim.AdamW([{"params": body, "lr": LR_BACKBONE}, {"params": list(net.head.parameters()) + [net.mix], "lr": LR_HEAD}], weight_decay=WD)
    y = D["y"].astype(np.float32); pw = torch.tensor((1 - y.mean()) / max(y.mean(), 1e-6), device=dev)
    start = 0
    if os.path.isfile(ckpt):
        st = torch.load(ckpt, map_location=dev); net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); start = st["epoch"]
        log(f"resumed {os.path.basename(ckpt)} after epoch {start}")
    for ep in range(start, cfg["epochs"]):
        net.train(); perm = np.random.RandomState(seed + ep).permutation(len(y)); t0 = time.time(); tot = 0.0
        for i in range(0, len(perm), cfg["batch"]):
            j = perm[i:i + cfg["batch"]]
            X, n = batchify([D["x"][k] for k in j], dev); yt = torch.from_numpy(y[j]).to(dev)
            opt.zero_grad(); loss = torch.nn.functional.binary_cross_entropy_with_logits(net(X, n), yt, pos_weight=pw)
            loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); tot += float(loss) * len(j)
            if (i // cfg["batch"]) % 200 == 0: log(f"  epoch {ep + 1} {i}/{len(perm)}  loss {tot / max(i + len(j), 1):.4f}  {(time.time() - t0) / 60:.1f} min")
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1}, ckpt)
        log(f"epoch {ep + 1} done, mean loss {tot / len(y):.4f}, {(time.time() - t0) / 60:.1f} min")
    return net


def cmd_train(a, base_factory=None):
    import torch
    cfg = MODES[a.mode]; dev = device(); D = load_views(a.mode, "train")
    if a.run == "loao":
        keep = ~np.isin(D["attack"], P.LOAO_TR); D = {k: ([v[i] for i in np.flatnonzero(keep)] if k == "x" else v[keep]) for k, v in D.items()}
    log(f"fine-tuning ({a.run}) on {len(D['y'])} views, {int(D['y'].sum())} bona fide, device {dev}")
    net = build_net(base_factory() if base_factory else None).to(dev)
    ckpt = os.path.join(work_dir(a.mode), f"ckpt_{a.run}.pt"); train(net, D, dev, cfg, ckpt)
    torch.save(net.state_dict(), os.path.join(work_dir(a.mode), f"model_{a.run}.pt")); log("saved", a.run)


def load_net(path, dev, base_factory=None):
    import torch
    net = build_net(base_factory() if base_factory else None).to(dev); net.load_state_dict(torch.load(path, map_location=dev)); return net.eval()


def cmd_select(a, base_factory=None):
    dev = device(); dv = load_views(a.mode, "dev")
    s = score(load_net(os.path.join(work_dir(a.mode), "model_full.pt"), dev, base_factory), dv["x"], dev)
    keep = ~np.isin(dv["attack"], P.LOAO_DV)
    s2 = score(load_net(os.path.join(work_dir(a.mode), "model_loao.pt"), dev, base_factory), [dv["x"][i] for i in np.flatnonzero(keep)], dev)
    r = P.judge(f"fine-tuned w2v2-base L{KEEP} n{MODES[a.mode]['n_train']}", s, s2, dv)
    bars = {}
    sp = os.path.join(P.out_dir(a.mode), "selection.json")
    if os.path.isfile(sp):
        sel = json.load(open(sp)); bars["phase8_recipe"] = next(x["score"] for x in sel["ranked"] if x["name"] == sel["reference"]); bars["phase12_winner"] = sel["ranked"][0]["score"]
    beats = bool(bars) and all(r["score"] < v for v in bars.values())
    json.dump(dict(mode=a.mode, candidate=r, bars=bars, beats=beats), open(os.path.join(out_dir(a.mode), "selection13.json"), "w"), indent=1, default=float)
    log(f"\nfine-tuned score {r['score']*100:.2f}; to beat: " + ", ".join(f"{k} {v*100:.2f}" for k, v in bars.items()) + f"  -> beats: {beats}")
    if not bars: log("No Phase 12 selection found: run 'bash phases/phase12/run.sh <mode>' first so the bar is the same split.")


def cmd_eval(a, base_factory=None):
    import phase8_eval as E
    sel = json.load(open(os.path.join(out_dir(a.mode), "selection13.json")))
    if not sel["beats"] and a.mode == "full":
        log("not better than Phase 8 and Phase 12 on 2019 dev: nothing scored on 2021"); return
    dev = device(); net = load_net(os.path.join(work_dir(a.mode), "model_full.pt"), dev, base_factory)
    keys = os.path.join(P8, "..", "phase7", "work", "keys"); meta21 = E.read_meta(keys); want = None if a.mode == "smoke" else set(meta21)
    sf = os.path.join(out_dir(a.mode), "scores_final.txt"); done = set(l.split()[0] for l in open(sf)) if os.path.exists(sf) else set()
    total = MODES[a.mode]["n_eval"] if a.mode == "smoke" else len(want - done)
    log(f"2021 LA {a.mode}: {total} trials to score ({len(done)} done) on {dev}")
    out = open(sf, "a"); t = E.tar_stream(a.tar or None); batch = []; sent = 0; t0 = time.time()

    def run(batch):
        ids = [b[0] for b in batch]; s = score(net, [b[1] for b in batch], dev)
        out.writelines(f"{i} {v:.6f}\n" for i, v in zip(ids, s)); out.flush()
    for mem in t:
        if not mem.isfile() or not mem.name.endswith(".flac"): continue
        tid = os.path.basename(mem.name)[:-5]
        if a.mode == "smoke":
            if tid not in meta21: continue
            if sent >= total: break
        elif tid not in want or tid in done: continue
        try: x = prep(decode(t.extractfile(mem).read()), P.TRIM, P.CAP)
        except Exception as e: log("skip", tid, repr(e)[:120]); continue
        batch.append((tid, x)); sent += 1
        if len(batch) >= 64:
            run(batch); batch = []
            if sent % 1000 < 64: r = sent / (time.time() - t0); log(f"  scored {sent}/{total}  {r:.1f}/s  eta {(total - sent) / max(r, 1e-9) / 60:.0f} min")
    if batch: run(batch)
    out.close(); report(a, sf, meta21, keys)


def report(a, sf, meta21, keys):
    """Same tables as phase12.report: pooled EER and CI, per codec, per attack, paired bootstrap vs Phase 8, official scorer."""
    import phase8_eval as E
    od = out_dir(a.mode); S = {l.split()[0]: float(l.split()[1]) for l in open(sf)}; ids = sorted(set(S) & set(meta21))
    bo = np.array([S[t] for t in ids if meta21[t]["key"] == "bonafide"]); sp = np.array([S[t] for t in ids if meta21[t]["key"] == "spoof"])
    res = dict(mode=a.mode, n_scored=len(ids))
    if len(bo) > 20 and len(sp) > 20:
        res["pooled_eer"] = E.eer(bo, sp); res["pooled_eer_ci95"] = E.boot_ci(bo, sp)
        res["per_codec_eer"] = {}
        for c in sorted({meta21[t]["codec"] for t in ids}):
            b = np.array([S[t] for t in ids if meta21[t]["codec"] == c and meta21[t]["key"] == "bonafide"]); s = np.array([S[t] for t in ids if meta21[t]["codec"] == c and meta21[t]["key"] == "spoof"])
            if len(b) > 5 and len(s) > 5: res["per_codec_eer"][c] = E.eer(b, s)
        res["per_attack_eer"] = {at: E.eer(bo, np.array([S[t] for t in ids if meta21[t]["attack"] == at])) for at in sorted({meta21[t]["attack"] for t in ids if meta21[t]["key"] == "spoof"})}
    P8S = P.p8_scores(a.mode); com = [t for t in ids if t in P8S]
    if len(com) > 100:
        y = np.array([meta21[t]["key"] == "bonafide" for t in com]); sn = np.array([S[t] for t in com]); so = np.array([P8S[t] for t in com])
        rng = np.random.RandomState(1); dl = []
        for _ in range(200):
            i = rng.randint(0, len(com), len(com)); yy = y[i]
            if yy.sum() > 5 and (~yy).sum() > 5: dl.append(E.eer(sn[i][yy], sn[i][~yy]) - E.eer(so[i][yy], so[i][~yy]))
        en, eo = E.eer(sn[y], sn[~y]), E.eer(so[y], so[~y])
        res["paired_vs_phase8"] = dict(n=len(com), eer_phase13=en, eer_phase8=eo, delta=en - eo, delta_ci95=[float(np.percentile(dl, 2.5)), float(np.percentile(dl, 97.5))])
    ep = os.path.join(P8, "..", "phase7", "work", "2021", "eval-package")
    if os.path.isfile(os.path.join(ep, "main.py")) and len(ids) > 100:
        try:
            txt = E.official(os.path.abspath(ep), os.path.abspath(keys), set(ids), os.path.abspath(sf), od)
            open(os.path.join(od, "official_tables.txt"), "w").write(txt); res["official"] = E.parse_tables(txt)
        except Exception as e: res["official_error"] = repr(e)
    mp_ = os.path.join(work_dir(a.mode), "model_full.pt")
    res["env"] = dict(python=sys.version.split()[0], platform=platform.platform(), device=device(), model_sha256=hashlib.sha256(open(mp_, "rb").read()).hexdigest() if os.path.isfile(mp_) else None)
    json.dump(res, open(os.path.join(od, "results.json"), "w"), indent=1, default=float)
    log(json.dumps({k: v for k, v in res.items() if k not in ("official", "per_attack_eer")}, indent=1, default=float))


def cmd_summary(a):
    od = out_dir(a.mode); L = [f"PHASE 13 (FINE-TUNED FRONT END) SUMMARY ({a.mode})", ""]
    sp = os.path.join(od, "selection13.json")
    if os.path.isfile(sp):
        s = json.load(open(sp)); r = s["candidate"]
        L.append(f"1. 2019 dev: clean {r['clean']*100:.2f}  seen {r['seen']*100:.2f}  held {r['held']*100:.2f}  LOAO {r['loao']*100:.2f}  score {r['score']*100:.2f}")
        L.append("   bars: " + (", ".join(f"{k} {v*100:.2f}" for k, v in s["bars"].items()) or "none (Phase 12 selection missing)") + f"; beats: {s['beats']}")
    rp = os.path.join(od, "results.json")
    if os.path.isfile(rp):
        r = json.load(open(rp)); L += ["", f"2. 2021 LA ({r['n_scored']} trials): pooled EER {r.get('pooled_eer', float('nan'))*100:.2f}%"]
        tb = r.get("official", {})
        if tb.get("eer", {}).get("Pooled"): L.append(f"   official scorer: pooled EER {tb['eer']['Pooled'][-1]:.2f}%  min t-DCF {tb['tdcf'].get('Pooled', [float('nan')])[-1]:.4f}")
        if "per_codec_eer" in r: L.append("   per codec: " + ", ".join(f"{k} {v*100:.1f}" for k, v in r["per_codec_eer"].items()))
        p = r.get("paired_vs_phase8")
        if p: L.append(f"   paired vs Phase 8 on {p['n']} trials: delta {p['delta']*100:+.2f} (95% CI {p['delta_ci95'][0]*100:+.2f} to {p['delta_ci95'][1]*100:+.2f})")
        if a.mode == "full" and "pooled_eer" in r:
            ok = r["pooled_eer"] < 0.1178 and p and p["delta_ci95"][1] < 0
            L += ["", "VERDICT: fine-tuning " + ("BEATS" if ok else "does NOT beat") + " the 11.78% baseline."]
    txt = "\n".join(L); print(txt); open(os.path.join(od, "SUMMARY.txt"), "w").write(txt + "\n")
    z = os.path.join(HERE, f"phase13_report_{a.mode}.zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as Z:
        for n in sorted(os.listdir(od)):
            p_ = os.path.join(od, n)
            if n == "scores_final.txt":
                with open(p_, "rb") as f: Z.writestr("scores_final.txt.gz", gzip.compress(f.read()))
            elif n.endswith((".json", ".txt")): Z.write(p_, n)
    print("\nUpload this file to the chat:", z)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["views", "train", "select", "eval", "summary"])
    ap.add_argument("--mode", choices=list(MODES), default="smoke"); ap.add_argument("--run", choices=["full", "loao"], default="full")
    ap.add_argument("--tar", default="")
    a = ap.parse_args()
    {"views": cmd_views, "train": cmd_train, "select": cmd_select, "eval": cmd_eval, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
