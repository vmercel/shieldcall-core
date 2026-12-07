#!/usr/bin/env python3
"""Phase 12: stronger frozen SSL front ends, more training clips and score fusion with Phase 8.
Selected on ASVspoof 2019 LA train/dev only; one final model is scored once on ASVspoof 2021 LA (see PROTOCOL.md).

  extract  2019 LA train/dev features for every front end in one pass (channel views computed once)  resumable
  select   fixed candidate list judged on 2019 dev with the Phase 8 selection score; writes selection.json
  final    refit the winner on 2019 train+dev; writes model12.npz
  eval     score ASVspoof 2021 LA with the winner (smoke: first 300 trials streamed; full: 148,176 trials)  resumable
  summary  baseline reproduction, selection table, 2021 result, paired comparison with Phase 8, report zip
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import argparse, glob, gzip, hashlib, json, multiprocessing as mp, platform, sys, time, zipfile, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P8 = os.path.normpath(os.path.join(HERE, "..", "phase8"))
sys.path.insert(0, P8)
from phase8_lib import BACKBONES, SR, SEEN, HELD, decode, prep, channel, pseudo_spoof, eer, fit_head, score_head, save_model, load_model  # noqa: E402
from phase8_fit import dev_report  # noqa: E402

REPO19 = "Bisher/ASVspoof_2019_LA"; FILES19 = {"train": "data/train-00000-of-00001.parquet", "dev": "data/validation-00000-of-00001.parquet"}
SEED = 20261109; TRIM = 1; CAP = 4 * SR; C_LR = 0.01
FRONTS = {"w2v2L4": ("w2v2-base", 4), "wavlm": ("wavlm-base-plus", 0), "xlsrL12": ("xlsr-300m", 12)}   # name -> (backbone, keep first k layers)
SETS = {"w2v2L4": {"L1-4": [1, 2, 3, 4]},
        "wavlm": {"every3": [3, 6, 9, 12], "early4": [1, 2, 3, 4], "mid4": [5, 6, 7, 8]},
        "xlsrL12": {"every3": [3, 6, 9, 12], "early4": [1, 2, 3, 4], "mid4": [5, 6, 7, 8]}}
COST = {"w2v2L4": 1, "wavlm": 3, "xlsrL12": 6}                 # rough relative compute, used only to break ties
REF = dict(front="w2v2L4", set="L1-4", size=0)                 # the Phase 8 recipe (small training size)
MODES = {"smoke": dict(n_train=[80, 160], pseudo=[16, 32], n_dev=60, n_eval=300),
         "full": dict(n_train=[4000, 12000], pseudo=[800, 2400], n_dev=1500, n_eval=0)}
WEIGHTS = (0.25, 0.5, 0.75)
LOAO_TR, LOAO_DV = ["A05", "A06"], ["A01", "A02", "A03", "A04"]


def log(*a): print(*a, flush=True)


def work_dir(mode): d = os.path.join(HERE, "work", mode); os.makedirs(d, exist_ok=True); return d


def out_dir(mode): d = os.path.join(HERE, "out", mode); os.makedirs(d, exist_ok=True); return d


# ------------------------------------------------------------------ device + front ends
def device():
    import torch
    if torch.cuda.is_available(): return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available(): return "mps"
    return "cpu"


class Front:
    """Frozen SSL model: (n_hidden_states, 2*D) float16, mean and std over time of every hidden state (same pooling as Phase 8)."""
    def __init__(self, name, dev):
        import torch
        from transformers import AutoModel
        key, keep = FRONTS[name]
        m = AutoModel.from_pretrained(BACKBONES[key][0])
        if keep: m.encoder.layers = m.encoder.layers[:keep]
        self.m = m.eval().to(dev); self.dev = dev; self.torch = torch; self.name = name
        if dev == "cpu": torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))

    def __call__(self, x):
        t = self.torch; x = np.ascontiguousarray((x - x.mean()) / (x.std() + 1e-6), dtype=np.float32)
        with t.inference_mode():
            hs = self.m(t.from_numpy(x)[None].to(self.dev), output_hidden_states=True).hidden_states
            st = t.stack([t.cat([h[0].mean(0), h[0].std(0)]) for h in hs])
        return st.float().cpu().numpy().astype(np.float16)


# ------------------------------------------------------------------ channel views (Phase 8 policy; codecs missing from this PyAV build are replaced deterministically)
def usable_channels():
    x = (np.random.RandomState(0).randn(SR) * 0.1).astype(np.float32); ok = []
    for c in SEEN + HELD:
        try: channel(x, c, "probe"); ok.append(c)
        except Exception: pass
    return [c for c in SEEN if c in ok], [c for c in HELD if c in ok]


def views_for(split, utt, k, seen, held):
    h = zlib.crc32(utt.encode())
    if split == "train":
        return ["clean_16k"] + [seen[(h + 3 * j) % len(seen)] for j in range(k - 1)]
    return (["clean_16k", seen[h % len(seen)], held[h % len(held)], held[(h + 1) % len(held)]] + [seen[(h + 3 + j) % len(seen)] for j in range(8)])[:k]


def plan(path, n, split):
    """Same seeded, class-balanced, nested order as Phase 8 (a smaller n is a prefix of a larger n)."""
    sys.path.insert(0, P8)
    from phase8_extract import plan as p8plan
    return p8plan(path, n, split)


def _views_job(job):
    split, utt, atk, y, b, gl, k, seen, held = job
    try:
        x = prep(decode(b), TRIM, CAP); items = []
        for v in views_for(split, utt, k, seen, held):
            items.append((v, prep(x if v == "clean_16k" else channel(x, v, utt), 0, CAP), y, atk))
        if gl:                                     # Griffin-Lim pseudo-spoof, Phase 8 family 0 only
            h = zlib.crc32(utt.encode()); gx = pseudo_spoof(x, 0, h % 9973); sc = seen[h % len(seen)]
            items += [("GL0|clean_16k", prep(gx, 0, CAP), 0, "GL"), (f"GL0|{sc}", prep(channel(gx, sc, utt + "GL0"), 0, CAP), 0, "GL")]
        return utt, items, None
    except Exception as e:
        return utt, [], repr(e)[:160]


def cmd_extract(a):
    from huggingface_hub import hf_hub_download
    cfg = MODES[a.mode]; wd = os.path.join(work_dir(a.mode), "feats"); os.makedirs(wd, exist_ok=True)
    seen, held = usable_channels()
    log(f"channels usable with this PyAV build: train {seen}, held-out {held}")
    if len(seen) < 6 or len(held) < 2: raise SystemExit("too few codecs available in PyAV; reinstall the 'av' package")
    json.dump(dict(seen=seen, held=held), open(os.path.join(wd, "channels.json"), "w"))
    dev = device(); log("device:", dev); fronts = {n: Front(n, dev) for n in FRONTS}
    nproc = max(1, (os.cpu_count() or 2) - 2); ctx = mp.get_context("spawn")
    with ctx.Pool(nproc) as pool:
        for split in ("train", "dev"):
            n = cfg["n_train"][-1] if split == "train" else cfg["n_dev"]; k = 3 if split == "train" else 4
            path = hf_hub_download(REPO19, FILES19[split], repo_type="dataset")
            pf, order, names = plan(path, n, split)
            gl_ids = set([names[i][0] for i in order if names[i][2] == 1][:cfg["pseudo"][-1]]) if split == "train" else set()
            done = set()
            for f in glob.glob(os.path.join(wd, f"{split}_part*.npz")): done |= set(np.load(f)["utt"].tolist())
            part = len(glob.glob(os.path.join(wd, f"{split}_part*.npz")))
            want = set(i for i in order if names[i][0] not in done)
            log(f"{split}: {len(order)} clips planned, {len(order) - len(want)} done, {len(want)} to do ({nproc} CPU workers)")
            if not want: continue
            buf = {k_: [] for k_ in ["utt", "view", "y", "attack"] + [f"F_{f}" for f in FRONTS]}; nd = 0; t0 = time.time(); errs = 0

            def flush():
                nonlocal part, buf
                if buf["utt"]:
                    np.savez(os.path.join(wd, f"{split}_part{part:04d}.npz"), **{k_: (np.stack(v) if k_.startswith("F_") else np.array(v)) for k_, v in buf.items()})
                    part += 1; buf = {k_: [] for k_ in buf}
            lo = 0
            for g in range(pf.num_row_groups):
                hi = lo + pf.metadata.row_group(g).num_rows; idx = [i for i in range(lo, hi) if i in want]
                if idx:
                    audio = pf.read_row_group(g, columns=["audio"]).to_pydict()["audio"]
                    for c0 in range(0, len(idx), 256):
                        jobs = [(split, names[i][0], names[i][1], names[i][2], audio[i - lo]["bytes"], names[i][0] in gl_ids, k, seen, held) for i in idx[c0:c0 + 256]]
                        for utt, items, err in pool.imap(_views_job, jobs, chunksize=2):
                            nd += 1
                            if err: errs += 1; log("skip", utt, err); continue
                            for v, xx, yy, aa in items:
                                try: feats = {f: fronts[f](xx) for f in FRONTS}
                                except Exception as e: log("skip view", utt, v, repr(e)[:120]); continue
                                buf["utt"].append(utt); buf["view"].append(v); buf["y"].append(yy); buf["attack"].append(aa)
                                for f in FRONTS: buf[f"F_{f}"].append(feats[f])
                            if nd % 100 == 0:
                                r = nd / (time.time() - t0); log(f"  {split} {nd}/{len(want)} clips  {r:.2f}/s  eta {(len(want) - nd) / max(r, 1e-9) / 60:.0f} min")
                        flush()
                lo = hi
            flush(); log(f"{split} done in {(time.time() - t0) / 60:.1f} min, {errs} clips skipped")


# ------------------------------------------------------------------ features for one candidate
def load_feats(mode, split, front):
    fs = sorted(glob.glob(os.path.join(work_dir(mode), "feats", f"{split}_part*.npz")))
    if not fs: raise SystemExit(f"no {split} features; run extract first")
    Z = [np.load(f) for f in fs]
    return {k: np.concatenate([z[k] for z in Z]) for k in ("utt", "view", "y", "attack", f"F_{front}")}


def rows_layers(F, rows, layers):
    """Copy only the chosen rows and hidden states (keeps memory low for the 1024-dim XLS-R features)."""
    return F[np.asarray(rows)[:, None], np.asarray(layers)[None, :]]


def train_mask(mode, D, size_idx):
    """Views that belong to the first n_train clips of the nested plan, with pseudo-spoofs only from its first `pseudo` bona fide clips."""
    from huggingface_hub import hf_hub_download
    cfg = MODES[mode]; path = hf_hub_download(REPO19, FILES19["train"], repo_type="dataset")
    _, order, names = plan(path, cfg["n_train"][size_idx], "train")
    utts = set(names[i][0] for i in order); gl = set([names[i][0] for i in order if names[i][2] == 1][:cfg["pseudo"][size_idx]])
    return np.array([u in utts and (a != "GL" or u in gl) for u, a in zip(D["utt"], D["attack"])])


def zfit(s): return float(s.mean()), float(s.std() + 1e-9)


def run_candidate(F_tr, tr, F_dv, dv, layers):
    """Fit on train, score dev; also the leave-attacks-out model. Scores are z-normalised by the model's own training scores."""
    M = fit_head("lr", F_tr, tr["y"], layers, C=C_LR); mu, sd = zfit(score_head(M, F_tr)); s = (score_head(M, F_dv) - mu) / sd
    lt = ~np.isin(tr["attack"], LOAO_TR); ld = ~np.isin(dv["attack"], LOAO_DV)
    M2 = fit_head("lr", F_tr[lt], tr["y"][lt], layers, C=C_LR); mu2, sd2 = zfit(score_head(M2, F_tr[lt])); s2 = (score_head(M2, F_dv[ld]) - mu2) / sd2
    return s, s2


def judge(name, s, s2, dv):
    d = dev_report(s, dv); y2 = dv["y"][~np.isin(dv["attack"], LOAO_DV)]; lo = eer(s2[y2 == 1], s2[y2 == 0])
    r = dict(name=name, clean=d["clean"], seen=d["seen"], held=d["held"], loao=lo, score=0.5 * d["mean3"] + 0.5 * lo, pooled=d["pooled"], per_attack=d["per_attack"])
    log(f"{name:42s} clean {d['clean']*100:5.2f} seen {d['seen']*100:5.2f} held {d['held']*100:5.2f} | LOAO {lo*100:5.2f} | score {r['score']*100:5.2f}")
    return r


def cmd_select(a):
    cfg = MODES[a.mode]; res = []; S = {}; dv_ref = None
    log(f"selection on 2019 dev ({a.mode}); score = 0.5 x mean(clean, seen, held EER) + 0.5 x leave-A05/A06-out EER; lower is better")
    for front in FRONTS:
        tr = load_feats(a.mode, "train", front); dv = load_feats(a.mode, "dev", front)
        if dv_ref is None: dv_ref = dv
        assert (dv["utt"] == dv_ref["utt"]).all() and (dv["view"] == dv_ref["view"]).all()
        for si in range(len(cfg["n_train"])):
            m = train_mask(a.mode, tr, si); rows = np.flatnonzero(m); T = {k: tr[k][m] for k in ("utt", "view", "y", "attack")}
            for sname, lay in SETS[front].items():
                name = f"{front} {sname} n{cfg['n_train'][si]}"
                Ft = rows_layers(tr[f"F_{front}"], rows, lay); Fd = rows_layers(dv[f"F_{front}"], np.arange(len(dv["y"])), lay)
                s, s2 = run_candidate(Ft, T, Fd, dv, list(range(len(lay)))); S[name] = (s, s2); del Ft, Fd
                r = judge(name, s, s2, dv); r.update(kind="single", front=front, set=sname, layers=lay, size=si, n_views=int(m.sum())); res.append(r)
        del tr
    ref = f"{REF['front']} {REF['set']} n{cfg['n_train'][REF['size']]}"
    for front in ("wavlm", "xlsrL12"):                       # fuse the Phase 8 recipe with the best single model of each new front end
        best = min((r for r in res if r["kind"] == "single" and r["front"] == front), key=lambda r: r["score"])
        for w in WEIGHTS:
            s = (1 - w) * S[ref][0] + w * S[best["name"]][0]; s2 = (1 - w) * S[ref][1] + w * S[best["name"]][1]
            r = judge(f"fuse Phase8 + {best['name']} w={w}", s, s2, dv_ref)
            r.update(kind="fusion", front=front, set=best["set"], layers=best["layers"], size=best["size"], w=w); res.append(r)
    ranked = sorted(res, key=lambda r: (round(r["score"], 4), COST[r["front"]] + (1 if r["kind"] == "fusion" else 0)))
    win = ranked[0]; refr = next(r for r in res if r["name"] == ref)
    json.dump(dict(mode=a.mode, reference=ref, winner=win["name"], ranked=ranked), open(os.path.join(out_dir(a.mode), "selection.json"), "w"), indent=1)
    log(f"\nreference (Phase 8 recipe): {ref}  score {refr['score']*100:.2f}\nWINNER: {win['name']}  score {win['score']*100:.2f}")
    if win["name"] == ref: log("The Phase 8 recipe is still best on 2019 dev: nothing new will be scored on 2021.")


# ------------------------------------------------------------------ final fit
def cmd_final(a):
    sel = json.load(open(os.path.join(out_dir(a.mode), "selection.json"))); win = sel["ranked"][0]; path = os.path.join(out_dir(a.mode), "model12.npz")
    if win["name"] == sel["reference"]:
        log("winner is the Phase 8 recipe: no new model"); open(path + ".none", "w").write("phase 8 kept\n"); return
    front = win["front"]; tr = load_feats(a.mode, "train", front); dv = load_feats(a.mode, "dev", front)
    m = train_mask(a.mode, tr, win["size"]); lay = win["layers"]
    F = np.concatenate([rows_layers(tr[f"F_{front}"], np.flatnonzero(m), lay), rows_layers(dv[f"F_{front}"], np.arange(len(dv["y"])), lay)]); y = np.concatenate([tr["y"][m], dv["y"]])
    M = fit_head("lr", F, y, list(range(len(lay))), C=C_LR); mu, sd = zfit(score_head(M, F)); M["layers"] = np.array(lay)   # head indexes the full stack at eval time
    del F
    meta = dict(front=front, backbone=FRONTS[front][0], keep_layers=FRONTS[front][1], trim=TRIM, cap_s=CAP // SR, layers=win["layers"], C=C_LR, n_fit_views=int(len(y)),
                kind=win["kind"], z=[mu, sd], selection=dict(name=win["name"], score=win["score"]), note="fit on ASVspoof 2019 LA train+dev only")
    if win["kind"] == "fusion":       # the Phase 8 half is the shipped model8.npz; its z-constants come from the same 2019 views
        M8, meta8 = load_model(os.path.join(P8, "model8.npz"))
        t8 = load_feats(a.mode, "train", "w2v2L4"); d8 = load_feats(a.mode, "dev", "w2v2L4")
        assert (t8["utt"] == tr["utt"]).all() and (t8["view"] == tr["view"]).all()
        s8 = score_head(M8, np.concatenate([t8["F_w2v2L4"][m], d8["F_w2v2L4"]])); meta.update(w=win["w"], z8=list(zfit(s8)), phase8_model_sha256=hashlib.sha256(open(os.path.join(P8, "model8.npz"), "rb").read()).hexdigest())
    save_model(path, M, meta); log("wrote", path, hashlib.sha256(open(path, "rb").read()).hexdigest())


# ------------------------------------------------------------------ 2021 scoring
def _decode_job(job):
    tid, b = job
    try: return tid, prep(decode(b), TRIM, CAP), None
    except Exception as e: return tid, None, repr(e)[:160]


def p8_scores(mode):
    p = os.path.join(P8, "out", f"scores_{mode}.txt")
    return {l.split()[0]: float(l.split()[1]) for l in open(p)} if os.path.isfile(p) else {}


def cmd_eval(a):
    import phase8_eval as E
    od = out_dir(a.mode); mp_ = os.path.join(od, "model12.npz")
    if os.path.exists(mp_ + ".none"): log("selection kept Phase 8: nothing new to score"); return
    M, meta = load_model(mp_); keys = os.path.join(P8, "..", "phase7", "work", "keys")
    meta21 = E.read_meta(keys); want = None if a.mode == "smoke" else set(meta21)
    sf = os.path.join(od, "scores_raw.txt"); done = set(l.split()[0] for l in open(sf)) if os.path.exists(sf) else set()
    total = MODES[a.mode]["n_eval"] if a.mode == "smoke" else len(want - done)
    log(f"2021 LA {a.mode}: {total} trials to score ({len(done)} already done), front end {meta['front']} on {device()}")
    if total > 0:
        fr = Front(meta["front"], device()); out = open(sf, "a"); t0 = time.time(); got = 0; errs = 0
        ctx = mp.get_context("spawn"); pool = ctx.Pool(max(1, (os.cpu_count() or 2) - 2))
        t = E.tar_stream(a.tar or None) if a.mode == "full" else E.tar_stream(None); batch = []; sent = 0

        def run(batch):
            nonlocal got, errs
            for tid, x, err in pool.imap(_decode_job, batch, chunksize=4):
                got += 1
                if err: errs += 1; log("skip", tid, err); continue
                try: out.write(f"{tid} {float(score_head(M, fr(x)[None])[0]):.6f}\n")
                except Exception as e: errs += 1; log("skip", tid, repr(e)[:120])
                if got % 500 == 0:
                    out.flush(); r = got / (time.time() - t0); log(f"  scored {got}/{total}  {r:.1f} clips/s  eta {(total - got) / max(r, 1e-9) / 60:.0f} min")
        for mem in t:
            if not mem.isfile() or not mem.name.endswith(".flac"): continue
            tid = os.path.basename(mem.name)[:-5]
            if a.mode == "smoke":
                if tid not in meta21: continue
                if sent >= total: break
            elif tid not in want or tid in done: continue
            batch.append((tid, t.extractfile(mem).read())); sent += 1
            if len(batch) >= 256: run(batch); batch = []
        if batch: run(batch)
        out.close(); pool.close(); log(f"scoring finished: {got} clips, {errs} errors, {(time.time() - t0) / 60:.1f} min")
    S = {l.split()[0]: float(l.split()[1]) for l in open(sf)}; final = os.path.join(od, "scores_final.txt")
    if meta["kind"] == "fusion":
        P = p8_scores(a.mode); mu, sd = meta["z"]; m8, s8 = meta["z8"]; w = meta["w"]
        miss = [t_ for t_ in S if t_ not in P]
        if miss: raise SystemExit(f"{len(miss)} trials have no Phase 8 score; finish the Phase 8 run first")
        S = {t_: (1 - w) * (P[t_] - m8) / s8 + w * (v - mu) / sd for t_, v in S.items()}
    open(final, "w").writelines(f"{t_} {v:.6f}\n" for t_, v in S.items())
    report(a, final, meta21, keys)


def report(a, sf, meta21, keys):
    import phase8_eval as E
    od = out_dir(a.mode); S = {l.split()[0]: float(l.split()[1]) for l in open(sf)}; ids = set(S) & set(meta21)
    bo = np.array([S[t] for t in ids if meta21[t]["key"] == "bonafide"]); sp = np.array([S[t] for t in ids if meta21[t]["key"] == "spoof"])
    res = dict(mode=a.mode, n_scored=len(ids), n_bonafide=int(len(bo)), n_spoof=int(len(sp)))
    if len(bo) > 20 and len(sp) > 20:
        res["pooled_eer"] = E.eer(bo, sp); res["pooled_eer_ci95"] = E.boot_ci(bo, sp)
        res["per_codec_eer"] = {}
        for c in sorted({meta21[t]["codec"] for t in ids}):
            b = np.array([S[t] for t in ids if meta21[t]["codec"] == c and meta21[t]["key"] == "bonafide"]); s = np.array([S[t] for t in ids if meta21[t]["codec"] == c and meta21[t]["key"] == "spoof"])
            if len(b) > 5 and len(s) > 5: res["per_codec_eer"][c] = E.eer(b, s)
        res["per_attack_eer"] = {at: E.eer(bo, np.array([S[t] for t in ids if meta21[t]["attack"] == at])) for at in sorted({meta21[t]["attack"] for t in ids if meta21[t]["key"] == "spoof"})}
    P = p8_scores(a.mode); com = sorted(t for t in ids if t in P)
    if len(com) > 100:
        y = np.array([meta21[t]["key"] == "bonafide" for t in com]); sn = np.array([S[t] for t in com]); so = np.array([P[t] for t in com])
        if y.sum() > 5 and (~y).sum() > 5:
            rng = np.random.RandomState(1); dl = []
            for _ in range(200):
                i = rng.randint(0, len(com), len(com)); yy = y[i]
                if yy.sum() > 5 and (~yy).sum() > 5: dl.append(E.eer(sn[i][yy], sn[i][~yy]) - E.eer(so[i][yy], so[i][~yy]))
            en, eo = E.eer(sn[y], sn[~y]), E.eer(so[y], so[~y])
            res["paired_vs_phase8"] = dict(n=len(com), eer_phase12=en, eer_phase8=eo, delta=en - eo, delta_ci95=[float(np.percentile(dl, 2.5)), float(np.percentile(dl, 97.5))])
    ep = os.path.join(P8, "..", "phase7", "work", "2021", "eval-package")
    if os.path.isfile(os.path.join(ep, "main.py")) and len(ids) > 100:
        try:
            txt = E.official(os.path.abspath(ep), os.path.abspath(keys), ids, os.path.abspath(sf), od)
            open(os.path.join(od, "official_tables.txt"), "w").write(txt); res["official"] = E.parse_tables(txt)
        except Exception as e: res["official_error"] = repr(e)
    res["env"] = dict(python=sys.version.split()[0], platform=platform.platform(), device=device(), model_sha256=hashlib.sha256(open(os.path.join(od, "model12.npz"), "rb").read()).hexdigest())
    json.dump(res, open(os.path.join(od, "results.json"), "w"), indent=1)
    log(json.dumps({k: v for k, v in res.items() if k not in ("official", "per_attack_eer")}, indent=1))


# ------------------------------------------------------------------ summary
def cmd_summary(a):
    od = out_dir(a.mode); L = [f"PHASE 12 SUMMARY ({a.mode})", ""]
    b = os.path.join(P8, "out", f"results_{a.mode}.json")
    if os.path.isfile(b):
        r = json.load(open(b)); e = r.get("pooled_eer")
        L.append(f"1. Baseline (Phase 8 model on 2021 LA {a.mode}): pooled EER {e*100:.2f}% " + (f"CI {r['pooled_eer_ci95'][0]*100:.2f}-{r['pooled_eer_ci95'][1]*100:.2f}" if e is not None else "") +
                 ("  | published 11.78%: " + ("REPRODUCED" if abs(e - 0.1178) < 0.001 else "DIFFERENT") if a.mode == "full" and e is not None else "  (smoke: a pipeline check, not comparable to 11.78%)"))
    else: L.append("1. Baseline: no Phase 8 results found")
    sp = os.path.join(od, "selection.json")
    if os.path.isfile(sp):
        s = json.load(open(sp)); L += ["", "2. Selection on 2019 dev (lower score is better; reference = Phase 8 recipe)"]
        for r in s["ranked"][:10]:
            L.append(f"   {r['score']*100:6.2f}  {r['name']}" + ("   <- reference" if r["name"] == s["reference"] else ""))
        rr = next(r for r in s["ranked"] if r["name"] == s["reference"]); L.append(f"   ... reference {rr['score']*100:.2f}; winner: {s['winner']}")
    rp = os.path.join(od, "results.json")
    if os.path.isfile(rp):
        r = json.load(open(rp)); L += ["", f"3. Phase 12 on 2021 LA ({r['n_scored']} trials): pooled EER {r.get('pooled_eer', float('nan'))*100:.2f}%" + (f" (CI {r['pooled_eer_ci95'][0]*100:.2f}-{r['pooled_eer_ci95'][1]*100:.2f})" if "pooled_eer_ci95" in r else "")]
        tb = r.get("official", {})
        if tb.get("eer", {}).get("Pooled"): L.append(f"   official scorer: pooled EER {tb['eer']['Pooled'][-1]:.2f}%  min t-DCF {tb['tdcf'].get('Pooled', [float('nan')])[-1]:.4f}")
        if "per_codec_eer" in r: L.append("   per codec: " + ", ".join(f"{k} {v*100:.1f}" for k, v in r["per_codec_eer"].items()))
        if "per_attack_eer" in r: L.append("   per attack: " + ", ".join(f"{k} {v*100:.1f}" for k, v in sorted(r["per_attack_eer"].items(), key=lambda kv: -kv[1])))
        p = r.get("paired_vs_phase8")
        if p: L.append(f"   paired vs Phase 8 on the same {p['n']} trials: {p['eer_phase12']*100:.2f}% vs {p['eer_phase8']*100:.2f}%, delta {p['delta']*100:+.2f} (95% CI {p['delta_ci95'][0]*100:+.2f} to {p['delta_ci95'][1]*100:+.2f})")
        if a.mode == "full" and "pooled_eer" in r:
            v = "BEATS the 11.78% baseline" if r["pooled_eer"] < 0.1178 and p and p["delta_ci95"][1] < 0 else "does NOT beat the 11.78% baseline"
            L += ["", f"VERDICT: Phase 12 {v}."]
    elif os.path.exists(os.path.join(od, "model12.npz.none")): L += ["", "3. Phase 8 kept on 2019 dev; nothing new scored on 2021."]
    txt = "\n".join(L); print(txt); open(os.path.join(od, "SUMMARY.txt"), "w").write(txt + "\n")
    z = os.path.join(HERE, f"phase12_report_{a.mode}.zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as Z:
        for n in sorted(os.listdir(od)):
            p_ = os.path.join(od, n)
            if n.endswith((".json", ".txt", ".npz")) and n != "scores_raw.txt":
                if n == "scores_final.txt":
                    with open(p_, "rb") as f: Z.writestr("scores_final.txt.gz", gzip.compress(f.read()))
                else: Z.write(p_, n)
    print("\nUpload this file to the chat:", z)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["extract", "select", "final", "eval", "summary"])
    ap.add_argument("--mode", choices=list(MODES), default="smoke"); ap.add_argument("--tar", default="")
    a = ap.parse_args(); {"extract": cmd_extract, "select": cmd_select, "final": cmd_final, "eval": cmd_eval, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
