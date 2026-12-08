#!/usr/bin/env python3
"""Phase 12b: a one-class bona fide model on the Phase 12 features (see PROTOCOL_ONECLASS.md).

Phase 8 and Phase 12 train a two-class logistic regression, which learns what the
2019 training attacks look like. Phase 8's worst 2021 attack (A10, 35.8% EER) is one
it never saw. A one-class model instead describes bona fide speech only: a Gaussian
with shrinkage covariance in a PCA space fitted on the same 2019 views, scored by
negative Mahalanobis distance. It is fused with the two-class head as an extra
candidate. It reuses the features `phase12.py extract` already wrote: no new
extraction, no new download.

  select   judge one-class and fused candidates on 2019 dev (same rule as phase12.py)
  final    refit the winner on 2019 train+dev, only if it beats the Phase 12 winner
  eval     score ASVspoof 2021 LA once with that model (outputs in out/<mode>_oc)
  summary  results and phase12oc_report_<mode>.zip

Run after `phase12.py select`:  bash phases/phase12/run_oneclass.sh smoke|full
"""
import os
import sys
import json
import hashlib
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import phase12 as P  # noqa: E402

PCA_DIM = 256          # components kept before the Gaussian; fixed before any scoring
SHRINK = "ledoit-wolf"
WEIGHTS = (0.25, 0.5, 0.75)
OC_TAG = "_oc"


# ------------------------------------------------------------------ the one-class head (numpy scoring)
def fit_oc(F, y, layers, seed=0):
    """F: (n, L, 2D) float16, y: 1 = bona fide. PCA on all views (standardized), Gaussian on bona fide only."""
    from sklearn.covariance import LedoitWolf
    from sklearn.decomposition import PCA
    Z = F[:, layers, :].reshape(len(F), -1).astype(np.float32)
    mu = Z.mean(0); sd = Z.std(0) + 1e-6; Z -= mu; Z /= sd          # in place: the XLS-R stack is large
    k = int(min(PCA_DIM, Z.shape[0] - 1, Z.shape[1]))
    pca = PCA(n_components=k, svd_solver="randomized", random_state=seed).fit(Z)
    Zb = pca.transform(Z[y == 1])
    lw = LedoitWolf().fit(Zb)
    return {"kind": "oc_gauss", "layers": np.array(layers), "mu": mu.astype(np.float32), "sd": sd.astype(np.float32),
            "pmean": pca.mean_.astype(np.float32), "pcomp": pca.components_.astype(np.float32),
            "gmean": lw.location_.astype(np.float64), "prec": lw.precision_.astype(np.float64),
            "shrinkage": np.float64(lw.shrinkage_)}


def score_oc(M, F):
    """Higher = more bona fide: minus the squared Mahalanobis distance to the bona fide Gaussian."""
    layers = list(M["layers"])
    X = F[:, layers, :].reshape(len(F), -1).astype(np.float32)
    Z = ((X - M["mu"]) / M["sd"] - M["pmean"]) @ M["pcomp"].T
    D = Z.astype(np.float64) - M["gmean"]
    return -np.einsum("ij,jk,ik->i", D, M["prec"], D)


def fit_fused(F, y, layers, w, C=P.C_LR):
    """Two-class LR and the one-class Gaussian, each z-normalised on its own training scores, mixed with weight w on the one-class side."""
    lr = P.fit_head("lr", F, y, layers, C=C); oc = fit_oc(F, y, layers)
    m1, s1 = P.zfit(P.score_head(lr, F)); m2, s2 = P.zfit(score_oc(oc, F))
    M = {"kind": "lr_oc", "layers": np.array(layers), "w": np.float64(w), "z_lr": np.array([m1, s1]), "z_oc": np.array([m2, s2])}
    M.update({f"lr_{k}": v for k, v in lr.items() if k not in ("kind", "layers")})
    M.update({f"oc_{k}": v for k, v in oc.items() if k not in ("kind", "layers")})
    return M


def _part(M, prefix, kind):
    out = {"kind": kind, "layers": M["layers"]}
    out.update({k[len(prefix):]: v for k, v in M.items() if k.startswith(prefix)})
    return out


def score_any(M, F):
    k = str(M["kind"])
    if k == "oc_gauss":
        return score_oc(M, F)
    if k == "lr_oc":
        lr = _part(M, "lr_", "lr"); oc = _part(M, "oc_", "oc_gauss"); w = float(M["w"])
        a = (P.score_head(lr, F) - M["z_lr"][0]) / M["z_lr"][1]; b = (score_oc(oc, F) - M["z_oc"][0]) / M["z_oc"][1]
        return (1 - w) * a + w * b
    return _ORIG_SCORE_HEAD(M, F)


_ORIG_SCORE_HEAD = P.score_head


# ------------------------------------------------------------------ candidates on 2019 dev
def run_oc(F_tr, tr, F_dv, dv, layers, w):
    """Same protocol as phase12.run_candidate: full-train model and the leave-A05/A06-out model, z-normalised by their own training scores."""
    def fit(Ft, yt):
        return fit_oc(Ft, yt, layers) if w is None else fit_fused(Ft, yt, layers, w)
    M = fit(F_tr, tr["y"]); mu, sd = P.zfit(score_any(M, F_tr)); s = (score_any(M, F_dv) - mu) / sd
    lt = ~np.isin(tr["attack"], P.LOAO_TR); ld = ~np.isin(dv["attack"], P.LOAO_DV)
    M2 = fit(F_tr[lt], tr["y"][lt]); mu2, sd2 = P.zfit(score_any(M2, F_tr[lt])); s2 = (score_any(M2, F_dv[ld]) - mu2) / sd2
    return s, s2


def cmd_select(a):
    cfg = P.MODES[a.mode]; res = []; dv_ref = None
    P.log(f"one-class candidates on 2019 dev ({a.mode}); same score as phase12.py select")
    for front in P.FRONTS:
        tr = P.load_feats(a.mode, "train", front); dv = P.load_feats(a.mode, "dev", front)
        if dv_ref is None: dv_ref = dv
        for si in range(len(cfg["n_train"])):
            m = P.train_mask(a.mode, tr, si); rows = np.flatnonzero(m); T = {k: tr[k][m] for k in ("utt", "view", "y", "attack")}
            for sname, lay in P.SETS[front].items():
                Ft = P.rows_layers(tr[f"F_{front}"], rows, lay); Fd = P.rows_layers(dv[f"F_{front}"], np.arange(len(dv["y"])), lay)
                idx = list(range(len(lay)))
                for w in (None,) + WEIGHTS:
                    tag = "oc" if w is None else f"lr+oc w={w}"
                    name = f"{front} {sname} n{cfg['n_train'][si]} {tag}"
                    s, s2 = run_oc(Ft, T, Fd, dv, idx, w)
                    r = P.judge(name, s, s2, dv)
                    r.update(kind="oc" if w is None else "lr_oc", front=front, set=sname, layers=lay, size=si, w=w, n_views=int(m.sum()))
                    res.append(r)
                del Ft, Fd
        del tr
    ranked = sorted(res, key=lambda r: (round(r["score"], 4), P.COST[r["front"]]))
    base = os.path.join(P.out_dir(a.mode), "selection.json")
    bar = None; bar_name = None
    if os.path.isfile(base):
        sel = json.load(open(base)); bar = sel["ranked"][0]["score"]; bar_name = sel["ranked"][0]["name"]
    win = ranked[0]; beats = bar is None or win["score"] < bar
    json.dump(dict(mode=a.mode, winner=win["name"], phase12_winner=bar_name, phase12_score=bar, beats_phase12=beats, ranked=ranked),
              open(os.path.join(oc_dir(a.mode), "selection_oc.json"), "w"), indent=1, default=float)
    P.log(f"\nbest one-class candidate: {win['name']}  score {win['score']*100:.2f}")
    if bar is not None:
        P.log(f"Phase 12 winner: {bar_name}  score {bar*100:.2f}")
    if not beats:
        P.log("The one-class candidates do not beat the Phase 12 winner on 2019 dev: nothing new will be scored on 2021.")


def oc_dir(mode):
    d = os.path.join(HERE, "out", f"{mode}{OC_TAG}"); os.makedirs(d, exist_ok=True); return d


def cmd_final(a):
    sel = json.load(open(os.path.join(oc_dir(a.mode), "selection_oc.json"))); path = os.path.join(oc_dir(a.mode), "model12.npz")
    if not sel["beats_phase12"]:
        P.log("one-class did not beat the Phase 12 winner on 2019 dev: no model"); open(path + ".none", "w").write("not better on dev\n"); return
    win = sel["ranked"][0]; front = win["front"]; lay = win["layers"]
    tr = P.load_feats(a.mode, "train", front); dv = P.load_feats(a.mode, "dev", front); m = P.train_mask(a.mode, tr, win["size"])
    F = np.concatenate([P.rows_layers(tr[f"F_{front}"], np.flatnonzero(m), lay), P.rows_layers(dv[f"F_{front}"], np.arange(len(dv["y"])), lay)])
    y = np.concatenate([tr["y"][m], dv["y"]]); idx = list(range(len(lay)))
    M = fit_oc(F, y, idx) if win["w"] is None else fit_fused(F, y, idx, win["w"])
    mu, sd = P.zfit(score_any(M, F)); M["layers"] = np.array(lay); del F
    meta = dict(front=front, backbone=P.FRONTS[front][0], keep_layers=P.FRONTS[front][1], trim=P.TRIM, cap_s=P.CAP // P.SR, layers=lay,
                kind="single", head=str(M["kind"]), w=win["w"], pca_dim=PCA_DIM, z=[mu, sd], n_fit_views=int(len(y)),
                selection=dict(name=win["name"], score=win["score"]), note="fit on ASVspoof 2019 LA train+dev only")
    P.save_model(path, M, meta); P.log("wrote", path, hashlib.sha256(open(path, "rb").read()).hexdigest())


def _redirect():
    """Reuse phase12.py eval/summary unchanged, writing to out/<mode>_oc and scoring with the one-class heads."""
    P.out_dir = oc_dir
    P.score_head = score_any


def cmd_eval(a):
    _redirect(); P.cmd_eval(a)


def cmd_summary(a):
    import gzip
    import zipfile
    od = oc_dir(a.mode); L = [f"PHASE 12b (ONE-CLASS) SUMMARY ({a.mode})", ""]
    sp = os.path.join(od, "selection_oc.json")
    if os.path.isfile(sp):
        s = json.load(open(sp)); L.append("1. Selection on 2019 dev (lower score is better)")
        for r in s["ranked"][:8]:
            L.append(f"   {r['score']*100:6.2f}  {r['name']}")
        if s.get("phase12_score") is not None:
            L.append(f"   Phase 12 winner to beat: {s['phase12_score']*100:.2f}  {s['phase12_winner']}")
        L.append(f"   beats Phase 12 on dev: {s['beats_phase12']}")
    rp = os.path.join(od, "results.json")
    if os.path.isfile(rp):
        r = json.load(open(rp)); e = r.get("pooled_eer", float("nan"))
        L += ["", f"2. On 2021 LA ({r['n_scored']} trials): pooled EER {e*100:.2f}%"]
        tb = r.get("official", {})
        if tb.get("eer", {}).get("Pooled"):
            L.append(f"   official scorer: pooled EER {tb['eer']['Pooled'][-1]:.2f}%  min t-DCF {tb['tdcf'].get('Pooled', [float('nan')])[-1]:.4f}")
        if "per_codec_eer" in r: L.append("   per codec: " + ", ".join(f"{k} {v*100:.1f}" for k, v in r["per_codec_eer"].items()))
        if "per_attack_eer" in r: L.append("   per attack: " + ", ".join(f"{k} {v*100:.1f}" for k, v in sorted(r["per_attack_eer"].items(), key=lambda kv: -kv[1])))
        p = r.get("paired_vs_phase8")
        if p:
            L.append(f"   paired vs Phase 8 on {p['n']} trials: delta {p['delta']*100:+.2f} (95% CI {p['delta_ci95'][0]*100:+.2f} to {p['delta_ci95'][1]*100:+.2f})")
        if a.mode == "full" and "pooled_eer" in r:
            ok = r["pooled_eer"] < 0.1178 and p and p["delta_ci95"][1] < 0
            L += ["", "VERDICT: one-class " + ("BEATS" if ok else "does NOT beat") + " the 11.78% baseline."]
    elif os.path.exists(os.path.join(od, "model12.npz.none")):
        L += ["", "2. Not better than Phase 12 on 2019 dev; nothing new scored on 2021."]
    txt = "\n".join(L); print(txt); open(os.path.join(od, "SUMMARY.txt"), "w").write(txt + "\n")
    z = os.path.join(HERE, f"phase12oc_report_{a.mode}.zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as Z:
        for n in sorted(os.listdir(od)):
            p_ = os.path.join(od, n)
            if n.endswith((".json", ".txt", ".npz")) and n != "scores_raw.txt":
                if n == "scores_final.txt":
                    with open(p_, "rb") as f: Z.writestr("scores_final.txt.gz", gzip.compress(f.read()))
                else:
                    Z.write(p_, n)
    print("\nUpload this file to the chat:", z)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["select", "final", "eval", "summary"])
    ap.add_argument("--mode", choices=list(P.MODES), default="smoke"); ap.add_argument("--tar", default="")
    a = ap.parse_args()
    {"select": cmd_select, "final": cmd_final, "eval": cmd_eval, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
