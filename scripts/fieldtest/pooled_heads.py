"""wav2vec2-base pooled features and the B0 head.

Ported 2027-01-02 from shieldcall-superior loop/field score_v3.py
PooledHeads, cut down to what the frozen v9 field scorer uses:
layers 1 to 4, mean and std pooling per layer, B0 logistic head.
Head weights in weights/b0_head.npz, extracted from the sprint 1
models file. Needs torch and transformers, so this runs under a
python that has them (see run_demo.sh), not the core venv.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault(
    "HF_HOME",
    os.path.expanduser("~/workspace/ieee-sp-alignment-tta-real-audio/.hf-cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")


class PooledHeads:
    def __init__(self, threads=4):
        import torch
        from transformers import AutoModel
        self.torch = torch
        torch.set_num_threads(threads)
        self.base = AutoModel.from_pretrained(
            "facebook/wav2vec2-base").eval()
        self._caps = []
        for layer in self.base.encoder.layers[:4]:
            layer.register_forward_hook(
                lambda mod, inp, out: self._caps.append(out))
        self.m = np.load(os.path.join(HERE, "weights", "b0_head.npz"))

    def pooled(self, waves):
        """(n, 6144) layers 1 to 4 mean and std pooled, layer order."""
        torch = self.torch
        out = []
        with torch.inference_mode(), torch.autocast(
                "cpu", dtype=torch.bfloat16):
            for b in range(0, len(waves), 32):
                part = waves[b:b + 32]
                embs = []
                for w in part:
                    w = np.asarray(w, dtype=np.float32)
                    w = (w - w.mean()) / (w.std() + 1e-6)
                    h = self.base.feature_extractor(
                        torch.from_numpy(w)[None]).transpose(1, 2)
                    h, _ = self.base.feature_projection(h)
                    embs.append(h[0])
                t_max = max(e.shape[0] for e in embs)
                x = torch.zeros(len(embs), t_max, 768)
                am = torch.zeros(len(embs), t_max, dtype=torch.bool)
                for i, e in enumerate(embs):
                    x[i, :e.shape[0]] = e
                    am[i, :e.shape[0]] = True
                self._caps = []
                self.base.encoder(x, attention_mask=am)
                flens = torch.tensor([e.shape[0] for e in embs],
                                     dtype=torch.float32)
                mask = (torch.arange(t_max)[None, :]
                        < flens[:, None]).float()[:, :, None]
                cnt = mask.sum(dim=1)
                feats = []
                for h in self._caps:
                    mean = (h * mask).sum(dim=1) / cnt
                    var = (((h - mean[:, None, :]) ** 2)
                           * mask).sum(dim=1) / cnt
                    feats.append(torch.cat(
                        [mean, torch.sqrt(torch.clamp(var, min=0))],
                        dim=1))
                out.append(torch.cat(feats, dim=1).float().numpy())
        return np.vstack(out).astype(np.float32)

    def scores(self, waves):
        f = self.pooled(waves)
        m = self.m
        xb = (f[:, :6144] - m["B0_mu"]) / m["B0_sd"]
        return {"score_b0": xb @ m["B0_coef"] + m["B0_intercept"][0]}
