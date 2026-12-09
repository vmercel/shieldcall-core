#!/usr/bin/env python3
"""Offline check of phase13.py's train and select steps: a small random wav2vec2 and synthetic views.

It proves the code runs end to end (pooling masks, layer mix, resumable checkpoints, LOAO split,
the Phase 12 judge). It says nothing about EER: the real run needs the 2019 data and wav2vec2-base.
"""
import os
import shutil
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import phase13 as T  # noqa: E402


def tiny():
    from transformers import Wav2Vec2Config, Wav2Vec2Model
    cfg = Wav2Vec2Config(hidden_size=32, num_hidden_layers=6, num_attention_heads=2, intermediate_size=64,
                         conv_dim=(32, 32, 32), conv_kernel=(10, 8, 4), conv_stride=(5, 4, 2), num_conv_pos_embeddings=16,
                         num_conv_pos_embedding_groups=4, do_stable_layer_norm=False, feat_extract_norm="group")
    return Wav2Vec2Model(cfg)


def synth(split, n, rng):
    """Bona fide = noisy low tones, spoof = noisy high tones; variable lengths; attacks as in 2019 LA."""
    atks = ["A01", "A02", "A03", "A04", "A05", "A06"]; views = ["clean_16k", "g711_ulaw", "amr_nb_12k2"] + (["opus_wb_24k"] if split == "dev" else [])
    items = []
    for i in range(n):
        y = int(i % 2 == 0); atk = "bonafide" if y else atks[i % 6]; utt = f"{split}{i:04d}"
        for v in views:
            L = int(rng.randint(8000, 24000)); t = np.arange(L) / 16000
            f = rng.uniform(150, 300) if y else rng.uniform(900, 1400)
            x = 0.3 * np.sin(2 * np.pi * f * t) + 0.05 * rng.randn(L)
            items.append((utt, v, x.astype(np.float32), y, atk))
    return items


def main():
    T.MODES["smoke"].update(epochs=2, batch=8)
    shutil.rmtree(T.work_dir("smoke"), ignore_errors=True); shutil.rmtree(T.out_dir("smoke"), ignore_errors=True)
    wd = os.path.join(T.work_dir("smoke"), "views"); os.makedirs(wd)
    rng = np.random.RandomState(0)
    for split, n in (("train", 48), ("dev", 60)):
        it = synth(split, n, rng); h = len(it) // 2
        T.save_part(os.path.join(wd, f"{split}_part0000.npz"), it[:h]); T.save_part(os.path.join(wd, f"{split}_part0001.npz"), it[h:])
    a = types.SimpleNamespace(mode="smoke", run="full", tar="")
    T.cmd_train(a, base_factory=tiny)
    a.run = "loao"; T.cmd_train(a, base_factory=tiny)
    a.run = "full"; T.cmd_train(a, base_factory=tiny)                     # resume: checkpoint already at the last epoch
    T.cmd_select(a, base_factory=tiny); T.cmd_summary(a)
    import json
    r = json.load(open(os.path.join(T.out_dir("smoke"), "selection13.json")))["candidate"]
    print("\nOFFLINE SMOKE OK" if r["clean"] < 0.25 else "\nOFFLINE SMOKE: runs, but did not learn the toy task")


if __name__ == "__main__":
    main()
