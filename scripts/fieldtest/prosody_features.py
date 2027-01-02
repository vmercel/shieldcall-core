"""Prosody feature extraction, copied from the Dec 24 real audio
package code/features.py (prosody, trim_silence, _f0_contour).
Numpy and scipy only. Ported 2027-01-02 with the prosody
logistic weights in weights/prosody_model.json.
"""
import numpy as np
from scipy.signal import find_peaks, medfilt

SR = 16000


def _frame(x, win, hop):
    if len(x) < win:
        x = np.pad(x, (0, win - len(x)))
    n = 1 + (len(x) - win) // hop
    idx = np.arange(n)[:, None] * hop + np.arange(win)[None, :]
    return x[idx]


def trim_silence(x, sr=SR, thresh_db=-40.0):
    """Cut leading/trailing 20 ms frames below thresh_db of loudest frame."""
    if len(x) == 0:
        return x
    win = int(0.020 * sr)
    hop = int(0.010 * sr)
    n = max(1, 1 + (len(x) - win) // hop) if len(x) >= win else 1
    idx = np.arange(n)[:, None] * hop + np.arange(win)[None, :]
    idx = np.minimum(idx, len(x) - 1)
    frames = x[idx]
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    peak = rms.max()
    if peak <= 0:
        return x
    above = np.where(20 * np.log10(rms / peak + 1e-12) >= thresh_db)[0]
    if len(above) == 0:
        return x
    start = int(above[0] * hop)
    end = int(min(len(x), above[-1] * hop + win))
    return x[start:end]


PROSODY_NAMES = [
    "log_duration", "duration_s", "trim_ratio",
    "f0_semitone_mean", "f0_semitone_std", "f0_semitone_range90",
    "f0_semitone_slope", "f0_semitone_iqr", "f0_median_hz_log",
    "voiced_fraction", "f0_conf_mean", "octave_jump_rate",
    "energy_db_std", "energy_db_range90", "energy_db_slope",
    "energy_db_iqr",
    "pause_count_per_s", "pause_mean_s", "pause_max_s", "pause_ratio",
    "speech_ratio",
    "syllable_count_log", "syllable_rate", "syllable_rate_speech",
    "spectral_tilt", "band_ratio_low_high_db", "spectral_centroid_log",
    "zero_crossing_rate",
]
# content proxies: indices into PROSODY_NAMES usable as alignment predictors
CONTENT_IDX = [PROSODY_NAMES.index(n) for n in
               ("log_duration", "syllable_count_log", "syllable_rate")]
# prosody targets predicted from content in the alignment channel
ALIGN_TARGET_IDX = [PROSODY_NAMES.index(n) for n in (
    "f0_semitone_std", "f0_semitone_range90", "f0_semitone_slope",
    "energy_db_std", "energy_db_range90", "pause_ratio", "pause_mean_s",
    "voiced_fraction", "spectral_tilt", "band_ratio_low_high_db")]


def _f0_contour(x, sr=SR):
    """Autocorrelation F0, 1024-sample window, 10 ms hop, 60-400 Hz.
    Adaptive voicing gate: frame RMS within 40 dB of the utterance 95th
    percentile frame RMS (absolute gates lose quiet files) and normalised
    ACF peak > 0.45. Returns f0_hz (0=unvoiced), conf, frame_rms_db_rel."""
    win, hop = 1024, int(0.010 * sr)
    frames = _frame(x.astype(np.float64), win, hop)
    frames = frames - frames.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    ref = np.percentile(rms, 95) if len(rms) else 1.0
    rms_db_rel = 20 * np.log10(rms / max(ref, 1e-12) + 1e-12)
    spec = np.fft.rfft(frames, n=2048, axis=1)
    acf = np.fft.irfft(spec * np.conj(spec), n=2048, axis=1)[:, :win]
    acf0 = np.maximum(acf[:, 0], 1e-12)
    nacf = acf / acf0[:, None]
    min_lag, max_lag = int(sr / 400), int(sr / 60)
    seg = nacf[:, min_lag:max_lag + 1]
    lag = np.argmax(seg, axis=1) + min_lag
    conf = seg[np.arange(len(seg)), lag - min_lag]
    # parabolic interpolation on the ACF peak
    lag_f = lag.astype(np.float64)
    interior = (lag > min_lag) & (lag < max_lag)
    if interior.any():
        a = nacf[interior, lag[interior] - 1]
        b = nacf[interior, lag[interior]]
        c = nacf[interior, lag[interior] + 1]
        denom = a - 2 * b + c
        shift = np.where(np.abs(denom) > 1e-9, 0.5 * (a - c) / np.where(denom == 0, 1, denom), 0.0)
        lag_f[interior] += np.clip(shift, -1, 1)
    voiced = (conf > 0.45) & (rms_db_rel > -40.0)
    f0 = np.where(voiced, sr / np.maximum(lag_f, 1.0), 0.0)
    return f0, conf, rms_db_rel, rms


def prosody(x_trim, x_orig_len, sr=SR):
    """Prosody + content-proxy vector (len PROSODY_NAMES), float32.
    x_trim is the silence-trimmed waveform."""
    dur = len(x_trim) / sr
    orig_dur = x_orig_len / sr
    f0, conf, rms_db_rel, _ = _f0_contour(x_trim, sr)
    voiced = f0 > 0
    voiced_fraction = float(voiced.mean()) if len(f0) else 0.0
    if voiced.sum() >= 5:
        st_raw = 12 * np.log2(f0[voiced] / 100.0)
        # median-smooth the voiced semitone sequence to cut octave errors
        st = medfilt(st_raw, kernel_size=5) if len(st_raw) >= 5 else st_raw
        t = np.where(voiced)[0] * 0.010
        slope = float(np.polyfit(t - t.mean(), st, 1)[0]) if len(st) > 2 else 0.0
        jumps = np.abs(np.diff(st_raw)) > 6.0
        f0_feats = [float(st.mean()), float(st.std()),
                    float(np.percentile(st, 95) - np.percentile(st, 5)),
                    slope,
                    float(np.percentile(st, 75) - np.percentile(st, 25)),
                    float(np.log(np.median(f0[voiced])))]
        jump_rate = float(jumps.mean()) if len(jumps) else 0.0
    else:
        f0_feats = [0.0] * 6
        jump_rate = 0.0
    conf_mean = float(conf[voiced].mean()) if voiced.any() else 0.0

    # energy contour (10 ms hop, relative dB)
    e = rms_db_rel
    if len(e) > 2:
        tt = np.arange(len(e)) * 0.010
        e_slope = float(np.polyfit(tt - tt.mean(), e, 1)[0])
        e_feats = [float(e.std()),
                   float(np.percentile(e, 95) - np.percentile(e, 5)),
                   e_slope,
                   float(np.percentile(e, 75) - np.percentile(e, 25))]
    else:
        e_feats = [0.0] * 4

    # pauses: frames below -35 dB rel p95, internal runs >= 200 ms
    speech = e > -35.0
    speech_ratio = float(speech.mean()) if len(speech) else 0.0
    pause_durs = []
    if speech.any():
        first, last = np.argmax(speech), len(speech) - np.argmax(speech[::-1])
        run = 0
        for s in speech[first:last]:
            if not s:
                run += 1
            else:
                if run >= 20:
                    pause_durs.append(run * 0.010)
                run = 0
        if run >= 20:
            pause_durs.append(run * 0.010)
    pause_ratio = float(sum(pause_durs) / dur) if dur > 0 else 0.0
    pause_feats = [len(pause_durs) / max(dur, 1e-6),
                   float(np.mean(pause_durs)) if pause_durs else 0.0,
                   float(np.max(pause_durs)) if pause_durs else 0.0,
                   pause_ratio, speech_ratio]

    # syllable nuclei proxy: peaks in smoothed relative log-energy
    if len(e) >= 25:
        sm = np.convolve(e, np.ones(5) / 5, mode="same")
        peaks, _ = find_peaks(sm, distance=12, prominence=2.0)
        peaks = peaks[speech[peaks]] if len(peaks) else peaks
        n_syll = len(peaks)
    else:
        n_syll = 0
    speech_dur = max(dur * speech_ratio, 1e-6)
    syll_feats = [float(np.log1p(n_syll)), n_syll / max(dur, 1e-6),
                  n_syll / speech_dur]

    # spectral tilt / band ratio / centroid from 512-point frames
    frames = _frame(x_trim.astype(np.float64), 512, 160) * np.hamming(512)
    power = np.abs(np.fft.rfft(frames, n=512, axis=1)) ** 2 + 1e-12
    freqs = np.fft.rfftfreq(512, 1 / sr)
    mean_power = power.mean(axis=0)
    band = (freqs >= 100) & (freqs <= 7500)
    tilt = float(np.polyfit(np.log(freqs[band]), np.log(mean_power[band]), 1)[0])
    low = mean_power[(freqs >= 100) & (freqs < 1000)].sum()
    high = mean_power[freqs >= 4000].sum()
    band_ratio = float(10 * np.log10(low / max(high, 1e-12)))
    centroid = float((freqs * mean_power).sum() / mean_power.sum())
    zcr = float(np.mean(np.abs(np.diff(np.sign(x_trim))) > 0)) if len(x_trim) > 1 else 0.0

    vec = ([float(np.log(max(dur, 1e-6))), float(dur),
            float(dur / max(orig_dur, 1e-6))]
           + f0_feats + [voiced_fraction, conf_mean, jump_rate]
           + e_feats + pause_feats + syll_feats
           + [tilt, band_ratio, float(np.log(max(centroid, 1.0))), zcr])
    assert len(vec) == len(PROSODY_NAMES), (len(vec), len(PROSODY_NAMES))
    return np.asarray(vec, dtype=np.float32)


