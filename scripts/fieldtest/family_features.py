"""Hand-built liveness/deepfake feature extractor. Pure numpy/scipy.

One call takes a mono waveform (a live chunk, 1 to 10 s, 16 kHz) and
returns a fixed-length float32 vector plus FEATURE_NAMES. Every feature
is a scalar a live system could track per chunk. Families: log-mel and
LFCC-style cepstra, spectral shape, band ratios, modulation spectrum,
F0/prosody, energy dynamics (mic movement), phase, glottal/tilt,
background/echo, pause/breath.
"""
from __future__ import annotations
import numpy as np
from scipy.signal import stft

SR = 16000
EPS = 1e-12

def _stats(prefix, v, out, names):
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        vals = [0.0] * 5
    else:
        vals = [v.mean(), v.std(), np.percentile(v, 10), np.percentile(v, 90),
                np.mean(np.abs(np.diff(v))) if v.size > 1 else 0.0]
    for s, val in zip(["mean", "std", "p10", "p90", "dabs"], vals):
        names.append(f"{prefix}_{s}"); out.append(float(val))

def _mel_fb(nfilt=26, nfft=512, sr=SR):
    lo, hi = 20.0, sr / 2
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    inv = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = inv(np.linspace(mel(lo), mel(hi), nfilt + 2))
    bins = np.floor((nfft + 1) * pts / sr).astype(int)
    fb = np.zeros((nfilt, nfft // 2 + 1))
    for i in range(nfilt):
        a, b, c = bins[i], bins[i + 1], bins[i + 2]
        for j in range(a, b):
            if b > a: fb[i, j] = (j - a) / (b - a)
        for j in range(b, c):
            if c > b: fb[i, j] = (c - j) / (c - b)
    return fb

def _lin_fb(nfilt=24, nfft=512, sr=SR):
    pts = np.linspace(20, sr / 2, nfilt + 2)
    bins = np.floor((nfft + 1) * pts / sr).astype(int)
    fb = np.zeros((nfilt, nfft // 2 + 1))
    for i in range(nfilt):
        a, b, c = bins[i], bins[i + 1], bins[i + 2]
        for j in range(a, b):
            if b > a: fb[i, j] = (j - a) / (b - a)
        for j in range(b, c):
            if c > b: fb[i, j] = (c - j) / (c - b)
    return fb

MEL = _mel_fb(); LIN = _lin_fb()
FREQS = np.fft.rfftfreq(512, 1 / SR)

def extract(x, sr=SR):
    x = np.asarray(x, dtype=np.float64).ravel()
    if sr != SR:  # simple resample by interpolation, screening grade
        n = int(len(x) * SR / sr)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
    if len(x) < 1600:
        x = np.pad(x, (0, 1600 - len(x)))
    x = x - x.mean()
    peak = np.max(np.abs(x)) + EPS
    xn = x / peak
    out, names = [], []

    f, t, Z = stft(xn, SR, window="hann", nperseg=512, noverlap=512 - 160,
                   nfft=512, boundary=None, padded=False)
    mag = np.abs(Z) + EPS            # (257, T)
    power = mag ** 2
    logmag = np.log(mag)
    T = mag.shape[1]
    frame_rms = np.sqrt(np.mean(power, axis=0) + EPS)
    rms_db = 20 * np.log10(frame_rms + EPS)
    speech = rms_db > (np.percentile(rms_db, 20) + 12)

    # --- log-mel band stats: 26 x 5 = 130
    mel_e = np.log(MEL @ power + EPS)
    for i in range(26):
        _stats(f"mel{i:02d}", mel_e[i], out, names)
    # --- LFCC-style cepstra: DCT-II of log linear filterbank, 20 x 3
    lin_e = np.log(LIN @ power + EPS)
    k = np.arange(20)[:, None]; n = np.arange(24)[None, :]
    dct = np.cos(np.pi * k * (2 * n + 1) / (2 * 24))
    cep = dct @ lin_e
    for i in range(20):
        v = cep[i]
        for s, val in zip(["mean", "std", "dabs"],
                          [v.mean(), v.std(), np.mean(np.abs(np.diff(v)))]):
            names.append(f"lfcc{i:02d}_{s}"); out.append(float(val))
    # cepstral delta-delta energy
    for i in range(0, 20, 4):
        names.append(f"lfcc{i:02d}_ddabs")
        out.append(float(np.mean(np.abs(np.diff(cep[i], 2)))) if T > 2 else 0.0)

    # --- spectral shape per frame, aggregated x5
    pnorm = power / (power.sum(0, keepdims=True) + EPS)
    centroid = (FREQS[:, None] * pnorm).sum(0)
    bw = np.sqrt(((FREQS[:, None] - centroid[None, :]) ** 2 * pnorm).sum(0))
    cum = np.cumsum(pnorm, axis=0)
    roll85 = FREQS[np.argmax(cum >= 0.85, axis=0)]
    roll95 = FREQS[np.argmax(cum >= 0.95, axis=0)]
    flatness = np.exp(np.mean(logmag, 0)) / (np.mean(mag, 0) + EPS)
    entropy = -(pnorm * np.log(pnorm + EPS)).sum(0)
    crest = mag.max(0) / (np.sqrt(np.mean(power, 0)) + EPS)
    # spectral slope via linear fit on mean log spectrum in 2 ranges
    flux = np.sqrt(np.mean(np.diff(logmag, axis=1) ** 2, axis=0)) if T > 1 else np.zeros(1)
    zcr = np.mean(np.abs(np.diff(np.signbit(xn).astype(float)))) 
    for nm, v in [("centroid", centroid), ("bandwidth", bw), ("roll85", roll85),
                  ("roll95", roll95), ("flatness", flatness), ("spec_entropy", entropy),
                  ("spec_crest", crest), ("flux", flux), ("rms_db", rms_db)]:
        _stats(nm, v, out, names)
    names.append("zcr"); out.append(float(zcr))

    mean_logspec = logmag.mean(1)
    for nm, lo, hi in [("tilt_0_1k", 0, 1000), ("tilt_1_4k", 1000, 4000),
                       ("tilt_4_8k", 4000, 8000), ("tilt_0_8k", 0, 8000)]:
        m = (FREQS >= lo) & (FREQS < hi)
        slope = np.polyfit(FREQS[m] / 1000, mean_logspec[m], 1)[0]
        names.append(nm); out.append(float(slope))
    # alpha ratio, Hammarberg index proxies
    e = lambda lo, hi: power[(FREQS >= lo) & (FREQS < hi)].mean()
    names += ["alpha_ratio", "hammarberg", "hf_ratio_4k", "hf_ratio_6k", "lf_ratio_300"]
    out += [float(10*np.log10((e(50,1000)+EPS)/(e(1000,5000)+EPS))),
            float(10*np.log10((e(0,2000)+EPS)/(e(2000,5000)+EPS))),
            float(e(4000,8000)/(e(0,8000)+EPS)), float(e(6000,8000)/(e(0,8000)+EPS)),
            float(e(0,300)/(e(0,8000)+EPS))]

    # --- band energy ratios, 8 bands x mean/std
    bands = [(0,300),(300,600),(600,1200),(1200,2000),(2000,3000),(3000,4500),(4500,6000),(6000,8000)]
    tot = power.sum(0) + EPS
    for i,(lo,hi) in enumerate(bands):
        r = power[(FREQS>=lo)&(FREQS<hi)].sum(0)/tot
        names += [f"band{i}_ratio_mean", f"band{i}_ratio_std"]
        out += [float(r.mean()), float(r.std())]

    # --- modulation spectrum of subband envelopes, 4 bands x 5 mod bands
    mod_bands = [(0.5,2),(2,4),(4,8),(8,16),(16,32)]
    hop_s = 160/SR
    for bi,(lo,hi) in enumerate([(0,1000),(1000,2000),(2000,4000),(4000,8000)]):
        env = np.log(power[(FREQS>=lo)&(FREQS<hi)].sum(0)+EPS)
        env = env - env.mean()
        spec = np.abs(np.fft.rfft(env*np.hanning(len(env))))**2
        mf = np.fft.rfftfreq(len(env), hop_s)
        for mi,(mlo,mhi) in enumerate(mod_bands):
            names.append(f"mod_b{bi}_m{mi}")
            out.append(float(np.log(spec[(mf>=mlo)&(mf<mhi)].sum()+EPS)))

    # --- F0 by FFT autocorrelation on 40 ms frames, hop 10 ms (subsample frames)
    win, hop = 640, 160
    starts = np.arange(0, max(1, len(xn)-win), hop*2)  # 20 ms hop for cost
    f0s, hnrs = [], []
    for s in starts:
        seg = xn[s:s+win]*np.hanning(win)
        if np.sqrt(np.mean(seg**2)) < 0.01:
            continue
        ac = np.fft.irfft(np.abs(np.fft.rfft(seg, 2048))**2)[:win]
        if ac[0] <= EPS: continue
        ac = ac/ac[0]
        lo, hi = SR//400, SR//60
        lag = lo + int(np.argmax(ac[lo:hi]))
        if ac[lag] > 0.3:
            f0s.append(SR/lag); hnrs.append(ac[lag])
    f0s = np.array(f0s); hnrs = np.array(hnrs)
    if len(f0s) >= 5:
        lf = np.log2(f0s)
        d = np.abs(np.diff(lf))
        names += ["f0_median","f0_log_std","f0_log_iqr","f0_range","f0_dabs",
                  "f0_jitter","f0_slope","voiced_frac","hnr_mean","hnr_std"]
        out += [float(np.median(f0s)), float(lf.std()),
                float(np.percentile(lf,75)-np.percentile(lf,25)),
                float(np.percentile(lf,95)-np.percentile(lf,5)),
                float(d.mean()), float(np.mean(d>0.02)),
                float(np.polyfit(np.arange(len(lf)), lf, 1)[0]*len(lf)),
                float(len(f0s)/max(1,len(starts))),
                float(hnrs.mean()), float(hnrs.std())]
    else:
        names += ["f0_median","f0_log_std","f0_log_iqr","f0_range","f0_dabs",
                  "f0_jitter","f0_slope","voiced_frac","hnr_mean","hnr_std"]
        out += [0.0]*10

    # --- energy dynamics / mic movement / pauses
    k = min(51, T)
    smooth = np.convolve(rms_db, np.ones(k)/k, mode="same")[:T]
    sp = speech if speech.sum() > 5 else np.ones(T, bool)
    names += ["mic_gain_std","mic_gain_range","mic_gain_slope","rms_dyn_range",
              "crest_factor","pause_frac","pause_count_rate","pause_dur_mean",
              "speech_seg_dur_mean","onset_rate","energy_peak_rate","shimmer",
              "rms_dabs","rms_db_p5","snr_proxy"]
    # pause segments
    inv = ~speech
    segs, cur = [], 0
    for v in inv:
        cur = cur+1 if v else 0
        if not v and cur == 0 and segs is not None: pass
    # simpler segment lengths
    def seg_lens(mask):
        lens, c = [], 0
        for v in mask:
            if v: c += 1
            elif c: lens.append(c); c = 0
        if c: lens.append(c)
        return np.array(lens, dtype=float)*hop_s
    pl, sl = seg_lens(inv), seg_lens(speech)
    dur = len(xn)/SR
    env_pk = (rms_db[1:-1] > rms_db[:-2]) & (rms_db[1:-1] > rms_db[2:]) & speech[1:-1]
    out += [float(smooth[sp].std()), float(np.percentile(smooth[sp],95)-np.percentile(smooth[sp],5)),
            float(np.polyfit(np.arange(T), smooth, 1)[0]*T),
            float(np.percentile(rms_db,95)-np.percentile(rms_db,5)),
            float(peak/(np.sqrt(np.mean(x**2))+EPS)),
            float(inv.mean()), float(len(pl)/dur),
            float(pl.mean()) if len(pl) else 0.0,
            float(sl.mean()) if len(sl) else 0.0,
            float(np.sum(np.diff(speech.astype(int))==1)/dur),
            float(env_pk.sum()/dur),
            float(np.mean(np.abs(np.diff(rms_db[sp])))) if sp.sum()>2 else 0.0,
            float(np.mean(np.abs(np.diff(rms_db)))),
            float(np.percentile(rms_db,5)),
            float(np.percentile(rms_db,90)-np.percentile(rms_db,10))]

    # --- phase features
    phase = np.angle(Z)
    if T > 2:
        dphase = np.angle(np.exp(1j*np.diff(phase, axis=1)))
        # expected advance per bin
        exp_adv = 2*np.pi*FREQS[:,None]*hop_s
        dev = np.angle(np.exp(1j*(dphase-exp_adv)))
        for nm, lo, hi in [("phase_dev_0_1k",0,1000),("phase_dev_1_4k",1000,4000),
                           ("phase_dev_4_8k",4000,8000)]:
            m=(FREQS>=lo)&(FREQS<hi)
            names += [nm+"_mean", nm+"_std"]
            out += [float(np.abs(dev[m]).mean()), float(dev[m].std())]
        # group delay proxy: phase slope across frequency
        gd = -np.diff(np.unwrap(phase, axis=0), axis=0)
        names += ["group_delay_std","group_delay_dabs"]
        out += [float(np.std(gd)), float(np.mean(np.abs(np.diff(gd,axis=1))))]
    else:
        names += ["phase_dev_0_1k_mean","phase_dev_0_1k_std","phase_dev_1_4k_mean",
                  "phase_dev_1_4k_std","phase_dev_4_8k_mean","phase_dev_4_8k_std",
                  "group_delay_std","group_delay_dabs"]
        out += [0.0]*8

    # --- background, echo, breath in pauses
    noise_spec = power[:, inv].mean(1) if inv.sum() > 3 else power.mean(1)
    names += ["noise_flatness","noise_hf_ratio","pause_lf_ratio","pause_rms_std",
              "echo_ac_50_150","echo_ac_150_300","decay_slope"]
    nf = np.exp(np.mean(np.log(noise_spec+EPS)))/(np.mean(noise_spec)+EPS)
    out += [float(nf),
            float(noise_spec[FREQS>=4000].sum()/(noise_spec.sum()+EPS)),
            float(noise_spec[FREQS<500].sum()/(noise_spec.sum()+EPS)),
            float(rms_db[inv].std()) if inv.sum()>3 else 0.0]
    # envelope autocorrelation at echo lags (frames of 10 ms)
    env = rms_db - rms_db.mean()
    ac = np.correlate(env, env, "full")[len(env)-1:]
    ac = ac/(ac[0]+EPS)
    out += [float(np.max(np.abs(ac[5:15]))) if len(ac)>15 else 0.0,
            float(np.max(np.abs(ac[15:30]))) if len(ac)>30 else 0.0]
    # decay after loudest frame
    pk = int(np.argmax(rms_db))
    tail = rms_db[pk:pk+50]
    out.append(float(np.polyfit(np.arange(len(tail)), tail, 1)[0]) if len(tail)>5 else 0.0)

    # --- formant proxies: peaks of smoothed mean spectrum
    ms = np.convolve(mean_logspec, np.ones(9)/9, mode="same")
    peaks = [i for i in range(5, len(ms)-5)
             if ms[i] == ms[i-5:i+6].max() and 200 < FREQS[i] < 4000]
    peaks = sorted(peaks, key=lambda i: -ms[i])[:3]
    pf = sorted(FREQS[p] for p in peaks)
    while len(pf) < 3: pf.append(0.0)
    names += ["formant1","formant2","formant3","formant_spread"]
    out += [float(pf[0]), float(pf[1]), float(pf[2]), float(pf[2]-pf[0])]

    return np.array(out, dtype=np.float32), names

FEATURE_NAMES = None
def feature_names():
    global FEATURE_NAMES
    if FEATURE_NAMES is None:
        rng = np.random.default_rng(0)
        _, FEATURE_NAMES = extract(rng.normal(0, 0.1, SR*2))
    return FEATURE_NAMES

def mulaw_roundtrip(x, sr=SR):
    """G.711 mu-law at 8 kHz, back to 16 kHz. Numpy exact quantiser."""
    x8 = x[::2].astype(np.float64)
    mu = 255.0
    y = np.sign(x8)*np.log1p(mu*np.abs(np.clip(x8,-1,1)))/np.log1p(mu)
    q = np.round((y+1)/2*255)/255*2-1
    z = np.sign(q)*(np.expm1(np.abs(q)*np.log1p(mu))/mu)
    return np.repeat(z, 2).astype(np.float32)

def alaw_roundtrip(x, sr=SR):
    x8 = np.clip(x[::2].astype(np.float64), -1, 1); A = 87.6
    ax = np.abs(x8)
    y = np.where(ax < 1/A, A*ax/(1+np.log(A)),
                 (1+np.log(A*ax))/(1+np.log(A)))*np.sign(x8)
    q = np.round((y+1)/2*255)/255*2-1
    aq = np.abs(q)
    z = np.where(aq < 1/(1+np.log(A)), aq*(1+np.log(A))/A,
                 np.exp(aq*(1+np.log(A))-1)/A)*np.sign(q)
    return np.repeat(z, 2).astype(np.float32)
