"""
CS568 Term Project: Stress or Excitement? Separating stress-like from happy speech across speakers and recordings

Setup (once):        pip install numpy scipy matplotlib scikit-learn torch
Run everything:      python stress_detection.py all        (all steps in order; takes hours)
                     If it stops, run it again: finished steps are skipped. To start over, delete results/
Run one step:        python stress_detection.py download   (CREMA-D audio, ~606 MB, only once)
                     python stress_detection.py 1          (step 1: labels and splits)
                     python stress_detection.py 2          (step 2: features, writes features.npz)
                     python stress_detection.py 3          (step 3: GMM and SVM baselines)
                     python stress_detection.py 4          (step 4: CNN-BiGRU, needs torch)
                     python stress_detection.py 5          (step 5: stress or arousal? the happy test)
                     python stress_detection.py 6          (step 6: when does speaker overlap inflate the score?)
                     python stress_detection.py 7          (step 7: the proposed system)
                     python stress_detection.py 8          (step 8: robustness: loudness, new sentences, women and men)
                     python stress_detection.py 9          (step 9: external test on RAVDESS, download the zip first)
                     python stress_detection.py 10         (step 10: is background noise the reason? also needs the zip)
                     python stress_detection.py 11         (step 11: confirmation test on EARS, all rules fixed before)
                     python stress_detection.py 12         (step 12: do wav2vec 2.0 and WavLM make the same mistakes?
                                                            needs once: pip install transformers)
                     python stress_detection.py interface  (trains the model of the demo page, index.html)
PNG instead of screen: python stress_detection.py 1 --save  (into figures/)
What a step prints is also written to results/, for example results/step1.txt

Data: CREMA-D (Cao et al., 2014), https://github.com/CheyneyComputerScience/CREMA-D
      RAVDESS speech (Livingstone & Russo, 2018), https://zenodo.org/records/1188976
      (steps 9 and 10: download Audio_Speech_Actors_01-24.zip in the browser, put it next to this file, do not unzip)
      EARS (Richter et al., 2024), https://github.com/facebookresearch/ears_dataset (step 11 reads what it needs)
"""
import csv
import ctypes
import hashlib
import io
import os
import subprocess
import sys
import time
import urllib.request
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import repeat

import numpy as np
import matplotlib

SAVE = "--save" in sys.argv
if SAVE:
    matplotlib.use("Agg")          # run without a screen
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from scipy import signal, stats
from scipy.io import wavfile
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.svm import SVC

plt.rcParams.update({"font.size": 13, "lines.linewidth": 2,
                     "axes.grid": True, "axes.axisbelow": True, "figure.figsize": (11, 7)})

WAV_DIR = "AudioWAV"
REPO = "CheyneyComputerScience/CREMA-D/1658cd342dff90010aa843eaeebd53610a08b1dc"    # fixed version of the data


def show(name):
    """Open the figure on screen (or write it as PNG with --save)."""
    plt.tight_layout()
    if SAVE:
        os.makedirs("figures", exist_ok=True)
        plt.savefig(f"figures/{name}.png", dpi=150)
        plt.close("all")
    else:
        plt.show()


# ---------------------------------------------------------------------------
# CONVENTION
#   file name: 1001_DFA_ANG_XX.wav = speaker _ sentence _ emotion _ intensity
#   label y:   1 = stress-like (high arousal, negative valence): anger, fear
#              0 = not stress-like: neutral, sad, disgust
#             -1 = happy (high arousal, positive valence): never in training,
#                  used only to test whether the model just detects arousal
# Note: the emotions are acted, so y is a stress PROXY, not measured stress.
# ---------------------------------------------------------------------------
LABEL = {"ANG": 1, "FEA": 1, "NEU": 0, "SAD": 0, "DIS": 0, "HAP": -1}
NO_AUDIO = {"1076_MTI_SAD_XX"}     # reported as silent in the CREMA-D README


def download():
    """Download the 7442 wav files. Safe to run again: finished files are skipped."""
    os.makedirs(WAV_DIR, exist_ok=True)
    url = f"https://raw.githubusercontent.com/{REPO}/SentenceFilenames.csv"
    lines = urllib.request.urlopen(url, timeout=60).read().decode().splitlines()[1:]
    names = [line.split(",")[1].strip().strip('"') for line in lines]
    todo = [n for n in names if not os.path.exists(f"{WAV_DIR}/{n}.wav")]
    print(f"{len(names)} files, {len(todo)} to download")

    def get(name):
        url = f"https://media.githubusercontent.com/media/{REPO}/AudioWAV/{name}.wav"
        path = f"{WAV_DIR}/{name}.wav"
        try:
            urllib.request.urlretrieve(url, path + ".part")
            os.replace(path + ".part", path)      # a half-finished file never gets the .wav name
            return True
        except OSError:
            return False

    ok = 0
    with ThreadPoolExecutor(8) as pool:
        for i, done in enumerate(pool.map(get, todo), 1):
            ok += done
            if i % 500 == 0:
                print(f"  {i}/{len(todo)}")
    print(f"downloaded {ok}, failed {len(todo) - ok}" + ("" if ok == len(todo) else "  -> run the command again"))


def load_index():
    """Returns: file names, speaker, emotion, y (one entry per clip)."""
    names = sorted(f[:-4] for f in os.listdir(WAV_DIR) if f.endswith(".wav"))
    names = [n for n in names if n not in NO_AUDIO]
    parts = [n.split("_") for n in names]
    speaker = np.array([p[0] for p in parts])
    emotion = np.array([p[2] for p in parts])
    y = np.array([LABEL[e] for e in emotion])
    return np.array(names), speaker, emotion, y


def make_folds(y, speaker, protocol, seed, K=5):
    """K-fold cross-validation, returns a list of (train, test) index pairs.
    'speaker': speaker-independent, a test speaker is never in the training set
    'record':  clips are split at random, so the same speaker can be on both sides"""
    if protocol == "speaker":
        cv = StratifiedGroupKFold(K, shuffle=True, random_state=seed)
        return list(cv.split(y, y, groups=speaker))
    cv = StratifiedKFold(K, shuffle=True, random_state=seed)
    return list(cv.split(y, y))


# ---------------------------------------------------------------------------
# FEATURES (all written with numpy, no speech library)
#   frames: 25 ms Hamming window, 10 ms shift; matrices are (T frames, dimension)
#   LP convention: y[n] = sum_k a_k y[n-k] + e[n],  A(z) = 1 - sum_k a_k z^-k
# ---------------------------------------------------------------------------
FS = 16000
WIN, HOP, NFFT = 400, 160, 512      # 25 ms, 10 ms
F0_WIN = 640                        # 40 ms: at least 3 periods of the lowest F0 (75 Hz)
F0_MIN, F0_MAX = 75.0, 500.0
LP_ORDER = 18                       # fs in kHz + 2
FRAME_NAMES = ([f"mfcc{i}" for i in range(13)] + [f"d_mfcc{i}" for i in range(13)]
               + ["F1", "F2", "F3", "lp_residual_dB", "lp_gain_dB", "log2_F0", "voicing"])
STAT_NAMES = ["mean", "sd", "p10", "p50", "p90", "slope"]
UTT_NAMES = [f"{f}_{s}" for f in FRAME_NAMES for s in STAT_NAMES] + ["jitter", "shimmer", "voiced_ratio"]


def frames_of(x, win):
    """Cut x into frames of length win; frame t is centered at t*HOP + WIN/2 for every win."""
    T = 1 + (len(x) - WIN) // HOP
    pad = (win - WIN) // 2
    x = np.pad(x, (pad, pad + win))
    return x[np.arange(T)[:, None] * HOP + np.arange(win)]


def mel_filterbank(R=26):
    """R triangular filters, equally spaced on the mel scale from 0 to fs/2."""
    mel_max = 2595 * np.log10(1 + FS / 2 / 700)
    edge = 700 * (10 ** (np.linspace(0, mel_max, R + 2) / 2595) - 1)
    f = np.fft.rfftfreq(NFFT, 1 / FS)
    up = (f - edge[:-2, None]) / (edge[1:-1] - edge[:-2])[:, None]
    down = (edge[2:, None] - f) / (edge[2:] - edge[1:-1])[:, None]
    return np.clip(np.minimum(up, down), 0, None)


def mfcc(frames, n=13):
    """Power spectrum -> mel filters -> log -> DCT. Keeps the smooth envelope (vocal tract)."""
    P = np.abs(np.fft.rfft(frames, NFFT)) ** 2
    V = mel_filterbank()
    log_mel = np.log(P @ V.T + 1e-10)
    R = len(V)
    C = np.cos(np.pi / R * np.outer(np.arange(n), np.arange(R) + 0.5))
    return log_mel @ C.T / R


def delta(X, K=2):
    """Slope of each coefficient over +-K frames (how fast the spectrum changes)."""
    P = np.pad(X, ((K, K), (0, 0)), mode="edge")
    T = len(X)
    return sum(k * (P[K + k:K + k + T] - P[K - k:K - k + T]) for k in range(1, K + 1)) / (2 * sum(k * k for k in range(1, K + 1)))


def lpc(frames, p=LP_ORDER):
    """Autocorrelation method + Levinson-Durbin, for all frames at once.
    Returns: a (T, p), residual energy E (T,), frame energy R(0) (T,)"""
    S = np.abs(np.fft.rfft(frames, 2 * NFFT)) ** 2
    R = np.fft.irfft(S)[:, :p + 1]
    R[:, 0] = R[:, 0] * (1 + 1e-6) + 1e-9            # keeps silent frames stable
    a = np.zeros((len(frames), p))
    E = R[:, 0].copy()
    for i in range(1, p + 1):
        k = (R[:, i] - np.sum(a[:, :i - 1] * R[:, i - 1:0:-1], axis=1)) / E
        a[:, :i - 1] -= k[:, None] * a[:, :i - 1][:, ::-1].copy()
        a[:, i - 1] = k
        E = E * (1 - k ** 2)
    return a, E, R[:, 0]


def formants(a, n=3):
    """Roots of A(z) -> F = angle fs/2pi, bandwidth B = -ln|z| fs/pi. Narrow poles are formants."""
    T, p = a.shape
    M = np.zeros((T, p, p))                          # companion matrix: its eigenvalues are the roots
    M[:, 0, :] = a
    M[:, np.arange(1, p), np.arange(p - 1)] = 1
    z = np.linalg.eigvals(M)
    F = np.angle(z) * FS / (2 * np.pi)
    B = -np.log(np.abs(z) + 1e-12) * FS / np.pi
    F = np.where((F > 150) & (F < 5500) & (B < 500), F, np.nan)
    return np.sort(F, axis=1)[:, :n]                 # nan goes to the end


def pitch(x, n_cand=5):
    """F0 as in Boersma (1993): autocorrelation peaks are the candidates of each frame, then
    Viterbi picks the best path, so one frame cannot jump an octave away from its neighbors.
    Returns: F0 in Hz (0 = unvoiced), voicing strength 0..1"""
    w = np.hanning(F0_WIN)
    fr = frames_of(x, F0_WIN)
    fr = fr - fr.mean(1, keepdims=True)
    loud = np.abs(fr).max(1) / (np.abs(x).max() + 1e-9)
    acf = lambda v: np.fft.irfft(np.abs(np.fft.rfft(v, 2048)) ** 2)[..., :F0_WIN // 2]
    r, rw = acf(fr * w), acf(w)
    r = r / (r[:, :1] + 1e-9) / (rw / rw[0])                             # divided by the window's own acf
    lag = np.arange(int(FS / F0_MAX), int(np.ceil(FS / F0_MIN)) + 1)
    peak = (r[:, lag] > r[:, lag - 1]) & (r[:, lag] >= r[:, lag + 1])
    score = np.where(peak, r[:, lag] - 0.01 * np.log2(F0_MIN * lag / FS), -1.0)
    best = np.argsort(-score, axis=1)[:, :n_cand]
    t = np.arange(len(r))[:, None]
    L = lag[best]
    y0, y1, y2 = r[t, L - 1], r[t, L], r[t, L + 1]
    shift = np.clip(0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 - 1e-12), -0.5, 0.5)   # parabola through the peak
    f = np.column_stack([FS / (L + shift), np.zeros(len(r))])            # last candidate: unvoiced
    unvoiced = 0.45 + np.maximum(0, 2 - loud / 0.03 * 1.45)
    s = np.column_stack([score[t, best], unvoiced])

    lf = np.log2(np.where(f > 0, f, 1.0))
    d, psi = s[0], np.zeros(f.shape, int)
    for i in range(1, len(f)):                                           # Viterbi (Lecture 13)
        both = (f[i - 1][:, None] > 0) & (f[i][None] > 0)
        one = (f[i - 1][:, None] > 0) != (f[i][None] > 0)
        cost = 0.35 * np.abs(lf[i - 1][:, None] - lf[i][None]) * both + 0.14 * one
        total = d[:, None] - cost
        psi[i] = total.argmax(0)
        d = total.max(0) + s[i]
    q = np.zeros(len(f), int)
    q[-1] = d.argmax()
    for i in range(len(f) - 1, 0, -1):
        q[i - 1] = psi[i][q[i]]
    return f[t[:, 0], q], np.clip(score.max(1), 0, 1)


def jitter_shimmer(x, f0):
    """Follow the voice cycle by cycle: the next cycle is where the waveform repeats itself best.
    jitter = mean |T_i - T_i-1| / mean T,   shimmer = mean |A_i - A_i-1| / mean A"""
    dT, dA, Ts, As = [], [], [], []
    edge = np.flatnonzero(np.diff(np.r_[0, f0 > 0, 0]))
    for t0, t1 in zip(edge[::2], edge[1::2]):
        if t1 - t0 < 5:                                                  # shorter than 50 ms
            continue
        n, end = t0 * HOP + WIN // 2, (t1 - 1) * HOP + WIN // 2
        P = int(FS / f0[t0])
        n += int(np.argmax(np.abs(x[n:n + P])))                          # start at a glottal pulse
        T, A = [], []
        while True:
            P = int(round(FS / f0[min((n - WIN // 2) // HOP, t1 - 1)]))
            lo, hi, h = int(0.8 * P), int(1.25 * P) + 1, P // 2
            if n + hi + h >= min(end, len(x)) or n - h < 0:
                break
            c = x[n - h:n + h]
            seg = np.lib.stride_tricks.sliding_window_view(x[n - h + lo:n + h + hi], 2 * h)
            cc = seg @ c / (np.sqrt((seg ** 2).sum(1) * (c @ c)) + 1e-9)
            k = int(cc.argmax())
            frac = 0.0
            if 0 < k < len(cc) - 1:
                frac = 0.5 * (cc[k - 1] - cc[k + 1]) / (cc[k - 1] - 2 * cc[k] + cc[k + 1] - 1e-12)
            T.append(lo + k + frac)
            A.append(np.ptp(c))
            n += int(round(lo + k + frac))
        T, A = np.array(T), np.array(A)
        if len(T) < 3:
            continue
        ok = np.maximum(T[1:] / T[:-1], T[:-1] / T[1:]) < 1.3            # larger jumps are tracking errors
        Ts.extend(T); As.extend(A)
        dT.extend(np.abs(np.diff(T))[ok]); dA.extend(np.abs(np.diff(A))[ok])
    if len(dT) < 5:
        return np.nan, np.nan
    return np.mean(dT) / np.mean(Ts), np.mean(dA) / np.mean(As)


def speech_frames(raw):
    """Energy and zero-crossing rate decision. The threshold lies between the noise floor and the
    speech level of the same clip, because the background noise differs from clip to clip."""
    e = 10 * np.log10(np.mean(raw ** 2, axis=1) + 1e-10)
    zcr = np.mean(np.abs(np.diff(np.sign(raw), axis=1)) > 0, axis=1)
    floor, top = np.percentile(e, [10, 98])
    level = (e - floor) / (top - floor + 1e-9)                           # 0 = noise, 1 = loud speech
    speech = (level > 0.25) | ((level > 0.12) & (zcr > 0.25))            # quiet but noisy: [s], [f]
    return np.convolve(speech, np.ones(5), mode="same") > 0              # keep 20 ms on both sides


def fill_gaps(v):
    """Linear interpolation over nan (e.g. F0 in unvoiced frames)."""
    ok = np.isfinite(v)
    return np.interp(np.arange(len(v)), np.flatnonzero(ok), v[ok]) if ok.any() else np.zeros(len(v))


def extract(x):
    """One clip -> frame features (T, 33) for GMM / CNN-BiGRU and utterance vector (201,) for the SVM."""
    x = x - x.mean()
    raw = frames_of(x, WIN)
    fr = frames_of(np.append(x[0], x[1:] - 0.97 * x[:-1]), WIN) * np.hamming(WIN)     # pre-emphasis
    c = mfcc(fr)
    a, E, R0 = lpc(fr)
    f0, strength = pitch(x)
    speech = speech_frames(raw)
    f0 = np.where(speech, f0, 0.0)
    voiced = f0 > 0
    F = np.where(voiced[:, None], formants(a), np.nan)                   # formants only where voiced
    lf0 = np.log2(np.where(voiced, f0, np.nan))
    X = np.column_stack([c, delta(c), F, 10 * np.log10(E), 10 * np.log10(R0 / E), lf0, strength])

    t = np.arange(len(X)) * HOP / FS
    stats = []
    for v in X.T:
        ok = speech & np.isfinite(v)
        if ok.sum() < 5:
            stats += [np.nan] * 6
            continue
        stats += [v[ok].mean(), v[ok].std(), *np.percentile(v[ok], [10, 50, 90]), np.polyfit(t[ok], v[ok], 1)[0]]
    u = np.array(stats + [*jitter_shimmer(x, f0), voiced[speech].mean()])
    X = np.column_stack([fill_gaps(v) for v in X.T])[speech]
    return X.astype(np.float32), u.astype(np.float32)


def extract_file(name):
    _, x = wavfile.read(f"{WAV_DIR}/{name}.wav")
    return extract(x / 32768.0)


# >>> STEP 1 BEGIN
def step1():
    """Labels and the two protocols: how many test speakers were already heard in training?"""
    names, speaker, emotion, y = load_index()
    print(f"{len(names)} clips, {len(set(speaker))} speakers")
    for e, lab in LABEL.items():
        print(f"  {e}: {np.sum(emotion == e):5d} clips   y = {lab:2d}")
    use = y >= 0
    y, speaker = y[use], speaker[use]
    print(f"used for training and testing: {len(y)} clips, stress-like {100 * y.mean():.1f}%")

    shared = {}
    for protocol in ("speaker", "record"):
        folds = make_folds(y, speaker, protocol, seed=0)
        shared[protocol] = [len(set(speaker[tr]) & set(speaker[te])) for tr, te in folds]
        n_test = [len(te) for _, te in folds]
        print(f"\n{protocol:8s} test size {n_test}   shared speakers {shared[protocol]}")
        assert sorted(np.concatenate([te for _, te in folds])) == list(range(len(y)))   # each clip tested once
    assert max(shared["speaker"]) == 0
    print("  -> 'speaker' tests on new voices; in 'record' every test voice was already heard in training.")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    color = {1: "tab:red", 0: "tab:blue", -1: "tab:gray"}
    ax[0].bar(list(LABEL), [np.sum(emotion == e) for e in LABEL], color=[color[v] for v in LABEL.values()])
    ax[0].set_ylabel("clips"); ax[0].set_title("red: stress-like, blue: not, gray: arousal test")
    ax[1].bar(np.arange(1, 6) - 0.2, shared["speaker"], 0.4, label="speaker-independent")
    ax[1].bar(np.arange(1, 6) + 0.2, shared["record"], 0.4, label="record-wise")
    ax[1].set_xlabel("fold"); ax[1].set_title("speakers in both train and test"); ax[1].set_ylim(0, 130); ax[1].legend(loc="upper center")
    show("step1_data")
# >>> STEP 1 END


# >>> STEP 2 BEGIN
def test_vowel(f0=150.0, dur=1.0, jitter=0.0):
    """Synthetic /a/ with known F0 and formants: pulse train -> 1/A(z). The answer key for step 2."""
    rng = np.random.default_rng(0)
    T = FS / f0 * (1 + jitter * rng.standard_normal(int(dur * f0)))      # cycle lengths
    n = np.cumsum(T) - T[0]
    n = n[n < dur * FS - 1]
    e = np.zeros(int(dur * FS) + 1)
    e[n.astype(int)] = 1 - n % 1                     # a pulse between two samples is shared by both
    e[n.astype(int) + 1] += n % 1
    A = np.array([1.0])
    for F, B in ((730, 90), (1090, 110), (2440, 160)):
        r = np.exp(-np.pi * B / FS)
        A = np.convolve(A, [1, -2 * r * np.cos(2 * np.pi * F / FS), r * r])
    y = signal.lfilter([1], A, signal.lfilter([1], [1, -0.97], e))
    return y / np.abs(y).max() * 0.5


def jitter_of(y, f0=150.0, jitter=0.02):
    """True jitter of test_vowel(jitter=0.02) and the estimate from its waveform."""
    T = 1 + jitter * np.random.default_rng(0).standard_normal(int(f0))
    return np.mean(np.abs(np.diff(T))) / np.mean(T), jitter_shimmer(y, pitch(y)[0])[0]


def step2():
    """Features: check them on a synthetic vowel, extract them for all clips, look at F0."""
    # (a) known answer first
    X, u = extract(test_vowel())
    get = dict(zip(UTT_NAMES, u))
    est = [2 ** get["log2_F0_p50"], get["F1_p50"], get["F2_p50"], get["F3_p50"]]
    print("(a) synthetic vowel   true: F0 150, F1 730, F2 1090, F3 2440 Hz, jitter 0, shimmer 0")
    print(f"                 estimated: F0 {est[0]:.0f}, F1 {est[1]:.0f}, F2 {est[2]:.0f}, F3 {est[3]:.0f} Hz, "
          f"jitter {100 * get['jitter']:.2f}%, shimmer {100 * get['shimmer']:.2f}%")
    j = jitter_of(test_vowel(jitter=0.02))
    print(f"    vowel with irregular cycles   true jitter {100 * j[0]:.2f}%, estimated {100 * j[1]:.2f}%")
    assert 0.5 < j[1] / j[0] < 1.5
    assert np.all(np.abs(np.array(est) / [150, 730, 1090, 2440] - 1) < 0.07) and get["jitter"] < 0.005

    # (b) all clips
    names, speaker, emotion, y = load_index()
    print(f"\n(b) extracting {len(names)} clips (a few minutes)")
    out = []
    with ProcessPoolExecutor() as pool:
        for i, r in enumerate(pool.map(extract_file, names, chunksize=50), 1):
            out.append(r)
            if i % 1000 == 0:
                print(f"  {i}/{len(names)}", flush=True)
    U = np.array([u for _, u in out])
    length = np.array([len(X) for X, _ in out])
    np.savez("features.npz", names=names, speaker=speaker, emotion=emotion, y=y, U=U,
             frames=np.concatenate([X for X, _ in out]), length=length)
    print(f"features.npz: utterance vectors {U.shape}, {length.sum()} frames x {len(FRAME_NAMES)}, "
          f"missing values {100 * np.isnan(U).mean():.2f}%")

    # (c) does F0 rise? every speaker is compared with his or her own neutral voice
    f0 = U[:, UTT_NAMES.index("log2_F0_p50")]
    speakers = np.unique(speaker)
    rise = {e: 12 * np.array([np.nanmean(f0[(speaker == s) & (emotion == e)])
                              - np.nanmean(f0[(speaker == s) & (emotion == "NEU")]) for s in speakers])
            for e in LABEL if e != "NEU"}
    print("\n(c) median F0 compared with the same speaker's neutral voice (semitones):")
    for e, v in rise.items():
        print(f"  {e}: mean {v.mean():+5.1f}   higher in {np.sum(v > 0)} of {len(v)} speakers")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for e, col in (("NEU", "tab:blue"), ("ANG", "tab:red")):
        _, x = wavfile.read(f"{WAV_DIR}/1001_DFA_{e}_XX.wav")
        x = x / 32768.0
        p = np.where(speech_frames(frames_of(x, WIN)), pitch(x)[0], 0)
        ax[0].plot(np.arange(len(p)) * HOP / FS, np.where(p > 0, p, np.nan), ".-", color=col, label=e)
    ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("F0 (Hz)"); ax[0].legend(); ax[0].set_title("same speaker, same sentence")
    ax[1].boxplot(list(rise.values())); ax[1].set_xticks(range(1, 6)); ax[1].set_xticklabels(rise)
    ax[1].axhline(0, color="k", ls=":"); ax[1].set_ylabel("semitones"); ax[1].set_title("F0 change from own neutral voice (91 speakers)")
    show("step2_f0")
# >>> STEP 2 END


# ---------------------------------------------------------------------------
# EVALUATION (shared by steps 3, 4 and 5)
#   Every clip gets a score from a model that did not see that clip in training.
#   score > 0 means "stress-like". Everything that is learned (scaling, tuning,
#   early stopping) uses the training part of the fold only.
# ---------------------------------------------------------------------------
PROTOCOLS = ("speaker", "record")
SEEDS = (0, 1, 2)


def load_features():
    if not os.path.exists("features.npz"):
        sys.exit("features.npz not found: run step 2 first")
    D = dict(np.load("features.npz"))
    D["start"] = np.r_[0, np.cumsum(D["length"])[:-1]]
    return D


def cross_validate(fit_score, D, tag, seeds=SEEDS):
    """Runs fit_score(D, train, test, protocol, seed) -> scores of the test clips.
    Returns S (protocol, seed, clip). In the speaker protocol the happy clips of the held-out
    speakers are scored too, for step 5; they are never used in training or in the results of step 3-4."""
    use = np.flatnonzero(D["y"] >= 0)
    jobs = Parallel(n_jobs=-1)                       # the folds run side by side on the processor cores
    S = np.full((len(PROTOCOLS), len(seeds), len(D["y"])), np.nan)
    for p, protocol in enumerate(PROTOCOLS):
        for s, seed in enumerate(seeds):
            folds = []
            for tr, te in make_folds(D["y"][use], D["speaker"][use], protocol, seed):
                test = use[te]
                if protocol == "speaker":
                    happy = (D["y"] < 0) & np.isin(D["speaker"], D["speaker"][test])
                    test = np.r_[test, np.flatnonzero(happy)]
                folds.append((use[tr], test))
            scores = jobs(delayed(fit_score)(D, train, test, protocol, seed) for train, test in folds)
            for (_, test), score in zip(folds, scores):
                S[p, s, test] = score
            print(f"  {tag:10s} {protocol:8s} seed {seed}: balanced accuracy "
                  f"{100 * balanced_accuracy(D['y'], S[p, s]):.1f}%", flush=True)
    return S


def balanced_accuracy(y, score):
    """Mean of the two recalls: 50% = guessing, also when the classes are not equally large."""
    ok = (y >= 0) & np.isfinite(score)
    hit = (score > 0) == (y == 1)
    return 0.5 * (hit[ok & (y == 1)].mean() + hit[ok & (y == 0)].mean())


def per_speaker(D, S):
    """Balanced accuracy of each speaker (mean over seeds): the 91 speakers are the independent units."""
    return np.array([np.mean([balanced_accuracy(D["y"][D["speaker"] == sp], x[D["speaker"] == sp]) for x in S])
                     for sp in np.unique(D["speaker"])])


def mean_ci(v, n_boot=5000):
    """Mean and 95% bootstrap interval over speakers."""
    r = np.random.default_rng(0)
    b = v[r.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return v.mean(), *np.percentile(b, [2.5, 97.5])


def report(D, S, tag):
    """One row of the main table: both protocols and the gap between them."""
    sp, rec = per_speaker(D, S[0]), per_speaker(D, S[1])
    p = stats.wilcoxon(rec, sp).pvalue
    a, b, g = mean_ci(sp), mean_ci(rec), mean_ci(rec - sp)
    print(f"  {tag:18s} speaker-independent {100 * a[0]:.1f}%   record-wise {100 * b[0]:.1f}%   "
          f"gap {100 * g[0]:+.1f} [{100 * g[1]:+.1f}, {100 * g[2]:+.1f}] points   p = {p:.1e}")
    return a, b, g


# >>> STEP 3 BEGIN
def standardize(train, *others):
    m, s = np.nanmean(train, 0), np.nanstd(train, 0) + 1e-6
    return [np.nan_to_num((x - m) / s) for x in (train, *others)]


def fit_svm(A, y, speaker, protocol, seed):
    """RBF SVM; C is tuned inside the training part, with the same kind of split."""
    inner = make_folds(y, speaker, protocol, seed, K=3)
    grid = GridSearchCV(SVC(gamma="scale", class_weight="balanced"), {"C": [0.3, 1, 3, 10]},
                        scoring="balanced_accuracy", cv=inner)
    return grid.fit(A, y).best_estimator_


def svm_score(D, train, test, protocol, seed):
    """SVM on the utterance vector."""
    A, B = standardize(D["U"][train], D["U"][test])
    return fit_svm(A, D["y"][train], D["speaker"][train], protocol, seed).decision_function(B)


def gmm_score(D, train, test, protocol, seed, M=32, n_frames=60000):
    """One GMM per class on the frames; score = mean log-likelihood ratio of the clip's frames."""
    rng = np.random.default_rng(seed)
    clip = np.repeat(np.arange(len(D["y"])), D["length"])
    fit = [rng.permutation(np.flatnonzero(np.isin(clip, train[D["y"][train] == c])))[:n_frames] for c in (0, 1)]
    X = D["frames"]
    m, s = X[np.concatenate(fit)].mean(0), X[np.concatenate(fit)].std(0) + 1e-6
    g0, g1 = [GaussianMixture(M, covariance_type="diag", reg_covar=1e-3, max_iter=200, random_state=seed)
              .fit((X[i] - m) / s) for i in fit]
    rows = np.isin(clip, test)
    Z = (X[rows] - m) / s
    llr = g1.score_samples(Z) - g0.score_samples(Z)
    total = np.bincount(clip[rows], llr, minlength=len(D["y"]))
    return (total / D["length"])[test]


def step3():
    """RQ1: how well do the classical models work on new speakers, and what does speaker overlap add?"""
    D = load_features()
    S = {"GMM": cross_validate(gmm_score, D, "GMM"), "SVM": cross_validate(svm_score, D, "SVM")}
    np.savez("scores_step3.npz", **S)
    print("\nMAIN TABLE (balanced accuracy, mean over 91 speakers, 95% interval of the gap)")
    for k in S:
        report(D, S[k], k)
# >>> STEP 3 END


# >>> STEP 4 BEGIN
def listener_ratings(names):
    """CREMA-D listeners heard only the audio of each clip. Returns their majority emotion
    ('A', 'F', 'N', ... or a tie such as 'A:D') and the perceived intensity 0..1 (0 = 'no emotion')."""
    if not os.path.exists("summaryTable.csv"):
        urllib.request.urlretrieve(f"https://raw.githubusercontent.com/{REPO}/processedResults/summaryTable.csv", "summaryTable.csv")
    with open("summaryTable.csv", newline="") as f:
        table = {r["FileName"]: r for r in csv.DictReader(f)}
    vote = np.array([table[n]["VoiceVote"] for n in names])
    level = [[0.0 if v == "N" else float(x) / 100 for v, x in
              zip(table[n]["VoiceVote"].split(":"), table[n]["VoiceLevel"].split(":"))] for n in names]
    return vote, np.array([np.mean(v) for v in level])


def make_net(n_frame, n_utt):
    """CNN (local patterns) -> BiGRU (order in time) -> attention (which frames matter)
    -> joined with the utterance vector -> two outputs: stress-like, perceived intensity."""
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.cnn = nn.Sequential(nn.Conv1d(n_frame, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3),
                                     nn.Conv1d(64, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3))
            self.gru = nn.GRU(64, 64, batch_first=True, bidirectional=True)
            self.att = nn.Linear(128, 1)
            self.utt = nn.Sequential(nn.Linear(n_utt, 64), nn.ReLU(), nn.Dropout(0.5))
            self.out = nn.Sequential(nn.Dropout(0.5), nn.Linear(128 + 64, 2))

        def forward(self, X, mask, U):
            h, _ = self.gru(self.cnn(X.transpose(1, 2)).transpose(1, 2))
            w = self.att(h).squeeze(2).masked_fill(~mask, -1e9).softmax(1)      # attention weights sum to 1
            return self.out(torch.cat([(w[:, :, None] * h).sum(1), self.utt(U)], 1))

    return Net()


def cnn_score(D, train, test, protocol, seed, lam=5.0, epochs=30, patience=5):
    """Loss = stress loss + lam * intensity loss. Training stops when the validation loss stops falling;
    the validation part comes from the training clips (new speakers in the speaker protocol)."""
    import torch
    torch.manual_seed(seed)
    inner = make_folds(D["y"][train], D["speaker"][train], protocol, seed, K=7)[0]
    fit, val = train[inner[0]], train[inner[1]]
    U = np.zeros_like(D["U"])
    U[fit], U[val], U[test] = standardize(D["U"][fit], D["U"][val], D["U"][test])
    ref = D["seq"][fit][D["mask"][fit]]
    m, s = ref.mean(0), ref.std(0) + 1e-6
    tensors = lambda i: (torch.tensor((D["seq"][i] - m) / s * D["mask"][i][:, :, None]), torch.tensor(D["mask"][i]), torch.tensor(U[i]))
    target = lambda i: (torch.tensor(D["y"][i], dtype=torch.float32), torch.tensor(D["intensity"][i], dtype=torch.float32))
    Xf, Xv, Xt, yf, yv = tensors(fit), tensors(val), tensors(test), target(fit), target(val)
    weight = (yf[0] == 0).sum() / (yf[0] == 1).sum()                           # classes count equally

    def loss_of(out, y):
        stress = torch.nn.functional.binary_cross_entropy_with_logits(out[:, 0], y[0], pos_weight=weight)
        return stress + lam * torch.nn.functional.mse_loss(torch.sigmoid(out[:, 1]), y[1])

    net = make_net(D["seq"].shape[2], U.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, wait = np.inf, None, 0
    for _ in range(epochs):
        net.train()
        for i in torch.randperm(len(fit)).split(64):
            opt.zero_grad()
            loss_of(net(*[x[i] for x in Xf]), [t[i] for t in yf]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            v = torch.nn.functional.binary_cross_entropy_with_logits(net(*Xv)[:, 0], yv[0], pos_weight=weight).item()
        if v < best:
            best, wait, best_state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            wait += 1
            if wait == patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        return net(*Xt)[:, 0].numpy()


def load_sequences(D, pool=3):
    """Frame features as one padded array (clip, time, 33); 3 frames are averaged (30 ms steps) for speed."""
    T = int(np.ceil(D["length"].max() / pool))
    D["seq"] = np.zeros((len(D["y"]), T, D["frames"].shape[1]), np.float32)
    D["mask"] = np.zeros((len(D["y"]), T), bool)
    for i, (a, n) in enumerate(zip(D["start"], D["length"])):
        cut = np.arange(0, n, pool)
        D["seq"][i, :len(cut)] = np.add.reduceat(D["frames"][a:a + n], cut) / np.diff(np.r_[cut, n])[:, None]
        D["mask"][i, :len(cut)] = True
    D["U"] = D["U"].astype(np.float32)
    D["intensity"] = listener_ratings(D["names"])[1]
    return D


def step4():
    """RQ2: does the CNN-BiGRU, which sees the order of the frames, beat the baselines on new speakers?"""
    D = load_sequences(load_features())
    S = {"CNN-BiGRU": cross_validate(cnn_score, D, "CNN-BiGRU")}
    np.savez("scores_step4.npz", **S)
    S = {**np.load("scores_step3.npz"), **S}
    print("\nMAIN TABLE (balanced accuracy, mean over 91 speakers, 95% interval of the gap)")
    for k in S:
        report(D, S[k], k)
    print("\nCNN-BiGRU against the baselines on new speakers:")
    new = per_speaker(D, S["CNN-BiGRU"][0])
    for k in ("GMM", "SVM"):
        d = new - per_speaker(D, S[k][0])
        m, lo, hi = mean_ci(d)
        print(f"  minus {k}: {100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] points   p = {stats.wilcoxon(d).pvalue:.1e}")
# >>> STEP 4 END


# >>> STEP 5 BEGIN
def step5():
    """RQ3: stress or arousal? Happy is high in arousal but not stressful, and no model was trained on it."""
    D = load_features()
    vote, _ = listener_ratings(D["names"])
    S = {**np.load("scores_step3.npz"), **np.load("scores_step4.npz")}
    called = {k: np.nanmean(np.where(np.isfinite(S[k][0]), S[k][0] > 0, np.nan), axis=0) for k in S}
    # the same SVM, but happy clips of the training speakers are added to the training set as "not stress-like"
    E = dict(D, y=np.where(D["y"] < 0, 0, D["y"]))
    T = np.zeros((len(SEEDS), len(D["y"])))
    for s, seed in enumerate(SEEDS):
        folds = make_folds(E["y"], E["speaker"], "speaker", seed)
        for (_, te), score in zip(folds, Parallel(n_jobs=-1)(delayed(svm_score)(E, a, b, "speaker", seed) for a, b in folds)):
            T[s, te] = score
    np.savez("scores_step5.npz", svm_with_happy=T)
    called["SVM + happy"] = (T > 0).mean(0)
    called["Listeners"] = np.array([np.mean([v in "AF" for v in w.split(":")]) for w in vote])   # ties count in part

    print("clips called stress-like (%), new speakers only")
    print("  " + " " * 12 + "".join(f"{e:>7s}" for e in LABEL) + "   balanced accuracy")
    for k, c in called.items():
        rate = [100 * c[D["emotion"] == e].mean() for e in LABEL]
        y = D["y"]
        print(f"  {k:12s}" + "".join(f"{r:7.1f}" for r in rate) + f"{50 * (c[y == 1].mean() + 1 - c[y == 0].mean()):12.1f}")

    speakers = np.unique(D["speaker"])
    rate = lambda c, m: np.array([c[(D["speaker"] == s) & m].mean() for s in speakers])
    print("\nhappy minus the other not-stress-like clips, per speaker:")
    for k, c in called.items():
        m, lo, hi = mean_ci(rate(c, D["y"] == -1) - rate(c, D["y"] == 0))
        print(f"  {k:12s} {100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] points")

    f0 = D["U"][:, UTT_NAMES.index("log2_F0_p50")]
    own = {s: np.nanmean(f0[(D["speaker"] == s) & (D["emotion"] == "NEU")]) for s in speakers}
    rise = 12 * (f0 - np.array([own[s] for s in D["speaker"]]))
    h = (D["y"] == -1) & np.isfinite(rise)
    third = np.digitize(rise[h], np.percentile(rise[h], [100 / 3, 200 / 3]))
    print("\nhappy clips called stress-like by the SVM, by how much F0 rises above the speaker's neutral voice:")
    for i, name in enumerate(("lowest third", "middle third", "highest third")):
        print(f"  {name:14s} F0 {rise[h][third == i].mean():+5.1f} semitones -> {100 * called['SVM'][h][third == i].mean():.1f}%")

    del called["SVM + happy"]                                             # the figure compares the original models
    fig, ax = plt.subplots(figsize=(9, 4.5))
    order = ["NEU", "SAD", "DIS", "HAP", "FEA", "ANG"]
    for i, (k, mark) in enumerate(zip(called, "osD^")):
        ci = np.array([mean_ci(100 * rate(called[k], D["emotion"] == e)) for e in order])
        ax.errorbar(np.arange(6) + 0.15 * (i - 1.5), ci[:, 0], [ci[:, 0] - ci[:, 1], ci[:, 2] - ci[:, 0]],
                    fmt=mark, capsize=3, ms=8, lw=1.5, color="0.45" if k == "Listeners" else f"C{i}", label=k)
    ax.axvspan(2.5, 3.5, color="0.92", zorder=0)
    ax.set_xticks(range(6)); ax.set_xticklabels(["neutral", "sad", "disgust", "happy\n(never trained)", "fear", "anger"])
    ax.set_ylim(0, 100); ax.set_ylabel("called stress-like (%)"); ax.legend(loc="upper left")
    show("step5_arousal")
# >>> STEP 5 END


# >>> STEP 6 BEGIN
def step6(n_repeat=10, n_clip=28):
    """RQ1, the reason: when does speaker overlap inflate the score?
    We choose which clips are used, so that a speaker's voice says more and more about the label.
    50% = every speaker is stress-like in half of the clips; 100% = always or never.
    Number of speakers, clips per speaker and overall class balance stay the same."""
    D = load_features()
    speakers = np.array([sp for sp in np.unique(D["speaker"])                 # one speaker has missing clips
                         if min(np.sum((D["speaker"] == sp) & (D["y"] == c)) for c in (0, 1)) >= n_clip])
    print(f"{len(speakers)} speakers have at least {n_clip} clips of each class")
    shares, rows = (0.5, 0.64, 0.79, 0.93, 1.0), []
    for n_speaker in (88, 20):
        for share in shares:
            for rep in range(n_repeat):
                rng = np.random.default_rng(rep)
                clips = []
                for i, sp in enumerate(rng.permutation(speakers)[:n_speaker]):
                    major = i % 2                                             # half of the speakers lean to each class
                    n_major = int(round(share * n_clip))
                    for lab, n in ((major, n_major), (1 - major, n_clip - n_major)):
                        clips += list(rng.permutation(np.flatnonzero((D["speaker"] == sp) & (D["y"] == lab)))[:n])
                clips = np.array(clips)
                assert len(clips) == n_speaker * n_clip and abs(D["y"][clips].mean() - 0.5) < 1e-9
                for protocol in PROTOCOLS:
                    score = np.zeros(len(clips))
                    for tr, te in make_folds(D["y"][clips], D["speaker"][clips], protocol, rep):
                        A, B = standardize(D["U"][clips[tr]], D["U"][clips[te]])
                        score[te] = SVC(C=3, class_weight="balanced").fit(A, D["y"][clips[tr]]).decision_function(B)
                    rows.append((n_speaker, share, rep, protocol == "record", 100 * balanced_accuracy(D["y"][clips], score)))
    R = np.array(rows)
    np.savetxt("results_step6.csv", R, delimiter=",", fmt="%g", comments="",
               header="speakers,majority_share,repeat,record_wise,balanced_accuracy")
    print("SVM, balanced accuracy (%), mean +- SD over", n_repeat, "random selections")
    print("speakers  clips with the speaker's main label   speaker-independent    record-wise     gap")
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 3.6), sharey=True)
    for a, n_speaker in zip(ax, (88, 20)):
        get = lambda sh, rec: R[(R[:, 0] == n_speaker) & np.isclose(R[:, 1], sh) & (R[:, 3] == rec), 4]
        for sh in shares:
            s, r = get(sh, 0), get(sh, 1)
            print(f"  {n_speaker:4d}      {100 * sh:4.0f}%  {s.mean():34.1f} +- {s.std(ddof=1):.1f}   {r.mean():8.1f} +- {r.std(ddof=1):.1f}   {np.mean(r - s):+5.1f}")
        for rec, name, fmt in ((1, "record-wise", "s--"), (0, "speaker-independent", "o-")):
            v = [get(sh, rec) for sh in shares]
            a.errorbar(100 * np.array(shares), [x.mean() for x in v], [x.std(ddof=1) for x in v], fmt=fmt, capsize=3, ms=6,
                       color="tab:orange" if rec else "tab:blue", label=name)
        a.axhline(50, color="0.5", ls=":"); a.set_title(f"{n_speaker} speakers"); a.set_xlabel("same-label share (%)")
    ax[0].set_ylabel("balanced accuracy (%)"); ax[0].legend(loc="lower left", fontsize=11); ax[0].set_ylim(40, 105)
    show("step6_why")
# >>> STEP 6 END


# >>> STEP 7 BEGIN
def new_speaker_scores(D, score_fn, contrast, calibration, sentences=None, same_size=False, n_calm=6):
    """Scores on new speakers for steps 7 and 8, (seed, clip); nan = calm clip that was set aside.
      contrast:    happy clips are added to training as "not stress-like", so high arousal alone is not enough
      calibration: each speaker first gives n_calm neutral clips; features are measured relative to their mean
      sentences:   "new"  = the 4 test sentences of each round never occur in training
                   "seen" = control: as many training clips, but from all 12 sentences
      same_size:   contrast without extra data (training set cut to the size it has without happy)"""
    y, happy = np.where(D["y"] == 1, 1, 0), D["emotion"] == "HAP"
    sentence = np.array([n.split("_")[1] for n in D["names"]])
    S = np.full((len(SEEDS), len(y)), np.nan)
    for s, seed in enumerate(SEEDS):
        rng, rng2 = np.random.default_rng(100 + seed), np.random.default_rng(200 + seed)
        calm = {p: rng.permutation(np.flatnonzero((D["speaker"] == p) & (D["emotion"] == "NEU")))[:n_calm]
                for p in np.unique(D["speaker"])}
        E = dict(D, y=y)
        if calibration:
            E.update({k: D[k].copy() for k in ("U", "seq") if k in D})
            for p, c in calm.items():
                own = D["speaker"] == p
                E["U"][own] -= np.nanmean(D["U"][c], axis=0)
                if "seq" in D:
                    E["seq"][own] -= D["seq"][c][D["mask"][c]].mean(0)
        keep = np.setdiff1d(np.arange(len(y)), np.concatenate(list(calm.values())))
        folds = [(keep[tr], keep[te]) for tr, te in make_folds(y[keep], D["speaker"][keep], "speaker", seed)]
        if sentences:
            groups = np.array_split(rng2.permutation(np.unique(sentence)), 3)
            split = []
            for tr, te in folds:
                for g in groups:
                    new = tr[~np.isin(sentence[tr], g)]
                    split.append((new if sentences == "new" else rng2.permutation(tr)[:len(new)], te[np.isin(sentence[te], g)]))
            folds = split
        if same_size:
            folds = [(rng2.permutation(tr)[:np.sum(~happy[tr])], te) for tr, te in folds]
        if not contrast:
            folds = [(tr[~happy[tr]], te) for tr, te in folds]
        scores = Parallel(n_jobs=-1)(delayed(score_fn)(E, tr, te, "speaker", seed) for tr, te in folds)
        for (_, te), score in zip(folds, scores):
            S[s, te] = score
    return S


def new_speaker_rates(D, S):
    """Columns: stress-like found, calm called stress-like, happy called stress-like, balanced accuracy
    (the calm and the happy clips weigh the same), all in %, and AUC of stress-like against happy.
    One row per speaker, mean over seeds."""
    stress, happy = D["y"] == 1, D["emotion"] == "HAP"
    out = []
    for p in np.unique(D["speaker"]):
        r = []
        for x in S:
            m = (D["speaker"] == p) & np.isfinite(x)
            a, b, c = [100 * (x[m & g] > 0).mean() for g in (stress, ~stress & ~happy, happy)]
            auc = np.mean(x[m & stress][:, None] > x[m & happy][None])
            r.append([a, b, c, (a + 100 - (b + c) / 2) / 2, 100 * auc])
        out.append(np.mean(r, axis=0))
    return np.array(out)


HEAD = f"{'':34s}{'stress-like found':>18s}{'calm false alarm':>18s}{'happy false alarm':>19s}{'balanced acc.':>15s}{'AUC vs happy':>14s}"


def print_rates(name, R, base=None):
    m = R.mean(0)
    text = f"  {name:32s}{m[0]:18.1f}{m[1]:18.1f}{m[2]:19.1f}{m[3]:15.1f}{m[4]:14.1f}"
    if base is not None:
        text += "   change {:+.1f} [{:+.1f}, {:+.1f}]".format(*mean_ci(R[:, 3] - base[:, 3]))
    print(text, flush=True)


def step7():
    """Proposed system, built from the findings of steps 5 and 6: contrast + calibration.
    Always tested on new speakers. The calm clips are set aside in every variant, so all variants see the same test."""
    D = load_sequences(load_features())
    variants = {"baseline": (False, False), "+ contrast": (True, False),
                "+ calibration": (False, True), "proposed (both)": (True, True)}
    saved = {}
    for model, fn, names in (("SVM", svm_score, list(variants)), ("CNN-BiGRU", cnn_score, ["baseline", "proposed (both)"])):
        print(f"\n{model}\n{HEAD}")
        for v in names:
            saved[f"{model} {v}"] = new_speaker_scores(D, fn, *variants[v])
            R = new_speaker_rates(D, saved[f"{model} {v}"])
            if v == "baseline":
                base = R
            print_rates(v, R, base)
    np.savez("scores_step7.npz", **saved)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = ["stress-like\nfound", "calm\nfalse alarm", "happy\nfalse alarm"]
    for i, (k, S) in enumerate((k, saved[k]) for k in ("SVM baseline", "SVM proposed (both)", "CNN-BiGRU baseline", "CNN-BiGRU proposed (both)")):
        ci = np.array([mean_ci(v) for v in new_speaker_rates(D, S)[:, :3].T])
        new = "proposed" in k
        ax.bar(np.arange(3) + 0.2 * (i - 1.5), ci[:, 0], 0.18, yerr=[ci[:, 0] - ci[:, 1], ci[:, 2] - ci[:, 0]], capsize=3,
               color=("tab:orange", "tab:green")[i // 2], alpha=1.0 if new else 0.35, hatch="" if new else "//", label=k.replace(" (both)", ""))
    ax.set_xticks(range(3)); ax.set_xticklabels(labels); ax.set_ylabel("clips called stress-like (%)")
    ax.set_ylim(0, 100); ax.legend(loc="upper right", fontsize=11, ncol=2)
    show("step7_proposed")
# >>> STEP 7 END


# >>> STEP 8 BEGIN
def equal_level(D):
    """Every clip gets the same mean level, as if all actors spoke at the same distance and gain.
    Scaling a waveform by g adds a constant to MFCC 0 and to the LP residual level and changes nothing else,
    so the features can be corrected directly."""
    X, U = D["frames"].copy(), D["U"].copy()
    c0, res, gain = (FRAME_NAMES.index(n) for n in ("mfcc0", "lp_residual_dB", "lp_gain_dB"))
    level = np.add.reduceat(X[:, res] + X[:, gain], D["start"]) / D["length"]      # 10 log10 R(0), mean over frames
    for col, shift in ((c0, level * np.log(10) / 10), (res, level)):
        X[:, col] -= np.repeat(shift, D["length"])
        for st in ("mean", "p10", "p50", "p90"):
            U[:, UTT_NAMES.index(f"{FRAME_NAMES[col]}_{st}")] -= shift
    return dict(D, frames=X, U=U), level


def what_each_part_fixes(D):
    """Step 7 split into its two tests: stress-like against calm, and stress-like against happy (balanced accuracy).
    The split was made after the results of step 7 had been seen."""
    if not os.path.exists("scores_step7.npz"):
        return
    S = np.load("scores_step7.npz")
    R = {k: new_speaker_rates(D, S[k]) for k in S.files if k.startswith("SVM")}
    print("(0) step 7, SVM, balanced accuracy, and change against the baseline")
    for k, v in R.items():
        text = f"  {k:22s}"
        for col, name in ((1, "calm"), (2, "happy")):
            acc, base = ((x[:, 0] + 100 - x[:, col]) / 2 for x in (v, R["SVM baseline"]))
            text += f"   stress-like vs {name:5s} {acc.mean():5.1f}"
            if k != "SVM baseline":
                text += " {:+5.1f} [{:+.1f}, {:+.1f}]".format(*mean_ci(acc - base)) + f" p = {stats.wilcoxon(acc - base).pvalue:.1g}"
        print(text)
    print()


def step8():
    """Robustness: does the result survive without loudness, without extra data and on sentences never heard?"""
    D = load_features()
    what_each_part_fixes(D)
    Q, level = equal_level(D)
    # the shortcut must give the same features as really scaling the sound
    x = wavfile.read(f"{WAV_DIR}/{D['names'][0]}.wav")[1] / 32768.0
    a, b = (equal_level(dict(frames=X, U=u[None], start=np.array([0]), length=np.array([len(X)])))[0]["U"][0]
            for X, u in (extract(x), extract(0.5 * x)))
    print(f"check: features of a clip and of the same clip at half amplitude differ by at most {np.nanmax(np.abs(a - b)):.3f}")
    assert np.nanmax(np.abs(a - b)) < 0.1

    use = D["y"] >= 0
    pos, neg = level[D["y"] == 1], level[D["y"] == 0]
    print(f"(a) loudness alone: AUC {np.mean(pos[:, None] > neg[None]):.3f} for stress-like against calm, "
          f"{np.mean(pos[:, None] > level[D['y'] < 0][None]):.3f} against happy")
    saved = {}
    print("\n(b) speaker overlap again, all clips at the same level")
    saved["overlap SVM"] = cross_validate(svm_score, Q, "SVM")
    report(Q, saved["overlap SVM"], "SVM, equal level")

    print(f"\n(c) baseline against proposed (contrast + calibration), SVM\n{HEAD}")
    tests = {"as recorded": (D, {}), "equal level": (Q, {}), "equal level, new sentences": (Q, dict(sentences="new")),
             "equal level, seen sentences": (Q, dict(sentences="seen"))}
    for name, (data, kw) in tests.items():
        print(name)
        base = None
        for v, on in (("baseline", False), ("proposed", True)):
            S = saved[f"{name} {v}"] = new_speaker_scores(data, svm_score, on, on, **kw)
            R = new_speaker_rates(D, S)
            print_rates(v, R, base)
            base = R if base is None else base
        if name == "equal level":
            base_equal = base
    S = saved["same size"] = new_speaker_scores(Q, svm_score, True, True, same_size=True)
    print("equal level, no extra training clips")
    print_rates("proposed", new_speaker_rates(D, S), base_equal)

    with urllib.request.urlopen(f"https://raw.githubusercontent.com/{REPO}/VideoDemographics.csv", timeout=60) as f:
        sex = {r["ActorID"]: r["Sex"] for r in csv.DictReader(f.read().decode().splitlines())}
    sex = np.array([sex[p] for p in np.unique(D["speaker"])])
    print(f"\n(d) women and men, equal level\n{HEAD}")
    for v in ("baseline", "proposed"):
        for g in ("Female", "Male"):
            print_rates(f"{v}, {g.lower()} ({np.sum(sex == g)})", new_speaker_rates(D, saved[f"equal level {v}"])[sex == g])
    np.savez("scores_step8.npz", **saved)
# >>> STEP 8 END


# >>> STEP 9 BEGIN
RAVDESS_PAGE = "https://zenodo.org/records/1188976"
RAVDESS_MD5 = "bc696df654c87fed845eb13823edef8a"
RAVDESS_ZIP = "Audio_Speech_Actors_01-24.zip"
RAVDESS_EMOTION = {"01": "NEU", "02": "CAL", "03": "HAP", "04": "SAD", "05": "ANG", "06": "FEA", "07": "DIS", "08": "SUR"}


def read_ravdess(name):
    """One RAVDESS clip from the zip file: 48 kHz -> 16 kHz (with anti-aliasing filter)."""
    warnings.simplefilter("ignore", wavfile.WavFileWarning)                   # some files hold an extra text block
    with zipfile.ZipFile(RAVDESS_ZIP) as z:
        fs, x = wavfile.read(io.BytesIO(z.read(name)))
    x = x.astype(float) / 32768.0
    if x.ndim == 2:                                                           # a few files may be stereo
        x = x.mean(1)
    return signal.resample_poly(x, 1, fs // FS)


def extract_ravdess(name):
    return extract(read_ravdess(name))


def load_ravdess():
    """RAVDESS speech (Livingstone & Russo, 2018): 24 other actors, 2 other sentences, another studio.
    File name 03-01-05-01-02-01-12.wav = modality, channel, EMOTION, intensity, sentence, repetition, ACTOR."""
    if not os.path.exists("ravdess.npz"):
        if not os.path.exists(RAVDESS_ZIP):
            sys.exit(f"{RAVDESS_ZIP} not found: download it in the browser from {RAVDESS_PAGE}\n"
                     f"and put it, without unzipping, into {os.getcwd()}")
        with open(RAVDESS_ZIP, "rb") as f:
            if hashlib.file_digest(f, "md5").hexdigest() != RAVDESS_MD5:
                sys.exit(f"{RAVDESS_ZIP} is incomplete or different: download it again")
        with zipfile.ZipFile(RAVDESS_ZIP) as z:
            names = sorted(n for n in z.namelist() if n.endswith(".wav") and "__MACOSX" not in n)
        print(f"extracting {len(names)} clips")
        with ProcessPoolExecutor() as pool:
            out = list(pool.map(extract_ravdess, names, chunksize=20))
        code = [os.path.basename(n)[:-4].split("-") for n in names]
        np.savez("ravdess.npz", names=names, speaker=np.array(["R" + c[6] for c in code]),
                 emotion=np.array([RAVDESS_EMOTION[c[2]] for c in code]), U=np.array([u for _, u in out]),
                 frames=np.concatenate([X for X, _ in out]), length=np.array([len(X) for X, _ in out]))
    R = dict(np.load("ravdess.npz"))
    R["start"] = np.r_[0, np.cumsum(R["length"])[:-1]]
    R["y"] = np.isin(R["emotion"], ["ANG", "FEA"]).astype(int)                # same rule as in CREMA-D
    return R


def cmn(U):
    """Cepstral mean normalization: subtract the clip's own MFCC means (removes a constant channel effect).
    It moves the mean and the percentiles; the spread, the slope and the deltas stay the same."""
    U = U.copy()
    for k in range(13):
        mean = U[:, UTT_NAMES.index(f"mfcc{k}_mean")].copy()
        for st in ("mean", "p10", "p50", "p90"):
            U[:, UTT_NAMES.index(f"mfcc{k}_{st}")] -= mean
    return U


def external_scores(C, U_train, R, U_tests, contrast, own_voice, n_calm=6):
    """SVM trained on CREMA-D and scored on one or more versions of the same RAVDESS clips (neutral clips stay NaN).
    With own_voice, each training speaker is also expressed relative to six of the speaker's own neutral clips."""
    test = np.flatnonzero(R["emotion"] != "NEU")
    y, happy = np.where(C["y"] == 1, 1, 0), C["emotion"] == "HAP"
    S = np.full((len(U_tests), len(SEEDS), len(R["y"])), np.nan)
    for s, seed in enumerate(SEEDS):
        rng = np.random.default_rng(100 + seed)
        calm = {p: rng.permutation(np.flatnonzero((C["speaker"] == p) & (C["emotion"] == "NEU")))[:n_calm]
                for p in np.unique(C["speaker"])}
        U = U_train.copy()
        if own_voice:
            for p, c in calm.items():
                U[C["speaker"] == p] -= np.nanmean(U_train[c], axis=0)
        train = np.setdiff1d(np.arange(len(y)), np.concatenate(list(calm.values())))
        if not contrast:
            train = train[~happy[train]]
        both = dict(U=np.concatenate([U, *(V[test] for V in U_tests)]), y=y, speaker=C["speaker"])
        S[:, s, test] = svm_score(both, train, np.arange(len(y), len(both["U"])), "speaker", seed).reshape(len(U_tests), -1)
    return S


def step9(n_calm=6):
    """External test: trained on all of CREMA-D, tested on RAVDESS, which is never used for training or tuning.
    Fixed before any RAVDESS result was seen: the four variants of step 7, equal level, and the emotion groups
      stress-like: anger, fear    calm: calm, sad, disgust    high arousal, not stress-like: happy, surprise
    Surprise is in no training set, so it shows whether contrast helps beyond the emotion it was trained with.
    The neutral clips of each RAVDESS actor are kept for calibration and are never tested, in any variant.
    Added AFTER seeing the results: the "one shift" and the CMN rows. "One shift" corrects only the recording
    conditions (one shift for all actors, neutral RAVDESS -> neutral CREMA-D), so it shows what the speaker's own voice
    adds to that. CMN is the standard remedy for channel effects and needs no neutral clips."""
    C, R = equal_level(load_features())[0], equal_level(load_ravdess())[0]
    actors = np.unique(R["speaker"])
    print(f"RAVDESS: {len(R['y'])} clips, {len(actors)} actors  "
          + "  ".join(f"{e} {np.sum(R['emotion'] == e)}" for e in RAVDESS_EMOTION.values()))
    for name, D in (("CREMA-D", C), ("RAVDESS", R)):                          # how different are the recordings?
        level = D["frames"][:, FRAME_NAMES.index("lp_residual_dB")] + D["frames"][:, FRAME_NAMES.index("lp_gain_dB")]
        spread = [np.ptp(np.percentile(level[i:i + n], [5, 95]))
                  for i, n, e in zip(D["start"], D["length"], D["emotion"]) if e == "NEU"]
        print(f"  level range inside a neutral clip, {name}: {np.median(spread):.1f} dB (median)")
    neutral = np.array([np.nanmean(R["U"][(R["speaker"] == a) & (R["emotion"] == "NEU")], axis=0) for a in actors])
    U_test = {"none": R["U"], "CMN": cmn(R["U"]),
              "one shift": R["U"] - neutral.mean(0) + np.nanmean(C["U"][C["emotion"] == "NEU"], axis=0),
              "own voice": R["U"] - neutral[np.searchsorted(actors, R["speaker"])]}

    def run(contrast, calibration):
        U = cmn(C["U"]) if calibration == "CMN" else C["U"]
        return external_scores(C, U, R, [U_test[calibration]], contrast, calibration == "own voice", n_calm)[0]

    surprise = R["emotion"] == "SUR"
    rate = lambda S, e: np.array([100 * np.mean(S[:, (R["speaker"] == a) & (R["emotion"] == e)] > 0) for a in actors])
    saved, R9 = {}, {}
    print(f"\nSVM trained on CREMA-D, tested on RAVDESS (interval over {len(actors)} actors)\n{HEAD}")
    for v, on in {"baseline": (False, "none"), "+ contrast": (True, "none"),
                  "+ calibration": (False, "own voice"), "proposed (both)": (True, "own voice"),
                  "baseline, one shift": (False, "one shift"), "+ contrast, one shift": (True, "one shift"),
                  "baseline, CMN": (False, "CMN"), "+ contrast, CMN": (True, "CMN")}.items():
        S = saved[v] = run(*on)
        R9[v] = new_speaker_rates(R, np.where(surprise, np.nan, S))           # surprise is reported by itself
        print_rates(v, R9[v], None if v == "baseline" else R9["baseline"])
    print("\nwhat each part adds, balanced accuracy (points):")
    for a, b in (("proposed (both)", "baseline, one shift"), ("proposed (both)", "+ contrast, one shift"),
                 ("proposed (both)", "+ calibration")):
        d = R9[a][:, 3] - R9[b][:, 3]
        print(f"  {a} - {b:22s}" + "{:+5.1f} [{:+.1f}, {:+.1f}]".format(*mean_ci(d)) + f"   Wilcoxon p = {stats.wilcoxon(d).pvalue:.2g}")
    print("\nsurprise (in no training set) called stress-like (%):")
    for v, S in saved.items():
        print("  {:22s}{:6.1f} [{:.1f}, {:.1f}]".format(v, *mean_ci(rate(S, "SUR"))))
    print("  proposed - calibration alone: {:+.1f} [{:+.1f}, {:+.1f}]".format(
        *mean_ci(rate(saved["proposed (both)"], "SUR") - rate(saved["+ calibration"], "SUR"))))
    order = ["CAL", "SAD", "DIS", "HAP", "SUR", "FEA", "ANG"]
    print("\ncalled stress-like by emotion (%):\n" + " " * 24 + "".join(f"{e:>7s}" for e in order))
    for v, S in saved.items():
        print(f"  {v:22s}" + "".join(f"{rate(S, e).mean():7.1f}" for e in order))
    np.savez("scores_step9.npz", **saved)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, (v, color, hatch) in enumerate((("baseline", "tab:orange", "//"), ("proposed (both)", "tab:blue", ""))):
        ci = np.array([mean_ci(rate(saved[v], e)) for e in order])
        ax.bar(np.arange(7) + 0.2 * (2 * i - 1), ci[:, 0], 0.38, yerr=[ci[:, 0] - ci[:, 1], ci[:, 2] - ci[:, 0]],
               capsize=3, color=color, alpha=0.75, hatch=hatch, label=v.replace(" (both)", ""))
    ax.set_xticks(range(7)); ax.set_xticklabels(["calm", "sad", "disgust", "happy", "surprise", "fear", "anger"])
    ax.set_ylim(0, 115); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("called stress-like (%)")
    ax.legend(loc="upper left", ncol=2); ax.set_title("trained on CREMA-D, tested on RAVDESS")
    show("step9_ravdess")
# >>> STEP 9 END


# >>> STEP 10 BEGIN
def loud_minus_quiet(x):
    """Distance in dB between the loud frames and the background of one clip."""
    e = 10 * np.log10(np.mean(frames_of(x - x.mean(), WIN) ** 2, axis=1) + 1e-10)
    return np.subtract(*np.percentile(e, [98, 10]))


def crema_background(name):
    """Spectrum of the quiet frames of one CREMA-D clip, and its loud-minus-quiet distance."""
    x = wavfile.read(f"{WAV_DIR}/{name}.wav")[1] / 32768.0
    f = frames_of(x - x.mean(), WIN)
    e = 10 * np.log10(np.mean(f ** 2, axis=1) + 1e-10)
    p = np.mean(np.abs(np.fft.rfft(f[e <= np.percentile(e, 10)] * np.hanning(WIN), axis=1)) ** 2, axis=0)
    return p / p.sum(), loud_minus_quiet(x)


def background(n, spectrum, seed):
    """Random noise with the given power spectrum and RMS 1."""
    w = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    v = np.fft.irfft(w * np.sqrt(np.interp(np.linspace(0, 1, len(w)), np.linspace(0, 1, len(spectrum)), spectrum)), n)
    return v / np.sqrt(np.mean(v ** 2))


def noise_level(names, spectrum, target):
    """Noise level (dB) that gives the neutral clips of one actor the target loud-minus-quiet distance (bisection)."""
    clips = [read_ravdess(n) for n in names]
    noise = [background(len(x), spectrum, 900 + i) for i, x in enumerate(clips)]
    low, high = -110.0, -10.0
    for _ in range(30):
        mid = (low + high) / 2
        if np.median([loud_minus_quiet(x + 10 ** (mid / 20) * v) for x, v in zip(clips, noise)]) > target:
            low = mid
        else:
            high = mid
    return mid


def extract_noisy(name, spectrum, level, seed):
    x = read_ravdess(name)
    return extract(x + 10 ** (level / 20) * background(len(x), spectrum, seed))


def step10():
    """Why does the baseline fail on RAVDESS? Test of one cause: background noise like that of CREMA-D is added to the
    RAVDESS clips; the models, trained on unchanged CREMA-D, stay the same. Planned AFTER seeing step 9; the prediction
    (the baseline gets better) was written down before the test. This is a diagnosis, not a remedy."""
    C, R = load_features(), load_ravdess()
    actors, neutral = np.unique(R["speaker"]), R["emotion"] == "NEU"
    with ProcessPoolExecutor() as pool:
        spectra, distance = zip(*pool.map(crema_background, C["names"][C["emotion"] == "NEU"], chunksize=20))
        spectrum, target = np.mean(spectra, axis=0), np.median(distance)
        names = [list(R["names"][(R["speaker"] == a) & neutral]) for a in actors]
        level = np.array(list(pool.map(noise_level, names, repeat(spectrum), repeat(target))))[np.searchsorted(actors, R["speaker"])]
        versions = {"original": R}
        for weaker in (20, 10, 0):
            out = list(pool.map(extract_noisy, R["names"], repeat(spectrum), level - weaker, range(len(level)), chunksize=20))
            length = np.array([len(X) for X, _ in out])
            versions[f"noise {weaker} dB weaker" if weaker else "noise as in CREMA-D"] = dict(
                R, U=np.array([u for _, u in out]), frames=np.concatenate([X for X, _ in out]), length=length,
                start=np.r_[0, np.cumsum(length)[:-1]])
    print(f"loud minus quiet in neutral CREMA-D clips: {target:.1f} dB (median); noise is added to reach the same in RAVDESS")
    C = equal_level(C)[0]
    U = [equal_level(V)[0]["U"] for V in versions.values()]
    own = [u - np.array([np.nanmean(u[(R["speaker"] == a) & neutral], axis=0) for a in actors])[np.searchsorted(actors, R["speaker"])]
           for u in U]
    calm = np.isin(R["emotion"], ["CAL", "SAD", "DIS"])
    rows, saved = {}, {}
    for model, tests, on in (("baseline", U, False), ("proposed", own, True)):
        S = external_scores(C, C["U"], R, tests, contrast=on, own_voice=on)
        print(f"\n{model}\n{HEAD}")
        for v, s in zip(versions, S):
            rows[model, v] = new_speaker_rates(R, np.where(R["emotion"] == "SUR", np.nan, s))
            saved[f"{model}, {v}"] = s
            print_rates(v, rows[model, v], None if v == "original" else rows[model, "original"])
            auc = np.mean([np.mean(x[R["y"] == 1][:, None] > x[calm][None]) for x in s])
            surprise = np.mean([np.mean(s[:, (R["speaker"] == a) & (R["emotion"] == "SUR")] > 0) for a in actors])
            print(f"      AUC stress-like vs calm {auc:.2f}   surprise called stress-like {100 * surprise:.1f}%")
    d = rows["proposed", "noise as in CREMA-D"][:, 3] - rows["baseline", "noise as in CREMA-D"][:, 3]
    print("\nwith noise as in CREMA-D, proposed - baseline: {:+.1f} [{:+.1f}, {:+.1f}] points".format(*mean_ci(d))
          + f"   Wilcoxon p = {stats.wilcoxon(d).pvalue:.2g}")
    np.savez("scores_step10.npz", **saved)

    fig, ax = plt.subplots(figsize=(7.5, 4))
    for col, name, color, fmt in ((2, "happy", "tab:orange", "s--"), (1, "calm", "tab:blue", "o-")):
        ci = np.array([mean_ci(rows["baseline", v][:, col]) for v in versions])
        ax.errorbar(range(4), ci[:, 0], [ci[:, 0] - ci[:, 1], ci[:, 2] - ci[:, 0]], fmt=fmt, color=color, capsize=3, ms=7, label=name)
    ax.set_xticks(range(4)); ax.set_xticklabels(["none\n(original)", "20 dB\nweaker", "10 dB\nweaker", "as in\nCREMA-D"])
    ax.set_xlabel("background noise added to RAVDESS"); ax.set_ylabel("called stress-like (%)")
    ax.set_ylim(0, 105); ax.legend(loc="lower left"); ax.set_title("baseline: noise fixes much for calm speech, little for happy speech", fontsize=12)
    show("step10_noise")
# >>> STEP 10 END


# >>> STEP 11 BEGIN
EARS_URL = "https://github.com/facebookresearch/ears_dataset/releases/download/dataset/"     # CC BY-NC 4.0
EARS_EMOTION = {"anger": "ANG", "fear": "FEA", "serenity": "CAL", "sadness": "SAD", "disgust": "DIS", "amusement": "HAP",
                "extasy": "HAP", "neutral": "NEU", "amazement": "SUR", "distress": "DST"}
EARS_PILOT = [f"p{i:03d}" for i in range(1, 8)]                               # only to check the cutting, never scored


class WebFile(io.RawIOBase):
    """A file on the web that is read in pieces: 20 small files are needed from each zip file of 600 MB."""
    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = int(self.get(0, 0).headers["Content-Range"].split("/")[1])

    def get(self, first, last):
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={first}-{last}"})
        for attempt in range(5):
            try:
                r = urllib.request.urlopen(request, timeout=120)
                r.body = r.read()
                return r
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        b[:n] = self.get(self.pos, self.pos + n - 1).body
        self.pos += n
        return n


def cut(x, seconds=2.5):
    """Remove the silence at both ends (more than 40 dB below the loudest 10 ms), then cut into pieces of 2.5 s."""
    e = 10 * np.log10(np.mean(x[:len(x) // HOP * HOP].reshape(-1, HOP) ** 2, axis=1) + 1e-12)
    loud = np.flatnonzero(e > e.max() - 40)
    x, n = x[loud[0] * HOP:(loud[-1] + 1) * HOP], int(seconds * FS)
    return [x[i:i + n] for i in range(0, len(x) - n + 1, n)] or [x]


def extract_ears(speaker):
    """All pieces of one EARS speaker -> utterance vectors at equal level. Only these are kept, not the audio."""
    path = f"ears_parts/{speaker}.npz"
    if os.path.exists(path):
        return path
    files = [(f"emo_{e}_{kind}", e, kind) for kind in ("sentences", "freeform") for e in EARS_EMOTION
             if (e, kind) != ("neutral", "freeform")] + [("sentences_01_regular", "reading", "reading")]
    U, emotion, kinds = [], [], []
    with zipfile.ZipFile(io.BufferedReader(WebFile(EARS_URL + speaker + ".zip"), 1 << 20)) as z:
        for name, e, kind in files:
            if f"{speaker}/{name}.wav" not in z.namelist():
                print(f"  {speaker}: {name} is missing", flush=True)
                continue
            fs, x = wavfile.read(io.BytesIO(z.read(f"{speaker}/{name}.wav")))
            x = x.astype(float) / (1.0 if x.dtype.kind == "f" else np.iinfo(x.dtype).max)
            for piece in cut(signal.resample_poly(x - x.mean(), 1, fs // FS)):
                X, u = extract(piece)
                D = dict(frames=X, U=u[None], length=np.array([len(X)]), start=np.array([0]))
                U.append(equal_level(D)[0]["U"][0]); emotion.append(e); kinds.append(kind)
    np.savez(path, U=np.array(U), name=emotion, kind=kinds, speaker=[speaker] * len(U))
    return path


def load_ears():
    """EARS (Richter et al., 2024): 107 other speakers, an anechoic room, other texts."""
    if not os.path.exists("ears.npz"):
        os.makedirs("ears_parts", exist_ok=True)
        print("reading EARS from GitHub (about 5 GB, nothing but the features is kept)", flush=True)
        with ProcessPoolExecutor(8) as pool:
            parts = [np.load(p) for p in pool.map(extract_ears, [f"p{i:03d}" for i in range(1, 108)])]
        np.savez("ears.npz", **{k: np.concatenate([p[k] for p in parts]) for k in ("U", "name", "kind", "speaker")})
    return dict(np.load("ears.npz"))


def step11(n_calm=6):
    """Confirmation test: 100 speakers of EARS. Every rule below was written down before any EARS audio was opened
    (confirmation_protocol.md): the clips, the groups, the variants, the three tests and their order.
    The models are those of step 9, trained on CREMA-D only; nothing is tuned on EARS."""
    C, A = equal_level(load_features())[0], load_ears()
    shift = np.nanmean(C["U"][C["emotion"] == "NEU"], axis=0)
    A = {k: v[~np.isin(A["speaker"], EARS_PILOT)] for k, v in A.items()}
    code = np.array([EARS_EMOTION.get(f, "") for f in A["name"]])
    saved = {}

    def run(kind, own="neutral"):
        """All variants on the clips of one kind; `own` = the clips from which the speaker's own voice is measured."""
        own_clip = (A["name"] == own) & (A["kind"] == ("reading" if own == "reading" else "sentences"))
        test = (A["kind"] == kind) & (A["name"] != "neutral")
        need = [set(A["speaker"][own_clip])] + [set(A["speaker"][test & (A["name"] == e)]) for e in EARS_EMOTION if e != "neutral"]
        people = np.array(sorted(set.intersection(*need)))
        test &= np.isin(A["speaker"], people)
        R = dict(speaker=A["speaker"][test], emotion=code[test], U=A["U"][test], y=np.isin(code[test], ["ANG", "FEA"]).astype(int))
        voice = np.array([np.nanmean(A["U"][own_clip & (A["speaker"] == p)], axis=0) for p in people])
        U = {"none": R["U"], "one shift": R["U"] - np.nanmean(voice, axis=0) + shift,
             "own voice": R["U"] - voice[np.searchsorted(people, R["speaker"])]}
        print(f"\n{kind}, own voice from: {own}   {len(people)} speakers, {test.sum()} clips\n{HEAD}")
        S, B = {}, {}
        side = np.isin(R["emotion"], ["SUR", "DST"])                          # reported by themselves
        for v, contrast, c in (("baseline", False, "none"), ("+ contrast", True, "none"), ("+ calibration", False, "own voice"),
                               ("proposed (both)", True, "own voice"), ("baseline, one shift", False, "one shift")):
            S[v] = external_scores(C, C["U"], R, [U[c]], contrast, c == "own voice", n_calm)[0]
            B[v] = new_speaker_rates(R, np.where(side, np.nan, S[v]))
            print_rates(v, B[v], None if v == "baseline" else B["baseline"])
        names = [e for e in EARS_EMOTION if e != "neutral"]
        file = A["name"][test]
        print("  called stress-like (%)  " + "".join(f"{e[:9]:>11s}" for e in names))
        for v in S:
            rate = [np.mean([100 * np.mean(S[v][:, (R["speaker"] == p) & (file == e)] > 0) for p in people]) for e in names]
            print(f"    {v:22s}" + "".join(f"{r:11.1f}" for r in rate))
        saved.update({f"{kind}, {own}, {v}": s for v, s in S.items()})
        return B

    B = run("sentences")
    print("\nconfirmatory tests, in the fixed order (a test that fails ends them):")
    alive = True
    for i, other in enumerate(("baseline", "baseline, one shift", "+ calibration"), 1):
        d = B["proposed (both)"][:, 3] - B[other][:, 3]
        p = stats.wilcoxon(d).pvalue
        alive &= bool(d.mean() > 0 and p < 0.05)
        print(f"  {i}. proposed - {other:20s}" + "{:+5.1f} [{:+.1f}, {:+.1f}]".format(*mean_ci(d)) + f"   p = {p:.2g}   "
              + ("confirmed" if alive else "not confirmed"))
    print("\nsecondary, only described:")
    for kind, own in (("freeform", "neutral"), ("sentences", "reading")):
        B = run(kind, own)
        for other in ("baseline", "baseline, one shift", "+ calibration"):
            print(f"  proposed - {other:20s}" + "{:+5.1f} [{:+.1f}, {:+.1f}]".format(*mean_ci(B["proposed (both)"][:, 3] - B[other][:, 3])))
    np.savez("scores_step11.npz", **saved)
# >>> STEP 11 END


# >>> STEP 12 BEGIN
PRETRAINED = {"wav2vec 2.0": "facebook/wav2vec2-base", "WavLM": "microsoft/wavlm-base-plus"}


def embed(model, clips):
    """Mean over time and over the 12 transformer layers -> 768 values per clip. The network is frozen."""
    import torch
    out = []
    for x in clips:
        x = np.asarray(x, dtype=np.float32)
        x = (x - x.mean()) / (x.std() + 1e-7)                                 # zero mean, unit variance = equal level
        with torch.no_grad():
            h = model(torch.from_numpy(x)[None], output_hidden_states=True).hidden_states[1:]
        out.append(torch.stack(h).mean(dim=(0, 1, 2)).numpy())
        if len(out) % 500 == 0:
            print(f"    {len(out)} clips", flush=True)
    return np.array(out)


def load_embeddings(tag, address):
    path = f"embeddings_{address.split('/')[1]}.npz"
    if not os.path.exists(path):
        from transformers import AutoModel
        model = AutoModel.from_pretrained(address).eval()
        crema = (wavfile.read(f"{WAV_DIR}/{n}.wav")[1] / 32768.0 for n in load_features()["names"])
        print(f"  {tag}: CREMA-D", flush=True)
        a = embed(model, crema)
        print(f"  {tag}: RAVDESS", flush=True)
        np.savez(path, crema=a, ravdess=embed(model, map(read_ravdess, load_ravdess()["names"])))
    return np.load(path)


def step12():
    """Do stronger models make the same two mistakes? Two pretrained networks, frozen, take the place of the features;
    the SVM, the folds and the variants stay as in steps 3, 7 and 9. The rules were written down before any result
    (confirmation_protocol.md). The same table for our own features: steps 3, 8 (equal level) and 9.
    Needs once: pip install transformers"""
    C, R = load_features(), load_ravdess()
    actors, surprise = np.unique(R["speaker"]), R["emotion"] == "SUR"
    saved = {}
    for tag, address in PRETRAINED.items():
        E = load_embeddings(tag, address)
        c, r = dict(C, U=E["crema"]), dict(R, U=E["ravdess"])
        print(f"\n===== {tag}: {c['U'].shape[1]} values per clip")
        S = cross_validate(svm_score, c, tag)
        report(c, S, tag)
        saved[f"{tag}, overlap"] = S
        voice = np.array([np.nanmean(r["U"][(R["speaker"] == a) & (R["emotion"] == "NEU")], axis=0) for a in actors])
        own = r["U"] - voice[np.searchsorted(actors, R["speaker"])]
        rates = {}
        for place in ("CREMA-D, new speakers", "RAVDESS"):
            print(f"{place}\n{HEAD}")
            for v, contrast, calibration in (("baseline", False, False), ("+ contrast", True, False),
                                             ("+ calibration", False, True), ("proposed (both)", True, True)):
                if place == "RAVDESS":
                    s = external_scores(c, c["U"], r, [own if calibration else r["U"]], contrast, calibration)[0]
                    rates[place, v] = new_speaker_rates(R, np.where(surprise, np.nan, s))
                else:
                    s = new_speaker_scores(c, svm_score, contrast, calibration)
                    rates[place, v] = new_speaker_rates(C, s)
                saved[f"{tag}, {place}, {v}"] = s
                print_rates(v, rates[place, v], None if v == "baseline" else rates[place, "baseline"])
        interval = lambda place, col: "{:.1f} [{:.1f}, {:.1f}]".format(*mean_ci(rates[place, "baseline"][:, col]))
        print(f"mistake 1, arousal:    happy called stress-like, baseline, CREMA-D {interval('CREMA-D, new speakers', 2)}%")
        print(f"mistake 2, recording:  calm called stress-like, baseline, CREMA-D {interval('CREMA-D, new speakers', 1)}%"
              f"   RAVDESS {interval('RAVDESS', 1)}%")
    np.savez("scores_step12.npz", **saved)
# >>> STEP 12 END


# >>> INTERFACE BEGIN
def interface(n_calm=6, seed=0):
    """Train the two models of the demo page (index.html) on all of CREMA-D and write them to web/model.npz:
      excited:      calibration only; it also reacts to happy speech, so it follows arousal
      stress_like:  the proposed system, calibration + contrast"""
    D = equal_level(load_features())[0]
    y, happy = np.where(D["y"] == 1, 1, 0), D["emotion"] == "HAP"
    rng, U, calm = np.random.default_rng(100 + seed), D["U"].copy(), []
    for p in np.unique(D["speaker"]):
        own = D["speaker"] == p
        c = rng.permutation(np.flatnonzero(own & (D["emotion"] == "NEU")))[:n_calm]
        U[own] -= np.nanmean(D["U"][c], axis=0)
        calm.append(c)
    keep = np.setdiff1d(np.arange(len(y)), np.concatenate(calm))
    model = {}
    for name, train in (("excited", keep[~happy[keep]]), ("stress_like", keep)):
        mean, sd = np.nanmean(U[train], axis=0), np.nanstd(U[train], axis=0) + 1e-6
        m = fit_svm(standardize(U[train])[0], y[train], D["speaker"][train], "speaker", seed)
        model.update({f"{name}_{k}": np.asarray(v, dtype=np.float32) for k, v in dict(
            mean=mean, sd=sd, vectors=m.support_vectors_, weights=m.dual_coef_[0], bias=m.intercept_[0], gamma=m._gamma).items()})
        print(f"{name}: {len(train)} training clips, {len(m.support_vectors_)} support vectors, C = {m.C}")
    os.makedirs("web", exist_ok=True)
    np.savez_compressed("web/model.npz", **model)
    print(f"web/model.npz: {os.path.getsize('web/model.npz') / 1e6:.1f} MB")


def demo_score(model, name, U):
    """Decision value of an exported model with numpy alone: > 0 means the class is detected."""
    z = np.nan_to_num((U - model[f"{name}_mean"]) / model[f"{name}_sd"])
    d = ((z[:, None] - model[f"{name}_vectors"][None]) ** 2).sum(-1)
    return np.exp(-model[f"{name}_gamma"] * d) @ model[f"{name}_weights"] + model[f"{name}_bias"]
# >>> INTERFACE END


STEPS = {"download": download, "1": step1, "2": step2, "3": step3, "4": step4, "5": step5, "6": step6, "7": step7, "8": step8, "9": step9, "10": step10,
         "11": step11, "interface": interface, "12": step12}



class Tee:
    """Print to the screen and to a file at the same time."""
    def __init__(self, *outputs):
        self.outputs = outputs

    def write(self, text):
        for o in self.outputs:
            o.write(text)

    def flush(self):
        for o in self.outputs:
            o.flush()

    def isatty(self):
        return False                                 # no colour codes in the result file

    def __getattr__(self, name):                     # everything else (encoding, ...) as on the screen
        return getattr(self.outputs[0], name)


def result_file(step):
    return f"results/{'step' if step.isdigit() else ''}{step}.txt"


def run_step(step):
    """Run one step. Its result file gets the final name only when the step has finished."""
    os.makedirs("results", exist_ok=True)
    path, screen = result_file(step), sys.stdout
    with open(path + ".part", "w", encoding="utf-8") as f:
        sys.stdout = Tee(screen, f)
        try:
            STEPS[step]()
        finally:
            sys.stdout = screen
    os.replace(path + ".part", path)


def run_all():
    """Run every step in order, each in its own process. Finished steps are skipped."""
    import torch.nn                                                           # stop now, not in step 4, if it is missing
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)            # keep Windows awake while this runs
    for step in STEPS:
        if os.path.exists(result_file(step)):
            print(f"[{step}] already done, see {result_file(step)}", flush=True)
            continue
        print(f"\n[{step}] started at {time.strftime('%H:%M')}", flush=True)
        start = time.time()
        if subprocess.run([sys.executable, os.path.abspath(__file__), step, "--save"]).returncode:
            sys.exit(f"[{step}] stopped with an error (see above). Run the same command to continue from here.")
        print(f"[{step}] finished in {(time.time() - start) / 60:.0f} min", flush=True)
    print("\nall steps finished: numbers in results/, figures in figures/")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if args == ["all"]:
        run_all()
    elif args and args[0] in STEPS:
        run_step(args[0])
    else:
        print(__doc__)
