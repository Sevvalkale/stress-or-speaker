"""Noise matching on EARS. Rules: protocol_noise_matching.md (written first).
Run in the folder with stress_detection.py, features.npz and ears.npz:  python noise_match_ears.py [pilot]"""
import io
import os
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import numpy as np

PILOT = "pilot" in sys.argv
sys.argv = ["noise_match_ears.py", "--save"]
sys.path.insert(0, os.environ.get("STRESS_DIR", "."))
import stress_detection as sd

TARGET_FILE = "crema_noise.npz"


def crema_noise():
    """Noise spectrum and target distance of the neutral CREMA-D clips (step 10)."""
    if not os.path.exists(TARGET_FILE):
        C = sd.load_features()
        with ProcessPoolExecutor() as pool:
            spectra, distance = zip(*pool.map(sd.crema_background, C["names"][C["emotion"] == "NEU"], chunksize=20))
        np.savez(TARGET_FILE, spectrum=np.mean(spectra, axis=0), target=np.median(distance))
    return dict(np.load(TARGET_FILE))


def level_for(pieces, spectrum, target):
    """Bisection as in step 10, on the speaker's neutral pieces."""
    noise = [sd.background(len(x), spectrum, 900 + i) for i, x in enumerate(pieces)]
    low, high = -110.0, -10.0
    for _ in range(30):
        mid = (low + high) / 2
        if np.median([sd.loud_minus_quiet(x + 10 ** (mid / 20) * v) for x, v in zip(pieces, noise)]) > target:
            low = mid
        else:
            high = mid
    return mid


def speaker(p, spectrum, target):
    path = f"ears_noise/{p}.npz"
    if os.path.exists(path):
        return path
    files = [(f"emo_{e}_{k}", e, k) for k in ("sentences", "freeform") for e in sd.EARS_EMOTION if (e, k) != ("neutral", "freeform")]
    pieces, name, kind = [], [], []
    with zipfile.ZipFile(io.BufferedReader(sd.WebFile(sd.EARS_URL + p + ".zip"), 1 << 20)) as z:
        for f, e, k in files:
            if f"{p}/{f}.wav" not in z.namelist():
                continue
            fs, x = sd.wavfile.read(io.BytesIO(z.read(f"{p}/{f}.wav")))
            x = x.astype(float) / (1.0 if x.dtype.kind == "f" else np.iinfo(x.dtype).max)
            for piece in sd.cut(sd.signal.resample_poly(x - x.mean(), 1, fs // sd.FS)):
                pieces.append(piece); name.append(e); kind.append(k)
    level = level_for([x for x, e in zip(pieces, name) if e == "neutral"], spectrum, target)
    U = []
    for i, x in enumerate(pieces):
        X, u = sd.extract(x + 10 ** (level / 20) * sd.background(len(x), spectrum, i))
        U.append(sd.equal_level(dict(frames=X, U=u[None], length=np.array([len(X)]), start=np.array([0])))[0]["U"][0])
    before = np.median([sd.loud_minus_quiet(x) for x, e in zip(pieces, name) if e == "neutral"])
    np.savez(path, U=np.array(U), name=name, kind=kind, speaker=[p] * len(U), level=level, before=before)
    print(f"  {p}: {len(U)} pieces, neutral loud minus quiet {before:.1f} dB, noise level {level:.1f} dB", flush=True)
    return path


def load_noisy(people):
    n = crema_noise()
    os.makedirs("ears_noise", exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        parts = [np.load(p) for p in pool.map(speaker, people, repeat(n["spectrum"]), repeat(float(n["target"])))]
    return {k: np.concatenate([p[k] for p in parts]) for k in ("U", "name", "kind", "speaker")}


def main():
    if PILOT:
        N, A = load_noisy(sd.EARS_PILOT), sd.load_ears()
        a = np.isin(A["speaker"], sd.EARS_PILOT) & (A["kind"] != "reading")
        same = all(np.array_equal(N[k], A[k][a]) for k in ("name", "kind", "speaker"))
        print(f"pilot: {len(N['U'])} pieces, same order as ears.npz: {same}, missing values {np.isnan(N['U']).mean():.4f}")
        return
    C, A = sd.equal_level(sd.load_features())[0], sd.load_ears()
    people = np.unique(A["speaker"][~np.isin(A["speaker"], sd.EARS_PILOT)])
    A = {k: v[np.isin(A["speaker"], people) & (A["kind"] != "reading")] for k, v in A.items()}
    N = load_noisy(people)
    assert all(np.array_equal(N[k], A[k]) for k in ("name", "kind", "speaker"))
    code = np.array([sd.EARS_EMOTION[e] for e in A["name"]])
    shift = np.nanmean(C["U"][C["emotion"] == "NEU"], axis=0)
    neutral = A["name"] == "neutral"
    saved, B = {}, {}
    for kind in ("sentences", "freeform"):
        t = (A["kind"] == kind) & ~neutral
        R = dict(speaker=A["speaker"][t], emotion=code[t], y=np.isin(code[t], ["ANG", "FEA"]).astype(int))
        print(f"\n{kind}: {len(np.unique(R['speaker']))} speakers, {t.sum()} pieces\n{sd.HEAD}")
        for tag, U in (("", A["U"]), (" +N", N["U"])):
            voice = np.array([np.nanmean(U[neutral & (A["speaker"] == p)], axis=0) for p in people])
            own = U[t] - voice[np.searchsorted(people, R["speaker"])]
            common = U[t] - np.nanmean(voice, axis=0) + shift
            for v, u, on in (("baseline", U[t], False), ("baseline + common shift", common, False), ("proposed", own, True)):
                s = sd.external_scores(C, C["U"], dict(R, U=u), [u], on, on)[0]
                saved[f"{kind}, {v}{tag}"] = s
                B[kind, v + tag] = sd.new_speaker_rates(R, np.where(np.isin(R["emotion"], ["SUR", "DST"]), np.nan, s))
                sd.print_rates(v + tag, B[kind, v + tag])
    np.savez("scores_noise_match.npz", **saved)
    for kind in ("sentences", "freeform"):
        print(f"\n{'tests in the fixed order, level 0.025' if kind == 'sentences' else 'free speech, only described'}")
        alive = True
        for i, other in enumerate(("proposed", "baseline + common shift", "baseline + common shift +N"), 1):
            d = B[kind, "proposed +N"][:, 3] - B[kind, other][:, 3]
            p = sd.stats.wilcoxon(d).pvalue
            alive &= bool(d.mean() > 0 and p < 0.025)
            print(f"  {i}. proposed +N - {other:28s}" + "{:+5.1f} [{:+.1f}, {:+.1f}]".format(*sd.mean_ci(d)) + f"   p = {p:.2g}"
                  + (f"   {'passed' if alive else 'not passed'}" if kind == "sentences" else ""))


if __name__ == "__main__":
    main()
