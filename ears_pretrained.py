"""WavLM on EARS (100 speakers, sentences), without and with noise matching. The rules were written down before any score
(protocol_wavlm_ears.md). Run after steps 2, 11 and 12, in the same folder:   python ears_pretrained.py
Reads the audio of EARS from GitHub (nothing but the vectors is kept). If it stops, run it again: it goes on where it was."""
import io
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.argv = [sys.argv[0], "--save"]
import stress_detection as sd

PEOPLE = [f"p{i:03d}" for i in range(8, 108)]
FOLDER = "ears_wavlm"


def pieces_of(speaker):
    """The pieces of step 11, in the same order."""
    if all(os.path.exists(f"{FOLDER}/{speaker}_{v}.npz") for v in ("original", "noise")):
        return speaker, None, None
    pieces, name = [], []
    with zipfile.ZipFile(io.BufferedReader(sd.WebFile(sd.EARS_URL + speaker + ".zip"), 1 << 20)) as z:
        for e in sd.EARS_EMOTION:
            f = f"{speaker}/emo_{e}_sentences.wav"
            if f in z.namelist():
                fs, x = sd.wavfile.read(io.BytesIO(z.read(f)))
                x = x.astype(float) / (1.0 if x.dtype.kind == "f" else np.iinfo(x.dtype).max)
                new = sd.cut(sd.signal.resample_poly(x - x.mean(), 1, fs // sd.FS))
                pieces += new
                name += [e] * len(new)
    return speaker, pieces, name


def embed_all():
    from transformers import AutoModel
    import torch
    noise = np.load("ears_noise_levels.npz")                                  # made by noise_match_ears.py
    level = dict(zip(noise["speaker"], noise["level"]))
    model = AutoModel.from_pretrained(sd.PRETRAINED["WavLM"]).eval()
    os.makedirs(FOLDER, exist_ok=True)
    start, count = time.time(), 0
    with ThreadPoolExecutor(3) as pool:                                       # three downloads run ahead of the network
        jobs = {}
        for i, p in enumerate(PEOPLE):
            for q in PEOPLE[i:i + 6]:
                if q not in jobs:
                    jobs[q] = pool.submit(pieces_of, q)
            _, pieces, name = jobs.pop(p).result()
            jobs[p] = None
            if pieces is None:
                continue
            noisy = [x + 10 ** (level[p] / 20) * sd.background(len(x), noise["spectrum"], k) for k, x in enumerate(pieces)]
            for version, clips in (("original", pieces), ("noise", noisy)):
                np.savez(f"{FOLDER}/{p}_{version}.npz", U=sd.embed(model, clips), name=name)
            count += 1
            left = (time.time() - start) / count * (len(PEOPLE) - i - 1) / 60
            print(f"  {p}: {len(pieces)} pieces   ({i + 1}/{len(PEOPLE)}, about {left:.0f} min left)", flush=True)


def main():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)            # keep Windows awake while this runs
    embed_all()
    A = sd.load_ears()
    a = np.isin(A["speaker"], PEOPLE) & (A["kind"] == "sentences")
    speaker, name = A["speaker"][a], A["name"][a]
    U = {}
    for tag, version in (("", "original"), (" +N", "noise")):
        parts = [np.load(f"{FOLDER}/{p}_{version}.npz") for p in PEOPLE]
        assert np.array_equal(np.concatenate([q["name"] for q in parts]), name), "the pieces differ from step 11"
        U[tag] = np.concatenate([q["U"] for q in parts])
    C = dict(sd.load_features(), U=np.load("embeddings_wavlm-base-plus.npz")["crema"])
    mean = np.mean(C["U"][C["emotion"] == "NEU"], axis=0)
    neutral = name == "neutral"
    t = ~neutral
    code = np.array([sd.EARS_EMOTION[e] for e in name[t]])
    R = dict(speaker=speaker[t], emotion=code, y=np.isin(code, ["ANG", "FEA"]).astype(int))
    tests = {}
    for tag, V in U.items():
        voice = np.array([V[neutral & (speaker == p)].mean(axis=0) for p in PEOPLE])
        tests["baseline" + tag] = V[t]
        tests["common shift" + tag] = V[t] - voice.mean(axis=0) + mean
        tests["proposed" + tag] = V[t] - voice[np.searchsorted(PEOPLE, speaker[t])]
    print("all vectors ready, now the SVM (about 10 to 20 min)", flush=True)
    S = {}
    for names, on in (([k for k in tests if not k.startswith("proposed")], False), ([k for k in tests if k.startswith("proposed")], True)):
        S.update(zip(names, sd.external_scores(C, C["U"], R, [tests[k] for k in names], on, on)))
    np.savez("scores_ears_wavlm.npz", **S)
    B = {k: sd.new_speaker_rates(R, np.where(np.isin(code, ["SUR", "DST"]), np.nan, S[k])) for k in tests}
    os.makedirs("results", exist_ok=True)
    with open("results/ears_wavlm.txt", "w", encoding="utf-8") as f:
        out = sys.stdout
        sys.stdout = sd.Tee(out, f)
        print(f"WavLM on EARS sentences: {len(PEOPLE)} speakers, {t.sum()} pieces; trained on CREMA-D\n{sd.HEAD}")
        for k, r in B.items():
            sd.print_rates(k, r)
        print("tests in the fixed order, level 0.025")
        alive = True
        for i, (x, y) in enumerate((("proposed", "common shift"), ("proposed +N", "proposed"), ("proposed +N", "common shift +N")), 1):
            d = B[x][:, 3] - B[y][:, 3]
            p = sd.stats.wilcoxon(d).pvalue
            alive &= bool(d.mean() > 0 and p < 0.025)
            print(f"  {i}. {x} - {y}: " + "{:+.1f} [{:+.1f}, {:+.1f}]".format(*sd.mean_ci(d)) + f"   p = {p:.2g}   {'passed' if alive else 'not passed'}")
        print("described: proposed minus common shift")
        for col, what in ((2, "happy false alarm"), (4, "AUC vs happy"), (0, "stress-like found")):
            print(f"  {what}: " + "{:+.1f} [{:+.1f}, {:+.1f}]".format(*sd.mean_ci(B["proposed"][:, col] - B["common shift"][:, col])))
        for k in ("proposed", "proposed +N"):
            print(f"  {k}, AUC vs happy: " + "{:.1f} [{:.1f}, {:.1f}]".format(*sd.mean_ci(B[k][:, 4])) + "   (chance: 50)")
        sys.stdout = out


if __name__ == "__main__":
    main()
