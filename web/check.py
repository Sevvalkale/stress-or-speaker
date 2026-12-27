"""How far can the two scores of the demo page be trusted on new recordings? (exploratory, made after step 11)
Run it in the main folder, after steps 9 and 11:   python web/check.py
excitement  = calibration only;  stress-like = proposed system. Both were trained on CREMA-D only.
"3 clips" = the mean score of three clips of the same speaker and emotion, as when a user records three times."""
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
sys.argv = ["check.py"]
import stress_detection as sd


def rates(score, speaker, emotion, high, low, n):
    """One row per speaker: AUC, share of `high` with a score above 0, share of `low` with a score above 0 (%)."""
    rng, out = np.random.default_rng(0), []
    for p in np.unique(speaker):
        groups = []
        for emotions in (high, low):
            v = []
            for e in emotions:
                x = rng.permutation(score[(speaker == p) & (emotion == e) & np.isfinite(score)])
                v += [x[i:i + n].mean() for i in range(0, len(x) - n + 1, n)]
            groups.append(np.array(v))
        a, b = groups
        if len(a) and len(b):
            out.append((100 * np.mean(a[:, None] > b[None]), 100 * np.mean(a > 0), 100 * np.mean(b > 0)))
    return np.array(out)


def main():
    R, A = sd.load_ravdess(), sd.load_ears()
    A = {k: v[~np.isin(A["speaker"], sd.EARS_PILOT)] for k, v in A.items()}
    code = np.array([sd.EARS_EMOTION.get(name, "") for name in A["name"]])
    s9, s11 = np.load("scores_step9.npz"), np.load("scores_step11.npz")
    sets = [("RAVDESS", R["speaker"], R["emotion"], s9, "")]
    for kind in ("sentences", "freeform"):
        rows = (A["kind"] == kind) & (A["name"] != "neutral")
        sets.append((f"EARS {kind}", A["speaker"][rows], code[rows], s11, f"{kind}, neutral, "))
    questions = (("excited speech (anger, fear, happy, surprise) or calm and sad speech?", "+ calibration",
                  ["ANG", "FEA", "HAP", "SUR"], ["CAL", "SAD"]),
                 ("stress-like speech (anger, fear) or happy speech?", "proposed (both)", ["ANG", "FEA"], ["HAP"]))
    for question, system, high, low in questions:
        print(f"\n{question}   score: {system}\n{'':16s}clips          AUC            first called yes     second called yes")
        for name, speaker, emotion, S, key in sets:
            for n in (1, 3):
                r = rates(S[key + system].mean(0), speaker, emotion, high, low, n)
                print(f"  {name:16s}{n}  " + "   ".join("{:5.1f} [{:.1f}, {:.1f}]".format(*sd.mean_ci(c)) for c in r.T))


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    screen = sys.stdout
    with open("results/interface_check.txt", "w", encoding="utf-8") as f:
        sys.stdout = sd.Tee(screen, f)
        main()
        sys.stdout = screen
