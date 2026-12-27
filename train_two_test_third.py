"""Train on two datasets, test on the third. Rules: protocol_two_datasets.md (written first)."""
import os
import sys

import numpy as np

sys.argv = ["train_two_test_third.py", "--save"]
sys.path.insert(0, os.environ.get("STRESS_DIR", "."))
import stress_detection as sd


def load_all():
    C, R, A = sd.equal_level(sd.load_features())[0], sd.equal_level(sd.load_ravdess())[0], sd.load_ears()
    a = ~np.isin(A["speaker"], sd.EARS_PILOT) & (A["kind"] == "sentences")
    E = dict(speaker=A["speaker"][a], emotion=np.array([sd.EARS_EMOTION[n] for n in A["name"][a]]), U=A["U"][a])
    out = {}
    for name, D in (("CREMA-D", C), ("RAVDESS", R), ("EARS", E)):
        out[name] = dict(speaker=np.char.add(name + " ", D["speaker"].astype(str)), emotion=D["emotion"].astype(str), U=D["U"],
                         y=np.isin(D["emotion"], ["ANG", "FEA"]).astype(int))
    return out


def train_set(D, names, centre):
    """The clips of the training datasets, with `centre` each dataset minus its mean neutral voice."""
    parts = []
    for n in names:
        d, keep = D[n], ~np.isin(D[n]["emotion"], ["SUR", "DST"])
        U = d["U"] - (neutral_mean(d) if centre else 0)
        parts.append(dict(U=U[keep], **{k: d[k][keep] for k in ("speaker", "emotion", "y")}))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def neutral_mean(d):
    """Mean over speakers of their mean neutral voice."""
    n = d["emotion"] == "NEU"
    return np.nanmean([np.nanmean(d["U"][n & (d["speaker"] == p)], axis=0) for p in np.unique(d["speaker"][n])], axis=0)


def main():
    D = load_all()
    for n, d in D.items():
        print(n, len(np.unique(d["speaker"])), "speakers", {str(e): int((d["emotion"] == e).sum()) for e in np.unique(d["emotion"])}, flush=True)
    B, saved = {}, {}
    for target, trainings in (("RAVDESS", [["CREMA-D"], ["CREMA-D", "EARS"]]), ("EARS", [["CREMA-D"], ["CREMA-D", "RAVDESS"]]),
                              ("CREMA-D", [["RAVDESS", "EARS"]])):
        T = D[target]
        neutral, people = T["emotion"] == "NEU", np.unique(T["speaker"])
        voice = np.array([np.nanmean(T["U"][neutral & (T["speaker"] == p)], axis=0) for p in people])
        own = T["U"] - voice[np.searchsorted(people, T["speaker"])]
        print(f"\ntest on {target}\n{sd.HEAD}", flush=True)
        for names in trainings:
            assert target not in names and not set(T["speaker"]) & set(train_set(D, names, False)["speaker"])
            size = "one" if names == ["CREMA-D"] else "two"
            for v, U, on in (("baseline", T["U"], False), ("common shift", T["U"] - neutral_mean(T), False), ("proposed", own, True)):
                C = train_set(D, names, v == "common shift")
                s = sd.external_scores(C, C["U"], T, [U], on, on)[0]
                saved[f"{target}, {' + '.join(names)}, {v}"] = s
                B[target, size, v] = sd.new_speaker_rates(T, np.where(np.isin(T["emotion"], ["SUR", "DST"]), np.nan, s))
                sd.print_rates(f"{v}, {' + '.join(names)}"[:32], B[target, size, v])
                np.savez("scores_two_datasets.npz", **saved)
    for target in ("RAVDESS", "EARS"):
        print(f"\n{target}: tests in the fixed order, level 0.025")
        alive, new = True, B[target, "two", "proposed"][:, 3]
        for i, (size, v) in enumerate((("one", "proposed"), ("one", "common shift"), ("two", "common shift")), 1):
            d = new - B[target, size, v][:, 3]
            p = sd.stats.wilcoxon(d).pvalue
            alive &= bool(d.mean() > 0 and p < 0.025)
            print(f"  {i}. proposed, two datasets - {v}, {size:4s}" + "{:+6.1f} [{:+.1f}, {:+.1f}]".format(*sd.mean_ci(d))
                  + f"   p = {p:.2g}   {'passed' if alive else 'not passed'}")
        d = B[target, "two", "baseline"][:, 3] - B[target, "one", "baseline"][:, 3]
        print("  described: baseline, two - one" + "{:+6.1f} [{:+.1f}, {:+.1f}]".format(*sd.mean_ci(d)))


if __name__ == "__main__":
    main()
