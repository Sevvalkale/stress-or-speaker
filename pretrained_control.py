"""Control for step 12, added after its results were seen: how much of the gain on RAVDESS does one common shift
for all speakers explain, with and without contrast, and does the gain remain when both find as many stress-like clips? Needs the files of steps 2, 9 and 12.   python pretrained_control.py"""
import sys

import numpy as np

sys.argv = [sys.argv[0], "--save"]
import stress_detection as sd


def external_scores_shift(c, R, shifted):
    """One common shift for all speakers, and happy clips in training as not stress-like."""
    return sd.external_scores(c, c["U"], R, [shifted], True, False)[0]


def main():
    C, R = sd.load_features(), sd.load_ravdess()
    S, own = np.load("scores_step12.npz"), np.load("scores_step9.npz")["proposed (both)"]
    actors, neutral = np.unique(R["speaker"]), R["emotion"] == "NEU"
    rates = lambda s: sd.new_speaker_rates(R, np.where(R["emotion"] == "SUR", np.nan, s))
    columns = ((3, "balanced accuracy"), (2, "happy false alarm"), (4, "AUC vs happy"), (0, "stress-like found"))

    def compare(name, a, b):
        for col, what in columns:
            d = a[:, col] - b[:, col]
            print(f"    {name}, {what}: " + "{:+.1f} [{:+.1f}, {:+.1f}]".format(*sd.mean_ci(d)) + f"   p = {sd.stats.wilcoxon(d).pvalue:.2g}")

    print(f"RAVDESS, trained on CREMA-D\n{sd.HEAD}")
    own = rates(own)
    sd.print_rates("own features, proposed", own)
    for tag, address in sd.PRETRAINED.items():
        E = np.load(f"embeddings_{address.split('/')[1]}.npz")
        c, r = dict(C, U=E["crema"]), E["ravdess"]
        voice = np.mean([r[(R["speaker"] == a) & neutral].mean(axis=0) for a in actors], axis=0)
        shifted = r - voice + c["U"][C["emotion"] == "NEU"].mean(axis=0)
        raw = sd.external_scores(c, c["U"], R, [shifted], False, False)[0]
        shift = rates(raw)
        proposed = rates(S[f"{tag}, RAVDESS, proposed (both)"])
        sd.print_rates(f"{tag}, common shift", shift)
        sd.print_rates(f"{tag}, proposed", proposed)
        both = external_scores_shift(c, R, shifted)
        sd.print_rates(f"{tag}, common shift + contrast", rates(both))
        compare("proposed - common shift", proposed, shift)
        compare("proposed - common shift with contrast", proposed, rates(both))
        # the proposed system with its threshold moved, so that it finds as many stress-like clips as the common shift
        stress = R["y"] == 1
        moved = np.array([x - np.percentile(x[stress], 100 * np.mean(z[stress] <= 0)) for x, z in zip(S[f"{tag}, RAVDESS, proposed (both)"], raw)])
        sd.print_rates(f"{tag}, proposed, same recall", rates(moved))
        compare("proposed at the same recall - common shift", rates(moved), shift)
        compare("proposed - own features, proposed", proposed, own)


if __name__ == "__main__":
    main()
