"""Figures of the report. Run it in the main folder, after steps 1 to 12 and ears_pretrained.py:   python paper_figures.py
It trains nothing: it reads the saved features and scores, prints the plotted numbers and writes paper/fig_*.png
(fig_scores is for the presentation)."""
import os
import sys

import numpy as np

sys.argv = ["paper_figures.py", "--save"]
import stress_detection as sd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
from scipy.stats import gaussian_kde

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "lines.linewidth": 1.3,
                     "axes.grid": False, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
                     "legend.frameon": False, "savefig.dpi": 400})
# one color per kind of speech in every figure, and one marker per system
COLOR = {"stress-like": "#B8322A", "calm": "#2F66B0", "happy": "#C98A00", "listeners": "#6F3BB5", "grey": "#5F6670"}
NAME = {"NEU": "neutral", "SAD": "sad", "DIS": "disgust", "HAP": "happy", "FEA": "fear", "ANG": "anger"}
KIND = {"NEU": "calm", "SAD": "calm", "DIS": "calm", "HAP": "happy", "FEA": "stress-like", "ANG": "stress-like"}
WIDE, COLUMN = 7.16, 3.5                                                     # widths of an IEEE page and column in inches


def save(fig, name):
    os.makedirs("paper", exist_ok=True)
    fig.savefig(f"paper/{name}.png")
    return fig


def bars(v):
    """Mean and the lengths of the error bars (95% bootstrap interval over the rows)."""
    m, lo, hi = sd.mean_ci(v)
    return m, [[m - lo], [hi - m]]


# ---------------------------------------------------------------------------
def fig_pipeline():
    """The method: a clip goes through the baseline (a) and the proposed system (b). Purple marks what the two steps add."""
    H = 1.95
    top, purple, dark = 100 * H / WIDE, COLOR["listeners"], "#333333"
    fig = plt.figure(figsize=(WIDE, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, top); ax.axis("off")
    clip, neutral = (sd.wavfile.read(f"{sd.WAV_DIR}/1061_DFA_{e}_XX.wav")[1] / 32768.0 for e in ("ANG", "NEU"))       # two real clips

    def arrow(a, b, c=dark):
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=c, lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=8))

    def wave(s, x, y, w, h, c, limit):
        a = fig.add_axes([x / 100, (y - h / 2) / top, w / 100, h / top]); a.plot(s[::10], color=c, lw=0.4); a.set_ylim(-limit, limit); a.axis("off")

    def box(x, y, w, h, text, fc, ec, c=dark, **k):
        ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.7", fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y, text, ha="center", va="center", color=c, **k)

    for y, title, proposed in ((19.6, "(a) Baseline", False), (7.0, "(b) Proposed", True)):
        ax.text(0.5, y + 5.4, title, fontsize=9, weight="bold", color=purple if proposed else dark, va="center")
        wave(clip, 0.5, y, 10.5, 5.6, dark, 0.6); arrow((11.6, y), (14.5, y))
        box(14.8, y, 15, 5.4, "Features\n(ours or WavLM)", "#EDF1F7", "#9FB0C8")
        if proposed:
            arrow((30.1, y), (35.2, y)); arrow((38.8, y), (44.5, y)); arrow((37, y - 4.0), (37, y - 1.8), purple)
            ax.add_patch(Circle((37, y), 1.6, fc="white", ec=purple, lw=1.4)); ax.plot((36.2, 37.8), (y, y), color=purple, lw=1.6)
            wave(neutral, 31.8, y - 5.2, 10.4, 2.8, COLOR["calm"], 0.2)
            ax.text(43, y - 5.2, "own neutral voice", color=purple, va="center", fontsize=8)
        else:
            arrow((30.1, y), (44.5, y))
        box(44.8, y, 10, 5.4, "SVM", "#454C55", "#454C55", "white"); arrow((55.1, y), (60.2, y))
        ax.text(60.8, y, "stress-like\nor not", va="center")
        ax.text(73.5, y + 3.4, "trained on", va="center", fontsize=8)
        x = 73.5
        for kind, w in (("stress-like", 10), ("calm", 6.4), ("happy", 7.4))[:3 if proposed else 2]:
            box(x, y - 0.4, w - 0.8, 3.3, kind, COLOR[kind], purple if kind == "happy" else COLOR[kind], "white", fontsize=8, weight="bold"); x += w
    return save(fig, "fig_pipeline")


def f0_rise(D):
    """Median F0 of every speaker and emotion, in semitones above the same speaker's neutral voice."""
    f0 = D["U"][:, sd.UTT_NAMES.index("log2_F0_p50")]
    S = np.unique(D["speaker"])
    m = {e: np.array([np.nanmean(f0[(D["speaker"] == p) & (D["emotion"] == e)]) for p in S]) for e in NAME}
    return S, {e: 12 * (m[e] - m["NEU"]) for e in NAME}


def fig_voice(D, sentence="DFA"):
    """One sentence spoken with five emotions by a typical speaker, and the F0 rise of all 91 speakers."""
    speakers, rise = f0_rise(D)
    order = ["SAD", "DIS", "HAP", "FEA", "ANG"]
    for e in order:
        print("  F0 rise {:8s} mean {:+.1f} [{:+.1f}, {:+.1f}]  median {:+.1f}".format(NAME[e], *sd.mean_ci(rise[e]), np.median(rise[e])))
    # typical = the speaker whose clips of this sentence have the F0 rises closest to the average of all speakers
    f0 = dict(zip(D["names"], D["U"][:, sd.UTT_NAMES.index("log2_F0_p50")]))
    R = np.array([[12 * (f0.get(f"{p}_{sentence}_{e}_XX", np.nan) - f0.get(f"{p}_{sentence}_NEU_XX", np.nan)) for e in order] for p in speakers])
    who = speakers[np.nanargmin(((R - [rise[e].mean() for e in order]) ** 2).sum(1))]
    print("  typical speaker:", who)
    fig = plt.figure(figsize=(WIDE, 2.05))
    gs = fig.add_gridspec(1, 2, width_ratios=(3.85, 1.75), left=0.058, right=0.995, top=0.88, bottom=0.2, wspace=0.2)
    left = gs[0].subgridspec(1, 5, wspace=0.07)
    for i, e in enumerate(["NEU", "SAD", "HAP", "FEA", "ANG"]):
        ax = fig.add_subplot(left[i])
        x = sd.wavfile.read(f"{sd.WAV_DIR}/{who}_{sentence}_{e}_XX.wav")[1] / 32768.0
        f, t, P = sd.signal.spectrogram(x, sd.FS, "hann", 400, 320, 1024)                # 25 ms windows, as for the features
        P = 10 * np.log10(P + 1e-12)
        loud = np.flatnonzero(P[f < 4000].max(0) > P[f < 4000].max() - 35)
        start = t[loud[0]] - 0.1
        ax.pcolormesh(t - start, f / 1000, P, cmap="Greys", vmin=P.max() - 65, vmax=P.max(), rasterized=True, shading="auto")
        x = x - x.mean()
        f0 = np.where(sd.speech_frames(sd.frames_of(x, sd.WIN)), sd.pitch(x)[0], 0.0)          # as in the features
        tf = np.arange(len(f0)) * sd.HOP / sd.FS - start
        two = ax.twinx(); two.plot(tf, np.where(f0 > 0, f0, np.nan), color=COLOR[KIND[e]], lw=2)
        two.set_ylim(0, 420); two.spines["right"].set_visible(False); two.set_yticks([])
        ax.set_xlim(0, 1.75); ax.set_ylim(0, 4); ax.set_xticks([0, 1]); ax.set_yticks(range(5) if i == 0 else [])
        med = np.median(f0[f0 > 0])
        print(f"  {who} {e}: median F0 {med:.0f} Hz")
        ax.set_title(NAME[e], color=COLOR[KIND[e]], weight="bold", pad=3)
        two.text(0.96, 0.95, f"F0 {med:.0f} Hz", transform=two.transAxes, ha="right", va="top", fontsize=8, color=COLOR[KIND[e]],
                 bbox=dict(fc="white", ec="none", pad=1, alpha=0.85))
        if i == 0:
            ax.set_ylabel("Frequency (kHz)")
        if i == 2:
            ax.set_xlabel("Time (s)")
    ax = fig.add_subplot(gs[1])
    B = ax.boxplot([rise[e] for e in order], widths=0.6, patch_artist=True, medianprops=dict(color="black", lw=1.2),
                   flierprops=dict(marker="o", ms=2, mfc="none", mew=0.5), whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8), boxprops=dict(lw=0.8))
    for patch, e in zip(B["boxes"], order):
        patch.set_facecolor(COLOR[KIND[e]]); patch.set_alpha(0.65)
    ax.axhline(0, color="0.5", lw=0.7, ls="--", zorder=0)
    ax.set_xticks(range(1, 6)); ax.set_xticklabels([NAME[e] for e in order], fontsize=8)
    ax.set_ylabel("F0 rise (semitones)"); ax.set_title("all 91 speakers", pad=3)
    return save(fig, "fig_voice")


# ---------------------------------------------------------------------------
def fig_overlap():
    """RQ1: the overlap gap against the share of a speaker's clips that carry the same label."""
    R = np.genfromtxt("results_step6.csv", delimiter=",", skip_header=1)
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.95), sharey=True, layout="constrained")
    for ax, n in zip(axes, (88, 20)):
        shares = np.unique(R[:, 1])
        v = {rec: np.array([R[(R[:, 0] == n) & (R[:, 1] == s) & (R[:, 3] == rec), 4] for s in shares]) for rec in (0, 1)}
        ax.fill_between(100 * shares, v[0].mean(1), v[1].mean(1), color="0.88", lw=0)
        for rec, name, mark, c in ((1, "speaker overlap", "s", COLOR["stress-like"]), (0, "new speakers", "o", COLOR["calm"])):
            ax.errorbar(100 * shares, v[rec].mean(1), v[rec].std(1, ddof=1), marker=mark, ms=3.5, capsize=2, color=c,
                        mfc="white" if rec else c, label=name)
        gap = (v[1] - v[0]).mean(1)
        print(f"  {n} speakers, gap:", np.round(gap, 1))
        ax.annotate("", (103.5, v[1].mean(1)[-1]), (103.5, v[0].mean(1)[-1]), arrowprops=dict(arrowstyle="<->", lw=0.7, shrinkA=0, shrinkB=0))
        ax.text(105, (v[0].mean(1)[-1] + v[1].mean(1)[-1]) / 2, f"{gap[-1]:+.1f}", va="center", fontsize=8)
        ax.set_title(f"{n} speakers"); ax.set_xticks([50, 75, 100]); ax.set_xlim(46, 121); ax.set_ylim(65, 95)
    fig.supxlabel("Same-label share of each speaker's clips (%)", fontsize=8)
    axes[0].set_ylabel("Balanced accuracy (%)"); axes[0].legend(loc="upper left", borderaxespad=0.1, handlelength=1.5)
    return save(fig, "fig_overlap")


# ---------------------------------------------------------------------------
def fig_arousal(D):
    """RQ2: how often each emotion is called stress-like, by the models and by human listeners."""
    S = {**np.load("scores_step3.npz"), **np.load("scores_step4.npz")}
    called = {k: 100 * np.nanmean(np.where(np.isfinite(S[k][0]), S[k][0] > 0, np.nan), axis=0) for k in ("GMM", "SVM", "CNN-BiGRU")}
    vote, _ = sd.listener_ratings(D["names"])
    called["human listeners"] = 100 * np.array([np.mean([v in "AF" for v in w.split(":")]) for w in vote])
    speakers = np.unique(D["speaker"])
    order = ["NEU", "SAD", "DIS", "HAP", "FEA", "ANG"]
    fig, ax = plt.subplots(figsize=(COLUMN, 1.95), layout="constrained")
    ax.axvspan(2.5, 3.5, color=COLOR["happy"], alpha=0.13, lw=0)
    for i, (k, m, c) in enumerate(zip(called, "s^oD", ("#7D8590", "#454C55", "#111111", COLOR["listeners"]))):
        for j, e in enumerate(order):
            r = np.array([called[k][(D["speaker"] == p) & (D["emotion"] == e)].mean() for p in speakers])
            a, err = bars(r)
            print(f"  {k:16s}{e} {a:5.1f} [{a - err[0][0]:.1f}, {a + err[1][0]:.1f}]")
            ax.errorbar(j + 0.19 * (i - 1.5), a, err, fmt=m, ms=4, color=c, mfc="white" if i < 2 else c, capsize=1.5, lw=1, label=k if j == 0 else None)
    ax.set_xticks(range(6)); ax.set_xticklabels([NAME[e] for e in order]); ax.set_xlim(-0.5, 5.5); ax.set_ylim(0, 100)
    for j, e in enumerate(order):
        ax.get_xticklabels()[j].set_color(COLOR[KIND[e]]); ax.get_xticklabels()[j].set_weight("bold")
    ax.set_ylabel("Called stress-like (%)"); ax.legend(loc="upper left", borderaxespad=0.2)
    ax.text(3, 98.5, "not in\ntraining", ha="center", va="top", fontsize=8, style="italic")
    return save(fig, "fig_arousal")


# ---------------------------------------------------------------------------
def three_datasets(D):
    """Scores of the baseline and the proposed SVM on new speakers of the three datasets, all clips at the same level."""
    s8, s9, s11 = np.load("scores_step8.npz"), np.load("scores_step9.npz"), np.load("scores_step11.npz")
    R, A = sd.load_ravdess(), sd.load_ears()
    A = {k: v[(~np.isin(A["speaker"], sd.EARS_PILOT)) & (A["kind"] == "sentences") & (A["name"] != "neutral")] for k, v in A.items()}
    A["emotion"] = np.array([sd.EARS_EMOTION.get(e, "") for e in A["name"]])
    A["y"] = np.isin(A["emotion"], ["ANG", "FEA"]).astype(int)
    out = {}
    for name, data, S, keys in (("CREMA-D", D, s8, ("equal level baseline", None, "equal level proposed")),
                                ("RAVDESS", R, s9, ("baseline", "baseline, one shift", "proposed (both)")),
                                ("EARS", A, s11, tuple("sentences, neutral, " + k for k in ("baseline", "baseline, one shift", "proposed (both)")))):
        for system, key in zip(("baseline", "baseline + common shift", "proposed"), keys):
            if key:
                out[name, system] = data, np.where(np.isin(data["emotion"], ["SUR", "DST"]), np.nan, S[key])
    return out


def fig_scores(T):
    """RQ3: where the scores of calm, happy, and stress-like speech fall. Right of the line = called stress-like."""
    fig, axes = plt.subplots(2, 3, figsize=(WIDE, 2.15), sharey=False, layout="constrained")
    for j, name in enumerate(("CREMA-D", "RAVDESS", "EARS")):
        for i, system in enumerate(("baseline", "proposed")):
            D, S = T[name, system]
            ax, s = axes[i, j], np.nanmean(np.where(np.isfinite(S), S, np.nan), axis=0) if np.isfinite(S).any(0).all() else np.array(
                [np.nanmean(v) if np.isfinite(v).any() else np.nan for v in S.T])
            rate = sd.new_speaker_rates(D, S).mean(0)
            kinds = (("calm", (D["y"] != 1) & (D["emotion"] != "HAP"), ":", 1), ("happy", D["emotion"] == "HAP", "--", 2), ("stress-like", D["y"] == 1, "-", 0))
            grid = np.linspace(-3.2, 3.2, 400)
            for kind, m, ls, col in kinds:
                v = s[m & np.isfinite(s)]
                y = gaussian_kde(v)(grid)
                ax.plot(grid, y, color=COLOR[kind], ls=ls, label=f"{kind} speech"); ax.fill_between(grid, 0, y, color=COLOR[kind], alpha=0.13, lw=0)
            print(f"  {name:8s} {system:9s} called stress-like: " + "  ".join(f"{k} {rate[c]:.1f}" for k, _, _, c in kinds) + f"   AUC vs happy {rate[4]:.1f}")
            ax.axvline(0, color="black", lw=0.9)
            ax.set_ylim(0); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlim(-3.1, 5.2); ax.set_xticks([-2, 0, 2])
            ax.text(0.985, 0.97, "called stress-like", transform=ax.transAxes, ha="right", va="top", fontsize=7, style="italic")
            for k, (kind, _, _, c) in enumerate(kinds):
                ax.text(0.985, 0.79 - 0.2 * k, f"{kind} {rate[c]:.0f}%", transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=COLOR[kind], weight="bold")
            if i == 0:
                ax.set_title(name, weight="bold")
            if j == 0:
                ax.set_ylabel(system)
    fig.supxlabel("SVM score (0 = decision threshold)", fontsize=8)
    h, l = axes[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="outside upper center", ncols=3)
    return save(fig, "fig_scores")


def fig_datasets(D, T):
    """RQ3: does the score of the proposed system separate stress-like from happy speech? AUC on the three datasets."""
    s12, sE = np.load("scores_step12.npz"), np.load("scores_ears_wavlm.npz")
    kept = lambda data, s: np.where(np.isin(data["emotion"], ["SUR", "DST"]), np.nan, s)
    wavlm = {"CREMA-D": s12["WavLM, CREMA-D, new speakers, proposed (both)"], "RAVDESS": s12["WavLM, RAVDESS, proposed (both)"], "EARS": sE["proposed"]}
    fig, ax = plt.subplots(figsize=(COLUMN, 1.75), layout="constrained")
    ax.axhline(0.5, color="0.55", lw=0.7, ls="--", zorder=0); ax.text(-0.3, 0.512, "chance", fontsize=8, color="0.35")
    for system, c, m, where in (("WavLM", COLOR["listeners"], "o", (0.5, 0.965)), ("our features", COLOR["grey"], "s", (0.42, 0.67))):
        v = [bars(sd.new_speaker_rates(T[n, "proposed"][0], kept(T[n, "proposed"][0], wavlm[n]) if system == "WavLM" else T[n, "proposed"][1])[:, 4] / 100)
             for n in ("CREMA-D", "RAVDESS", "EARS")]
        mean = [x[0] for x in v]
        ax.errorbar(range(3), mean, np.hstack([x[1] for x in v]), color=c, marker=m, ms=4.5, lw=1.5, capsize=2.5)
        for i, x in enumerate(mean):
            ax.annotate(f"{x:.2f}", (i, x), (6, 4), textcoords="offset points", color=c, weight="bold")
        ax.text(*where, system, color=c, weight="bold", ha="center", va="center", fontsize=8.5)
        print(f"  AUC against happy speech, {system}: " + ", ".join(f"{x[0]:.3f} [{x[0] - x[1][0][0]:.3f}, {x[0] + x[1][1][0]:.3f}]" for x in v))
    ax.set_xticks(range(3)); ax.set_xticklabels(["CREMA-D\n(training)", "RAVDESS\n(new)", "EARS\n(new)"])
    ax.set_xlim(-0.35, 2.45); ax.set_ylim(0.43, 1.02); ax.set_ylabel("Area under the curve,\nstress-like vs. happy")
    return save(fig, "fig_datasets")


def main():
    D = sd.load_features()
    T = three_datasets(D)
    return {"fig_pipeline": fig_pipeline(), "fig_voice": fig_voice(D), "fig_overlap": fig_overlap(), "fig_arousal": fig_arousal(D),
            "fig_scores": fig_scores(T), "fig_datasets": fig_datasets(D, T)}


if __name__ == "__main__":
    main()
