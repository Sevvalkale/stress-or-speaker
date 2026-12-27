"""Python side of the demo page. It runs inside the browser (Pyodide) and uses the feature code of the paper:
stress_detection.py is loaded unchanged; the libraries that the features do not need are replaced by empty stand-ins."""
import json
import sys
from unittest.mock import MagicMock

for name in ("ctypes", "joblib", "matplotlib", "matplotlib.pyplot", "scipy", "scipy.io", "sklearn", "sklearn.mixture",
             "sklearn.model_selection", "sklearn.svm"):
    sys.modules[name] = MagicMock()
sys.argv = ["stress_detection.py"]

import numpy as np
import stress_detection as sd

MODEL = dict(np.load("model.npz"))
PITCH = sd.UTT_NAMES.index("log2_F0_p50")
VOICED = sd.UTT_NAMES.index("voiced_ratio")
neutral, spoken = [], []


def measure(samples):
    """Features of one recording (16 kHz, -1 to 1), at equal level, or the reason why it cannot be used."""
    x = np.asarray(samples, dtype=float)
    seconds, peak = len(x) / sd.FS, np.abs(x).max(initial=0)
    if seconds < 1:
        return None, "The recording is shorter than one second. Please record again."
    if peak < 0.005:
        return None, "The recording is almost silent. Check the microphone and record again."
    if peak > 0.999 and np.mean(np.abs(x) > 0.99) > 0.001:
        return None, "The recording is too loud and distorted. Move away from the microphone and record again."
    X, u = sd.extract(x)
    if u[VOICED] < 0.15 or not np.isfinite(u[PITCH]):
        return None, "Too little speech was found. Please say the whole sentence and record again."
    one = dict(frames=X, U=u[None].copy(), start=np.array([0]), length=np.array([len(X)]))
    noise = "" if sd.loud_minus_quiet(x) > 12 else "There is a lot of background noise; a quieter room gives a better result."
    return sd.equal_level(one)[0]["U"][0], noise


def add(kind, samples):
    u, note = measure(samples)
    if u is not None:
        (neutral if kind == "neutral" else spoken).append(u)
    return json.dumps(dict(ok=u is not None, note=note, neutral=len(neutral), spoken=len(spoken)))


def reset(kind):
    (neutral if kind == "neutral" else spoken).clear()


def result():
    """Scores of the recordings, relative to the speaker's own neutral voice (calibration)."""
    base, U = np.mean(neutral, axis=0), np.array(spoken)
    out = {n: sd.demo_score(MODEL, n, (U - base).astype(np.float32)) for n in ("excited", "stress_like")}
    return json.dumps(dict(excited=float(out["excited"].mean()), stress_like=float(out["stress_like"].mean()),
                           each=[float(v) for v in out["stress_like"]],
                           semitones=float(12 * (U[:, PITCH].mean() - base[PITCH])), hertz=float(2 ** U[:, PITCH].mean()),
                           hertz_neutral=float(2 ** base[PITCH])))
