"""Runs the additional experiments of the report, one after the other:   python run_additional_experiments.py
If it stops, run it again: finished parts are skipped. Results go to results/."""
import os
import subprocess
import sys
import time

PARTS = [("features of EARS from its audio", "-c", "import sys; sys.argv = ['x', '--save']; import stress_detection as sd; print(len(sd.load_ears()['U']), 'pieces')", "ears_features.txt"),
         ("controls for the pretrained models", "pretrained_control.py", None, "step12_control.txt"),
         ("training on two datasets, testing on the third", "train_two_test_third.py", None, "two_datasets.txt"),
         ("noise matching on EARS", "noise_match_ears.py", None, "noise_matching.txt")]


def main():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)            # keep Windows awake while this runs
    os.makedirs("results", exist_ok=True)
    if not os.path.exists("results/ears_features.txt") and os.path.exists("ears.npz") and not os.path.exists("ears_old.npz"):
        os.rename("ears.npz", "ears_old.npz")                                 # the features are computed anew, the old file is kept
    for i, (title, *command, out) in enumerate(PARTS, 1):
        path = f"results/{out}"
        if os.path.exists(path):
            print(f"[{i}/{len(PARTS)}] {title}: already done, see {path}", flush=True)
            continue
        print(f"\n[{i}/{len(PARTS)}] {title}, started at {time.strftime('%H:%M')}", flush=True)
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH=".")
        with open(path + ".part", "w", encoding="utf-8") as f, subprocess.Popen(
                [sys.executable, "-u", *(c for c in command if c)], stdout=subprocess.PIPE, encoding="utf-8", env=env) as run:
            for line in run.stdout:
                print(line, end="", flush=True)
                f.write(line)
        if run.returncode:
            sys.exit(f"{title}: stopped with an error (see above). Run this file again to go on.")
        os.replace(path + ".part", path)
    print("\nall parts finished", flush=True)


if __name__ == "__main__":
    main()
