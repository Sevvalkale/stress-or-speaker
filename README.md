# Stress or Excitement? Separating stress-like from happy speech across speakers and recordings

CS568 Speech Processing term project, TED University. Şevval Kale.

**Question.** What does the score of a speech-based stress detection model reflect: stress, the speaker, excitement, or the recording?

## Run

```
pip install -r requirements.txt
python stress_detection.py all           # downloads CREMA-D and runs every step; takes hours
                                         # (steps 9 and 10 also need the RAVDESS zip, see Data)
```

On Windows, install into a virtual environment inside the project folder. The default folder of the Microsoft Store
Python is so long that the PyTorch installation can fail:

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python stress_detection.py all
```

If it stops, run the same command again: finished steps are skipped. To start over, delete `results/`.
Numbers go to `results/`, figures to `figures/`.

To run one step: `python stress_detection.py 3 --save` (without `--save` the figures open on screen).
Every step from 3 on needs step 2; step 5 also needs steps 3 and 4.

| Step | What it does |
|---|---|
| 1 | Labels; speaker-independent and record-wise splits |
| 2 | Features written with numpy: MFCC, linear prediction, F0, jitter, shimmer |
| 3 | GMM and SVM baselines under both splits |
| 4 | CNN-BiGRU |
| 5 | Happy speech, never trained on: stress or arousal? |
| 6 | When does speaker overlap inflate the score? |
| 7 | Proposed system: contrast + calibration |
| 8 | Robustness: loudness, new sentences, training size, women and men |
| 9 | External test: trained on CREMA-D, tested on RAVDESS |
| 10 | Why the baseline fails there: background noise added to RAVDESS |
| 11 | Confirmation test on 100 speakers of EARS; all rules were fixed before its audio was opened |
| 12 | Do frozen wav2vec 2.0 and WavLM make the same mistakes, and do the two steps help them? (downloads both models, about 0.8 GB) |

**Additional experiments**, made after step 11. Their rules were written down before the final runs (`protocols/`), when the results of step 11
were known; the first script is exploratory and has no such rules. `python run_additional_experiments.py` runs the first three one after the other and also computes the features of EARS anew
(about 3 hours, 5 GB of audio are read from GitHub and not kept):

| Script | What it does | Result |
|---|---|---|
| `pretrained_control.py` | step 12 on RAVDESS against one common shift for all speakers, with and without contrast, and at equal recall | `results/step12_control.txt` |
| `noise_match_ears.py` | adds the background noise of CREMA-D to the cleaner EARS recordings (reads EARS from GitHub) | `results/noise_matching.txt` |
| `train_two_test_third.py` | trains on two datasets, tests on the third | `results/two_datasets.txt` |
| `ears_pretrained.py` | WavLM on EARS, with and without noise matching (needs `ears_noise_levels.npz`) | `results/ears_wavlm.txt` |

wav2vec 2.0 (step 12) and the training on two datasets are not part of the report. Their results are in `results/`.

The figures of the report are in `paper/`. `python paper_figures.py` draws them again from the saved scores (after steps 1 to 12 and `ears_pretrained.py`).

## Demo page

`index.html` lets people compare a recording with their own normal voice. The main result is how *excited* the voice sounds. The
stress-like score is shown only as experimental, because on new recordings it could not tell stress-like from happy speech
(step 11). `python web/check.py` prints how far both scores can be trusted (needs steps 9 and 11; exploratory, made after
step 11; see `results/interface_check.txt`). The page runs `stress_detection.py` in the browser (Python in the browser: [Pyodide](https://pyodide.org), MPL-2.0, and NumPy, BSD-3-Clause, in `web/pyodide/`), so recordings are never uploaded.

- On this computer: `python -m http.server`, then open http://localhost:8000
- On GitHub: Settings > Pages > Deploy from a branch > `main`, `/ (root)`
- `python stress_detection.py interface` trains the model of the page again (`web/model.npz`)

It is a research demo and not a medical or psychological test. The model learned from acted English speech; it was not tested
on real stress, on other languages, or with users.

## Data

[CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) (Cao et al., 2014), fixed at commit `1658cd3`.
One clip without audio (`1076_MTI_SAD_XX`) is excluded. Anger and fear are labeled *stress-like*; neutral, sad
and disgust are not. The emotions are acted, so the label is a proxy and not measured stress.

Steps 9 and 10 need the speech part of [RAVDESS](https://zenodo.org/records/1188976) (Livingstone and Russo, 2018,
CC BY-NC-SA 4.0). Download `Audio_Speech_Actors_01-24.zip` in the browser and put it next to the script, without
unzipping. It is used only for testing. No audio is redistributed in this repository.

Step 11 uses [EARS](https://github.com/facebookresearch/ears_dataset) (Richter et al., 2024, CC BY-NC 4.0). `ears.npz` holds
features computed from it, not audio, under the same license. If you delete the file, step 11 reads the audio from GitHub
again (about 5 GB).
