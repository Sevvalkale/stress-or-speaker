# Protocol: training on two datasets, testing on the third (written 27 Dec 2026, 02:38 Turkish time)

Şevval's idea (27 Dec). Written by Claude while the noise-matching test on EARS was still running: no result of that test and no
score of a model trained on more than one dataset had been seen.

## Question
Does a model that has heard two datasets do better on a third one than a model that has heard CREMA-D only?

## Rule that must never be broken
The dataset that is tested is not in the training data, in no form (leave one dataset out). Its neutral clips are used for calibration
only, as before. A final model for the demo may be trained on all three, but its quality is then NOT measured by any of them.

## Data (equal level, our 201 features, recordings untouched, no noise added)
| | speakers | used for training |
|---|---|---|
| CREMA-D | 91 | all clips |
| RAVDESS | 24 | all but surprise |
| EARS sentences | 100 (without the pilot p001-p007) | all but amazement and distress; amusement and ecstasy = happy |
Stress-like = anger + fear, in each dataset. Clips are not weighted by dataset.

## Models
The SVM, the choice of C (cross-validation by speaker inside the training data), seeds and threshold of steps 9 and 11.
- baseline: no happy clips in training, no correction
- baseline + common shift: each dataset minus its own mean neutral voice
- proposed: happy clips as not stress-like, each speaker minus up to 6 own neutral clips (test speakers: all own neutral clips)

## Tests, separately for RAVDESS and for EARS, level 0.025 each; the first that fails ends the sequence of that dataset
1. proposed, two datasets > proposed, CREMA-D only
2. proposed, two datasets > baseline + common shift, CREMA-D only   (the bar: 63.3 on RAVDESS, 56.2 on EARS)
3. proposed, two datasets > baseline + common shift, two datasets   (are the two steps needed when there are more data?)
Test on CREMA-D: only described (RAVDESS + EARS as training data, against 74.8 when CREMA-D itself is the training data).
Known before: all CREMA-D-only results. RAVDESS and EARS were used before, so this is a comparison under fixed rules.

## Prediction (Claude)
RAVDESS gains more than EARS. The baseline without correction gains most, because it now hears different recordings.

## Deviations and corrections
- 27 Dec, 03:55, found AFTER the test: the second sentence of this file is **wrong**. An exploratory version had already been run on 26 Dec
  (`an earlier script`): EARS sentences 56.2 -> 58.2, RAVDESS (with EARS free speech) 69.7 -> 70.8.
  Claude had lost sight of it. So this test is a **repeat under written rules, not a blind one**; its prediction was not blind either.
  New in it: the baseline and the common shift trained on two datasets, and CREMA-D as the tested dataset.
