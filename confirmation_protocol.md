# Confirmation protocol (written BEFORE any result of steps 11 and 12)

Written 26 Dec 2026 by Claude for Şevval Kale's study. State when written: from EARS only the file list, the texts and
the speaker table had been read. No EARS audio had been opened, no EARS or pretrained-model score existed.
Later changes go to the bottom under "Deviations", never into the text above.

## Why
Several analyses of steps 7-10 were made after results had been seen. RAVDESS is therefore no longer untouched.
This test fixes everything first and uses new speakers, a new studio and new texts.

## Step 11: confirmation on EARS (Richter et al., Interspeech 2024; CC BY-NC 4.0)
**Speakers.** p001-p007: pilot, only to check that cutting and feature extraction work; no scores are looked at, and they
are left out of the test. Test: p008-p107 (100 speakers). A speaker without all files needed is left out of all variants.

**Clips.** 48 kHz -> 16 kHz. Silence at both ends is removed (10 ms frames more than 40 dB below the loudest frame), then
the file is cut into consecutive pieces of 2.5 s (the usual length of a CREMA-D clip); a rest under 2.5 s is dropped.
Only if a file gives no piece, the whole file is one piece.

**Emotions** (files `emo_*_sentences.wav`; same groups as in step 9)
- stress-like: anger, fear
- calm: serenity, sadness, disgust
- happy: amusement, extasy
- neutral: calibration only, never tested
- reported by themselves: amazement (= surprise), distress (its text is about time pressure: the closest to stress)

**Models.** Exactly step 9: features, equal level, SVM, C chosen inside CREMA-D, seeds 0-2, trained on all of CREMA-D,
threshold 0. Nothing is tuned on EARS. Variants: baseline, + contrast, + calibration, proposed (both), and
"baseline, one shift" (one recording shift for all speakers).

**Measure.** Balanced accuracy per speaker (calm and happy weigh the same), mean over seeds; 95% bootstrap interval over
speakers; two-sided Wilcoxon test.

**Tests, in this fixed order; the first one that fails (p >= 0.05 or wrong sign) ends the confirmatory part**
1. proposed > baseline
2. proposed > baseline with one shift (the speaker's own voice matters, not only the recording)
3. proposed > calibration alone (contrast adds something on new recordings; NOT clear on RAVDESS: +1.8, p = 0.09)

**Secondary, only described:** false alarms for calm, happy, amazement; distress called stress-like; the same test with
`emo_*_freeform.wav` (speakers choose their own words, so the words cannot give the emotion away); calibration with
`sentences_01_regular.wav` (ordinary reading) in place of acted neutral.

**Known limits.** Acted emotion, no stress. In the sentence files each emotion has its own text, the same for all speakers.

## Step 12: do stronger models make the same two mistakes?
**Models.** wav2vec 2.0 base (`facebook/wav2vec2-base`) and WavLM base+ (`microsoft/wavlm-base-plus`), frozen.
Each clip: zero mean, unit variance (= equal level). Vector: mean over time and over the 12 transformer layers (768 values).
Then the same SVM, folds, seeds and variants as in steps 3, 7 and 9. No layer is selected and no model is fine-tuned.

**Questions and criteria**
- Mistake 1, arousal: baseline calls more than half of the happy clips of new CREMA-D speakers stress-like.
- Mistake 2, recording: baseline calls more calm clips stress-like on RAVDESS than on CREMA-D
  (95% intervals of the two rates do not overlap).
- Remedy: proposed - baseline above 0 (95% interval) on CREMA-D and on RAVDESS.
- Speaker overlap: record-wise - speaker-independent, as in step 3.

RAVDESS had been used before, so step 12 on RAVDESS is a comparison of models, not a confirmation.

## Deviations
None in step 11: the pilot (p001-p007) showed 84-104 pieces per speaker and no missing values, and no rule was changed.
Step 12: the comparison table for our own features is taken from steps 3, 8 and 9 and is not computed again.

## Outcome of step 12 (27 Dec 2026)
| | overlap gap | CREMA-D baseline -> proposed | RAVDESS baseline -> proposed | happy false alarm, CREMA-D | same, RAVDESS |
|---|---|---|---|---|---|
| wav2vec 2.0 | +1.3 [+0.7, +2.0] | 70.6 -> 82.2 (+11.6 [+10.3, +12.8]) | 50.3 -> 74.7 (+24.5 [+20.7, +28.3]) | 63.1 -> 15.2 | 99.8 -> 14.1 |
| WavLM | +1.5 [+0.8, +2.2] | 71.7 -> 83.3 (+11.6 [+10.2, +13.0]) | 50.7 -> 80.4 (+29.7 [+25.2, +34.3]) | 59.9 -> 14.2 | 100.0 -> 9.5 |

- All criteria were met: both mistakes by both models, and the remedy above 0 on both datasets.
- Control added AFTER seeing this, not planned: one common shift on RAVDESS gives 72.7 (wav2vec 2.0) and 79.0 (WavLM). The proposed system is
  not clearly better in balanced accuracy (+2.1 [-0.8, +5.0] and +1.4 [-2.1, +4.6]); see `results/step12_control.txt`.
- WavLM was tested on EARS afterwards: `protocols/protocol_wavlm_ears.md`.

## Outcome of step 11 (26 Dec 2026)
1. proposed - baseline: +5.9 [+4.2, +7.5], p = 7e-09: **confirmed**
2. proposed - baseline with one shift: 0.0 [-1.9, +1.9], p = 0.90: **not confirmed**
3. proposed - calibration alone: -0.3 [-1.6, +1.1], p = 0.95: not confirmed (the sequence had already ended at test 2)

Secondary: free speech +5.9 against the baseline, +1.2 [-0.5, +2.9] against one shift, +1.4 [+0.1, +2.8] against calibration;
reading in place of acted neutral gives the same picture (+6.1, +0.9, -0.2). Distress called stress-like: 58.0%.

Looked at AFTER the result (exploratory): F0 rises less in EARS than in CREMA-D (anger +2.6 vs +6.0 semitones). An SVM trained
on EARS itself reaches 79.5% on the sentences (each emotion has its own text, so the words may help) and 67.7% on free speech.
