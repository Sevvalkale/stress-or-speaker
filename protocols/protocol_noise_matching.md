# Protocol: noise matching as a third part of the proposed system (written 27 Dec 2026, 02:36 Turkish time, BEFORE any noise-matched EARS score)

Written by Claude for Şevval Kale's study. Later changes go under "Deviations".

## What was already known when this was written
- EARS results with the untouched recordings (step 11): baseline 50.3, baseline + common shift 56.2, proposed 56.2.
- Noise like that of CREMA-D, added to RAVDESS (step 10): proposed 69.7 -> 75.4, baseline 51.3 -> 65.1.
So the idea was chosen knowing that EARS is cleaner than CREMA-D and that the proposed system was weak there. EARS is not an
untouched dataset any more: this is a **comparison under fixed rules**, not a clean confirmation. The clean one needs a new dataset.

## Noise matching
Recordings that are cleaner than the training data get the background noise of the training data, before the features are computed.
- Noise: average spectrum of the quiet frames of the neutral CREMA-D clips (step 10, unchanged).
- Level: one constant level per speaker, set so that the speaker's NEUTRAL pieces reach the CREMA-D median of
  "loud minus quiet" (21.2 dB). It needs the same neutral speech as calibration and no labels of the test clips.
- The full level is used, not the "10 dB weaker" version that was slightly better on RAVDESS (75.9), so nothing is tuned.
Pieces, emotion groups, speakers (p008-p107), models, C, seeds, threshold and measure are those of step 11. Training data: CREMA-D, unchanged.

## Systems
baseline; baseline + common shift; proposed (contrast + calibration); and with noise matching (+N): baseline +N; baseline + common shift +N; **proposed +N**

## Tests, sentences, in this order; the first that fails (p >= 0.025 or wrong sign) ends the sequence
1. proposed +N > proposed                     (does noise matching help?)
2. proposed +N > baseline + common shift      (is the bar of 56.2 passed?)
3. proposed +N > baseline + common shift +N   (are contrast and the own voice needed once the noise is matched?)
Level 0.025, because the same three tests will be made once more with wav2vec 2.0 base in place of our features (frozen, mean over
12 layers, as in step 12; its RAVDESS result for the proposed system was not known when this was written).

## Only described
False alarms for calm and happy, AUC against happy, free speech.

## Prediction (Claude)
Calm false alarms fall clearly. Happy against stress-like improves less; I expect tests 1 and 2 to pass and am unsure about 3.
