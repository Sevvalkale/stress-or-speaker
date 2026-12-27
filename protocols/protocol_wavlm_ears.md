# Protocol: WavLM on EARS (written 27 Dec 2026, 12:49 Turkish time, BEFORE any score of a pretrained model on EARS)

## What was already known
- EARS with our own features: baseline 50.3, + common shift 56.2, proposed 56.2, proposed + noise matching 59.9 (happy vs stress-like at chance).
- WavLM on RAVDESS: baseline 50.7, + common shift 79.0, proposed 80.4. WavLM was better there than wav2vec 2.0 (74.7).
- `protocol_noise_matching.md` named wav2vec 2.0 for this test. **Deviation, decided before any score:** WavLM takes its place, because it is the
  best system of the report. wav2vec 2.0 is not run on EARS, so there is one attempt and not the better of two.
EARS is no longer untouched, so this is a comparison under fixed rules, not a clean confirmation.

## Rules
- EARS sentences, speakers p008-p107, the pieces, emotion groups, SVM, seeds, threshold and measure of step 11; WavLM base+ vectors as in step 12
  (each piece zero mean and unit variance, mean over time and 12 layers); training on CREMA-D, unchanged.
- Systems: baseline; + common shift; proposed; and the same three after noise matching (+N, spectrum and level per speaker as in
  `protocol_noise_matching.md`, noise added before WavLM reads the piece).
- Tests, level 0.025, in this order; the first that fails (p >= 0.025 or wrong sign) ends the sequence:
  1. proposed > baseline + common shift
  2. proposed +N > proposed
  3. proposed +N > baseline + common shift +N
- Only described: false alarms for calm and happy, AUC vs happy (is it above chance this time?), comparison with our own features.
- **The result goes into the report whatever it is.**

## Prediction (Claude)
The proposed system passes 65 and separates happy from stress-like speech better than chance, but worse than on RAVDESS. Unsure about test 1.

## Outcome (27 Dec 2026, on Şevval's computer)
| EARS sentences | stress-like found | calm false alarm | happy false alarm | balanced acc. | AUC vs happy |
|---|---|---|---|---|---|
| baseline | 84.0 | 56.1 | 64.6 | 61.8 | 71.0 |
| common shift | 50.3 | 22.4 | 26.2 | 63.0 | 69.1 |
| proposed | 31.0 | 10.9 | 4.8 | 61.6 | 81.6 |
| common shift +N | 59.9 | 20.4 | 36.8 | 65.6 | 69.7 |
| proposed +N | 41.8 | 9.0 | 4.7 | 67.5 | 84.6 |

1. proposed - common shift: -1.5 [-3.2, +0.3], p = 0.089: **not passed, the sequence ends here**
2. (described) proposed +N - proposed: +5.9 [+4.3, +7.5]
3. (described) proposed +N - common shift +N: +1.8 [-0.3, +3.9]

Reading: happy and stress-like speech are separated (AUC 0.82; our own features 0.51), but the threshold learned on CREMA-D is too strict for EARS.
The prediction above was wrong for the balanced accuracy (61.6, not above 65) and right for the separation.
