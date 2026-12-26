# Detecting Abnormal Heart Rhythms from ECGs

Ten seconds of an electrocardiogram (ECG) can show how far apart the beats are, whether they follow a steady rhythm, and how their shape changes across different views of the heart. I wanted to see whether a model could use those clues to distinguish rhythms such as atrial fibrillation from sinus rhythm.

I pulled measurements from 19,964 recordings in PTB-XL and used the dataset’s rhythm annotations to check the predictions. I kept each patient’s recordings together when dividing the data. Two ECGs from the same person can share features, so I wanted every patient in the test set to be new to the model.

I broke down the results by rhythm to see where the models tended to miss cases. Some rhythms appeared only a few times, so there was more to learn from the ones that showed up often.

[Interactive project page](https://rajalwayswins.github.io/ecg-heart-rhythm-classification/) · [Aggregate results](reports/metrics.json) · [Reproduce the study](#reproduce-the-study)

![Test-set ROC-AUC for the three classifiers](docs/results.png)

## Results

The held-out test set contains 1,993 recordings from 1,740 people. Of those recordings, 327 carry a positive rhythm label.

| Model | ROC-AUC | Average precision | Sensitivity | Precision |
| --- | ---: | ---: | ---: | ---: |
| Class-prior baseline | 0.500 | 0.164 | — | — |
| Logistic regression | 0.804 | 0.495 | 0.615 | 0.460 |
| Gradient boosting | 0.935 | 0.831 | 0.780 | 0.741 |

The gradient-boosted model flagged 255 of 327 positive recordings and 89 of 1,666 controls. Its detection rate differed across rhythm labels. It flagged 126 of 152 atrial fibrillation recordings and 37 of 63 sinus bradycardia recordings. The counts describe how often each label occurred among flagged recordings. One recording can have more than one positive label.

ROC-AUC and average precision evaluate how the models rank recordings. Sensitivity is the fraction of positive recordings flagged, and precision is the fraction of flagged recordings that are positive. The constant-score baseline has no threshold-based result because it assigns the same score to every recording.

## Data and evaluation

- **Labels.** Positives have at least one of nine prespecified PTB-XL rhythm codes. Controls have sinus rhythm as their only rhythm code. Recordings with paced rhythm or sinus arrhythmia labels are excluded. A control can still have a separate non-rhythm finding. The retained cohort contains 19,964 records.
- **Features.** Each 100 Hz waveform provides beat-timing features from lead II and amplitude and frequency-domain features from all 12 leads. Both learned models receive the same features.
- **Patient separation.** Official folds 1–8 train the models, fold 9 selects the threshold, and fold 10 tests performance. The script verifies patient disjointness. Thresholds maximize F1 on validation data, balancing precision and sensitivity as expressed by that metric.
- **Scope.** The study compares a selected set of documented labels on one dataset. Some test rhythm categories contain only a handful of recordings. This is a retrospective benchmark without independent clinical validation.

## Reproduce the study

Install [uv](https://docs.astral.sh/uv/). Download the official PTB-XL 1.0.3 zip from [PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/) and save it locally as `data/ptb-xl.zip` (approximately 1.7 GB). The project reads the 100 Hz records from that archive.

```sh
uv sync --locked --python 3.12
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 uv run --locked python benchmark.py
uv run --locked python build_site.py
```

The repository includes code, documentation, and aggregate metrics. ECG waveforms, patient identifiers, and per-record results are not published.

Dataset citation: [Wagner et al., PTB-XL v1.0.3, PhysioNet](https://doi.org/10.13026/kfzx-aw45) and [the accompanying paper](https://doi.org/10.1038/s41597-020-0495-6).

## Related studies

My EEG project also tests on people the models haven’t seen before. There I’m looking for when a seizure happens. Here I’m assigning a rhythm label to a whole recording.

- [Blood–brain barrier prediction](https://rajalwayswins.github.io/blood-brain-barrier-prediction/)
- [EEG seizure detection](https://rajalwayswins.github.io/eeg-seizure-detection/)
- [3D CT spleen segmentation](https://rajalwayswins.github.io/ct-organ-segmentation/)
