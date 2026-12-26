"""Classify annotated non-sinus or abnormal-rate rhythms in PTB-XL."""

import argparse
import ast
import csv
import io
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt, welch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

POSITIVE = {"AFIB", "AFLT", "STACH", "SBRAD", "SVARR", "BIGU", "SVTAC", "PSVT", "TRIGU"}
EXCLUDE = {"PACE", "SARRH"}
SOS = butter(2, [5, 20], fs=100, btype="bandpass", output="sos")


def read_record(archive, record):
    header = archive.read(record + ".hea").decode().splitlines()
    _, channels, rate, points = header[0].split()[:4]
    if (channels, rate, points) != ("12", "100", "1000"):
        raise ValueError(f"Unexpected waveform geometry in {record}.")
    fields = [row.split() for row in header[1:13]]
    if any(field[1] != "16" or field[0] != fields[0][0] for field in fields):
        raise ValueError(f"Unexpected WFDB encoding in {record}.")
    parsed = [re.fullmatch(r"([\d.]+)\((-?\d+)\)/mV", field[2]) for field in fields]
    gain, baseline = np.asarray([match.groups() for match in parsed], dtype=float).T
    lead_ii = next(i for i, field in enumerate(fields) if field[-1] == "II")
    samples = np.frombuffer(archive.read(record + ".dat"), dtype="<i2").reshape(
        1000, 12
    )
    return (samples - baseline) / gain, lead_ii


def features(samples, lead_ii):
    filtered = sosfiltfilt(SOS, samples[:, lead_ii])
    energy = np.convolve(filtered**2, np.ones(9) / 9, mode="same")
    prominence = max(np.quantile(energy, 0.95) * 0.15, 1e-7)
    peaks = find_peaks(energy, distance=25, prominence=prominence)[0]
    rr = np.diff(peaks) / 100
    timing = [len(peaks), 0, 0, 0, 0]
    if len(rr):
        timing[1:4] = [
            np.median(rr),
            np.std(rr),
            np.quantile(rr, 0.9) - np.quantile(rr, 0.1),
        ]
    if len(rr) > 1:
        timing[4] = np.sqrt(np.mean(np.diff(rr) ** 2))
    freq, density = welch(samples, fs=100, axis=0, nperseg=256)
    powers = [
        np.log10(density[(freq >= lo) & (freq < hi)].sum(axis=0) + 1e-10)
        for lo, hi in [(0.5, 5), (5, 15), (15, 40)]
    ]
    return np.concatenate(
        [
            timing,
            samples.std(axis=0),
            np.quantile(samples, 0.95, axis=0) - np.quantile(samples, 0.05, axis=0),
            *powers,
        ]
    )


def run(path):
    rows, x, targets, patient_ids, folds = [], [], [], [], []
    with ZipFile(path) as archive:
        database = next(
            name for name in archive.namelist() if name.endswith("/ptbxl_database.csv")
        )
        prefix = database.rsplit("/", 1)[0]
        statements = csv.DictReader(
            io.TextIOWrapper(archive.open(prefix + "/scp_statements.csv"))
        )
        rhythm = {
            next(iter(row.values())) for row in statements if row["rhythm"] == "1.0"
        }
        if not {"SR", *POSITIVE, *EXCLUDE} <= rhythm:
            raise ValueError(
                "The release does not document all expected rhythm labels."
            )
        for row in csv.DictReader(io.TextIOWrapper(archive.open(database))):
            codes = set(ast.literal_eval(row["scp_codes"])) & rhythm
            positive = bool(codes & POSITIVE)
            if codes & EXCLUDE or (not positive and codes != {"SR"}):
                continue
            x.append(features(*read_record(archive, prefix + "/" + row["filename_lr"])))
            rows.append(codes & POSITIVE)
            targets.append(int(positive))
            patient_ids.append(row["patient_id"])
            folds.append(int(row["strat_fold"]))
    x, y, patients, fold = map(np.asarray, (x, targets, patient_ids, folds))
    subsets = {"train": fold <= 8, "validation": fold == 9, "test": fold == 10}
    patient_sets = [set(patients[part]) for part in subsets.values()]
    if any(a & b for i, a in enumerate(patient_sets) for b in patient_sets[i + 1 :]):
        raise ValueError("A patient occurs in more than one partition.")
    counts = {
        name: {
            "recordings": int(part.sum()),
            "patients": len(set(patients[part])),
            "positive": int(y[part].sum()),
        }
        for name, part in subsets.items()
    }
    train, val, test = subsets.values()
    if any(len(np.unique(y[part])) != 2 for part in subsets.values()):
        raise ValueError("Every partition must contain both labels.")
    results = []
    models = {
        "Class prior": None,
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "Gradient boosting": HistGradientBoostingClassifier(
            max_iter=120, random_state=42
        ),
    }
    for name, model in models.items():
        result = {"model": name}
        if model is None:
            score = np.full(int(test.sum()), y[train].mean())
        else:
            model.fit(x[train], y[train])
            validation = model.predict_proba(x[val])[:, 1]
            score = model.predict_proba(x[test])[:, 1]
            p, r, thresholds = precision_recall_curve(y[val], validation)
            f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
            cutoff = thresholds[np.argmax(f1)]
            selected = score >= cutoff
            tn, fp, fn, tp = confusion_matrix(y[test], selected).ravel()
            result.update(
                threshold=float(cutoff),
                true_negative=int(tn),
                false_positive=int(fp),
                false_negative=int(fn),
                true_positive=int(tp),
                sensitivity=float(tp / (tp + fn)),
                precision=float(tp / max(tp + fp, 1)),
            )
            result["by_rhythm"] = {}
            for code in sorted(POSITIVE):
                mask = np.asarray(
                    [code in codes for codes, keep in zip(rows, test) if keep]
                )
                if mask.any():
                    result["by_rhythm"][code] = {
                        "total": int(mask.sum()),
                        "detected": int(selected[mask].sum()),
                    }
        result.update(
            roc_auc=float(roc_auc_score(y[test], score)),
            average_precision=float(average_precision_score(y[test], score)),
        )
        results.append(result)
    report = {
        "partitions": counts,
        "test_metrics": results,
        "positive_rhythm_labels": dict(
            sorted(Counter(code for row in rows for code in row).items())
        ),
    }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/ptb-xl.zip"))
    run(parser.parse_args().archive)
