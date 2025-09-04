#!/usr/bin/env python3

import argparse
import os
import re
import ast
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn import metrics
from itertools import combinations

from MLstatkit.stats import Delong_test, Permutation_test, Bootstrapping

# -------------------------------
# CLI argument --rop
# -------------------------------
parser = argparse.ArgumentParser()
parser.add_argument('--rop', type=str, default='false', help='Use ROP or not (true/false)')
args = parser.parse_args()
ROP = args.rop.lower() in ['true', '1', 'yes', 'y']
prefix = "with_rop" if ROP else "without_rop"
print("🩺 Using PH dataset:", prefix)

# -------------------------------
# Utilities
# -------------------------------
def parse_features(features_str):
    features_str = re.sub(r'\s+', ',', features_str.strip())
    features_str = features_str.replace(',,', ',')
    return np.array(ast.literal_eval(features_str), dtype=np.float32)

def patient_level_probs(df, preds, method='mean'):
    df = df.copy()
    df['img_preds'] = preds
    patient_preds, patient_labels = [], []
    for pid in df['ID'].unique():
        subset = df[df['ID'] == pid]
        pred = getattr(np, method)(subset['img_preds'].values)
        label = getattr(np, method)(subset['label'].values)
        patient_preds.append(pred)
        patient_labels.append(label)
    return np.array(patient_labels), np.array(patient_preds)

def patient_level_auc(df, preds, method='mean'):
    y, p = patient_level_probs(df, preds, method)
    return metrics.roc_auc_score(y, p)

def extract_set(df):
    feats = np.vstack(df['features'].values)
    bw = df['bw'].values.reshape(-1, 1)
    ga = df['ga'].values.reshape(-1, 1)
    pma = df['pma'].values.reshape(-1, 1)
    labels = df['label'].values
    return feats, bw, ga, pma, labels, df

# -------------------------------
# Load CSVs
# -------------------------------
csv_dir = "./ph_stratifiedv2"
df_train = pd.read_csv(os.path.join(csv_dir, f"train_{prefix}_split.csv"))
df_val = pd.read_csv(os.path.join(csv_dir, f"val_{prefix}_split.csv"))
df_test = pd.read_csv(os.path.join(csv_dir, f"test_{prefix}_split.csv"))

assert len(set(df_train['ID']) & set(df_val['ID'])) == 0
assert len(set(df_train['ID']) & set(df_test['ID'])) == 0
assert len(set(df_val['ID']) & set(df_test['ID'])) == 0

df_train = pd.concat([df_train, df_val], ignore_index=True)
for df in [df_train, df_test]:
    df['features'] = df['features'].apply(parse_features)

X_train_img, bw_train, ga_train, pma_train, y_train, _ = extract_set(df_train)
X_test_img, bw_test, ga_test, pma_test, y_test, df_test = extract_set(df_test)

# -------------------------------
# Feature combinations
# -------------------------------
combinations_dict = {
    'Image Only': lambda x: x,
    'Image + BW': lambda x: np.hstack([x, bw_test]),
    'Image + GA': lambda x: np.hstack([x, ga_test]),
    'Image + PMA': lambda x: np.hstack([x, pma_test]),
    'Image + BW + GA': lambda x: np.hstack([x, bw_test, ga_test]),
    'Image + BW + PMA': lambda x: np.hstack([x, bw_test, pma_test]),
    'Image + GA + PMA': lambda x: np.hstack([x, ga_test, pma_test]),
    'Image + BW + GA + PMA': lambda x: np.hstack([x, bw_test, ga_test, pma_test]),
    'BW': lambda x: bw_test,
    'GA': lambda x: ga_test,
    'PMA': lambda x: pma_test,
    'BW + GA': lambda x: np.hstack([bw_test, ga_test]),
    'BW + PMA': lambda x: np.hstack([bw_test, pma_test]),
    'GA + PMA': lambda x: np.hstack([ga_test, pma_test]),
    'BW + GA + PMA': lambda x: np.hstack([bw_test, ga_test, pma_test]),
}

# -------------------------------
# Train and evaluate all models
# -------------------------------
results = []

for name, test_func in combinations_dict.items():
    print(f"\n▶ Training: {name}")
    X_train_combo = X_train_img.copy() if 'Image' in name else np.empty((X_train_img.shape[0], 0))
    if 'BW' in name: X_train_combo = np.hstack([X_train_combo, bw_train])
    if 'GA' in name: X_train_combo = np.hstack([X_train_combo, ga_train])
    if 'PMA' in name: X_train_combo = np.hstack([X_train_combo, pma_train])

    X_test_combo = test_func(X_test_img)

    clf = make_pipeline(StandardScaler(), SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=42))
    clf.fit(X_train_combo, y_train)
    probs = clf.predict_proba(X_test_combo)[:, 1]

    image_auc = metrics.roc_auc_score(y_test, probs)
    auc_mean = patient_level_auc(df_test, probs, method='mean')
    auc_median = patient_level_auc(df_test, probs, method='median')

    results.append({
        "Combination": name,
        "Image AUROC": image_auc,
        "Patient AUROC (Mean)": auc_mean,
        "Patient AUROC (Median)": auc_median,
        "Probs": probs.copy()
    })

results_df = pd.DataFrame(results)
print("\n📊 AUROC Table:\n", results_df[["Combination", "Patient AUROC (Median)"]])

# -------------------------------
# Pairwise significance tests
# -------------------------------
print("\n🧪 Running DeLong + Permutation + CI...")

all_probs = {row["Combination"]: row["Probs"] for row in results}
pairwise_results = []

for (name1, p1), (name2, p2) in combinations(all_probs.items(), 2):
    try:
        y, p1_med = patient_level_probs(df_test, p1, method='median')
        _, p2_med = patient_level_probs(df_test, p2, method='median')

        assert p1_med.shape == y.shape and p2_med.shape == y.shape

        auc1, ci1_lower, ci1_upper = Bootstrapping(y, p1_med, metric='roc_auc')
        auc2, ci2_lower, ci2_upper = Bootstrapping(y, p2_med, metric='roc_auc')

        _, p_perm, diff, *_ = Permutation_test(y, p1_med, p2_med, 'roc_auc')
        _, p_delong = Delong_test(y, p1_med, p2_med)

        pairwise_results.append({
            "Model 1": name1,
            "Model 2": name2,
            "AUC 1": auc1,
            "95% CI 1": f"[{ci1_lower:.3f}, {ci1_upper:.3f}]",
            "AUC 2": auc2,
            "95% CI 2": f"[{ci2_lower:.3f}, {ci2_upper:.3f}]",
            "AUC Diff": diff,
            "p_perm": p_perm,
            "p_delong": p_delong,
            "Significant (perm)": p_perm < 0.05,
            "Significant (delong)": p_delong < 0.05
        })

    except Exception as e:
        print(f"⚠️ Error comparing {name1} vs {name2}: {e}")

pairwise_df = pd.DataFrame(pairwise_results)

# -------------------------------
# Save
# -------------------------------
os.makedirs("output", exist_ok=True)
out_path = f"output/pairwise_stats_significant_ph_{prefix}_resnet_pat_level.csv"
pairwise_df.to_csv(out_path, index=False)
print(f"\n✅ Results saved to: {out_path}")
