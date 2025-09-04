
"""
BPD SVM + Permutation + DeLong Testing Script , Trains svms for differnt feature 
combinations and runs statistical tests., Use True for tests on sample with Rop 
and False to exlude Rop .
Usage:
    python bpd_stats_unified.py --rop true
"""

import argparse
import os
import re
import ast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn import metrics
from itertools import combinations

# MLstatkit dependencies
from MLstatkit.stats import Delong_test, Permutation_test, Bootstrapping

# -------------------------------
# Parse CLI args
# -------------------------------
parser = argparse.ArgumentParser()
parser.add_argument('--rop', type=str, default='false', help='Use ROP or not (true/false)')
args = parser.parse_args()
ROP = args.rop.lower() in ['true', '1', 'yes', 'y']
print("🩺 Using ROP data:", ROP)

# -------------------------------
# Helpers
# -------------------------------
def parse_features(features_str):
    features_str = re.sub(r'\s+', ',', features_str.strip())
    features_str = features_str.replace(',,', ',')
    return np.array(ast.literal_eval(features_str), dtype=np.float32)

def patient_level_auc(df, preds, method='mean'):
    df = df.copy()
    df['img_preds'] = preds
    patient_preds, patient_labels = [], []
    for pid in df['ID'].unique():
        subset = df[df['ID'] == pid]
        pred = getattr(np, method)(subset['img_preds'].values)
        label = getattr(np, method)((subset['label']).values)
        patient_preds.append(pred)
        patient_labels.append(label)
    return metrics.roc_auc_score(patient_labels, patient_preds)

def patient_level_probs(df, preds, method='mean'):
    df = df.copy()
    df['img_preds'] = preds
    patient_preds, patient_labels = [], []
    for pid in df['ID'].unique():
        subset = df[df['ID'] == pid]
        pred = getattr(np, method)(subset['img_preds'].values)
        label = getattr(np, method)((subset['label']).values)
        patient_preds.append(pred)
        patient_labels.append(label)
    return patient_labels, patient_preds

def extract_set(df):
    feats = np.vstack(df['features'].values)
    bw = df['bw'].values.reshape(-1, 1)
    ga = df['ga'].values.reshape(-1, 1)
    pma = df['pma'].values.reshape(-1, 1)
    labels = df['label'].values
    return feats, bw, ga, pma, labels, df

# -------------------------------
# Load data
# -------------------------------
csv_dir = "./Bpd_features_stratifiedv2_with_rop/"
prefix = "with_rop" if ROP else "without_rop"

df_train = pd.read_csv(os.path.join(csv_dir, f"train_{prefix}_split.csv"))
df_val = pd.read_csv(os.path.join(csv_dir, f"val_{prefix}_split.csv"))
df_test = pd.read_csv(os.path.join(csv_dir, f"test_{prefix}_split.csv"))

images_to_remove = [
    "CEDA-0010_001063_1_Posterior_os_No.bmp",
    "CEDA-0010_001062_1_Posterior_od_No.bmp",
    "CEDA-0008_001052_1_Posterior_od_No.jpg",
    'CEDA-0008_001053_1_Posterior_os_No.jpg'
]
df_val = df_val[~df_val['imageName'].isin(images_to_remove)]
df_test = df_test[~df_test['imageName'].isin(images_to_remove)]

df_train = pd.concat([df_train, df_val], ignore_index=True)

for df in [df_train, df_test]:
    df['features'] = df['features'].apply(parse_features)

# -------------------------------
# Feature combinations
# -------------------------------
X_train_img, bw_train, ga_train, pma_train, y_train, _ = extract_set(df_train)
X_test_img, bw_test, ga_test, pma_test, y_test, df_test = extract_set(df_test)

combinations = {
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

results = []
for name, test_func in combinations.items():
    print(f"\n▶ Evaluating: {name}")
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
print("\n📊 Final AUROC Results:\n", results_df)

# -------------------------------
# Pairwise significance (Permutation + DeLong)
# -------------------------------
print("\n🧪 Running Pairwise Statistical Tests...")
all_probs = {row["Combination"]: row["Probs"] for row in results}
pairwise_stats = []

for (name1, p1), (name2, p2) in combinations(all_probs.items(), 2):
    if len(p1) != len(p2): continue
    try:
        y1, p1_med = patient_level_probs(df_test, p1, 'median')
        y2, p2_med = patient_level_probs(df_test, p2, 'median')
        assert np.allclose(y1, y2)
        y_test_arr = np.asarray(y1)

        auc1 = metrics.roc_auc_score(y_test_arr, p1_med)
        auc2 = metrics.roc_auc_score(y_test_arr, p2_med)

        # Permutation
        _, _, p_perm, diff, *_ = Permutation_test(y_test_arr, p1_med, p2_med, 'roc_auc')
        # DeLong
        _, p_delong = Delong_test(y_test_arr, p1_med, p2_med)

        pairwise_stats.append({
            "Model 1": name1,
            "Model 2": name2,
            "AUC 1": auc1,
            "AUC 2": auc2,
            "diff": diff,
            "p_perm": p_perm,
            "p_delong": p_delong,
            "Significant (perm < 0.05)": p_perm < 0.05,
            "Significant (delong < 0.05)": p_delong < 0.05
        })
    except Exception as e:
        print(f"⚠️ Error comparing {name1} vs {name2}: {e}")

# Save
final_df = pd.DataFrame(pairwise_stats)
print("\n📊 Pairwise Significance Tests:\n", final_df)
os.makedirs("output", exist_ok=True)
out_path = f"output/pairwise_stats_significant_bpd_{prefix}_resnet_pat_level.csv"
final_df.to_csv(out_path, index=False)
print(f"✅ Saved: {out_path}")
