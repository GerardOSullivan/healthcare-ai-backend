"""
=============================================================================
PALLIATIVE CARE AI — MODEL TRAINING SCRIPT
=============================================================================
Usage:
    python train_model.py                          # Train on dummy data
    python train_model.py --data your_data.xlsx    # Train on real data

What this script does:
    1. Loads patient data (dummy or real Excel)
    2. Engineers advanced features (rolling vitals trends, rate-of-change)
    3. Trains an optimised ensemble model
    4. Saves the trained model to model/trained_model.pkl
    5. Outputs a full performance report (PNG) to outputs/

GDPR NOTE:
    This script runs entirely locally. No data is sent anywhere.
    The saved model file contains NO patient data — only learned patterns.

TO SWAP IN REAL DATA:
    Replace generate_dummy_data() call with:
        df = pd.read_excel('your_data.xlsx')
    Then adjust FEATURE_COLUMNS and TARGET_COLUMN below to match your columns.
=============================================================================
"""

import argparse
import os
import pickle
import warnings
import json
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score, accuracy_score, f1_score
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV, calibration_curve

warnings.filterwarnings('ignore')
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# =============================================================================
# CONFIGURATION — adjust these when using real data
# =============================================================================
TARGET_COLUMN = 'deteriorated_within_24h'   # Column containing 0/1 outcome
PATIENT_ID_COLUMN = 'patient_id'            # Column identifying each patient

# These are the base clinical measurements. The script auto-generates
# additional engineered features (trends, rolling averages) on top.
BASE_FEATURE_COLUMNS = [
    'age', 'days_in_hospital', 'prior_episodes', 'medications_count',
    'heart_rate', 'systolic_bp', 'oxygen_saturation', 'temperature_c',
    'respiratory_rate', 'pain_score', 'consciousness_encoded',
    'mobility_score', 'hour_of_day', 'days_since_last_episode'
]

FEATURE_DISPLAY_NAMES = {
    'age':                          'Age',
    'days_in_hospital':             'Days in Hospital',
    'prior_episodes':               'Prior Deterioration Episodes',
    'medications_count':            'Number of Medications',
    'heart_rate':                   'Heart Rate (bpm)',
    'systolic_bp':                  'Systolic BP (mmHg)',
    'oxygen_saturation':            'Oxygen Saturation (%)',
    'temperature_c':                'Body Temperature (°C)',
    'respiratory_rate':             'Respiratory Rate (breaths/min)',
    'pain_score':                   'Pain Score (0-10)',
    'consciousness_encoded':        'Consciousness Level',
    'mobility_score':               'Mobility Score',
    'hour_of_day':                  'Hour of Day',
    'days_since_last_episode':      'Days Since Last Episode',
    # Engineered features (auto-generated)
    'hr_rolling_mean':              'Heart Rate 3-Reading Average',
    'o2_rolling_mean':              'O2 Sat 3-Reading Average',
    'rr_rolling_mean':              'Resp Rate 3-Reading Average',
    'hr_trend':                     'Heart Rate Trend (rising/falling)',
    'o2_trend':                     'O2 Sat Trend (rising/falling)',
    'rr_trend':                     'Resp Rate Trend (rising/falling)',
    'news2_score':                  'NEWS2 Early Warning Score',
    'is_night':                     'Night-time Reading (0-6am)',
    'vitals_instability':           'Vital Signs Instability Index',
}


# =============================================================================
# STEP 1: GENERATE DUMMY DATA
# =============================================================================

def generate_dummy_data(n_patients=1000):
    """Generates realistic dummy palliative care patient data with multiple
    readings per patient, simulating the kind of longitudinal data a real
    hospital would have."""

    print(f"  Generating dummy data for {n_patients} patients...")
    records = []

    for patient_id in range(1, n_patients + 1):
        age = np.random.randint(55, 95)
        prior_episodes = np.random.poisson(1.5)
        days_in_hospital = np.random.randint(1, 60)
        medications_count = np.random.randint(3, 15)
        fragility = np.clip(
            (age - 55) / 40 * 0.3 + min(prior_episodes, 5) / 5 * 0.4 + np.random.uniform(0, 0.3),
            0, 1
        )
        n_readings = np.random.randint(6, 18)

        for i in range(n_readings):
            hr   = np.clip(np.random.normal(75 + fragility * 30, 12), 40, 160)
            sbp  = np.clip(np.random.normal(120 - fragility * 25, 14), 60, 210)
            o2   = np.clip(np.random.normal(96 - fragility * 6, 2), 78, 100)
            temp = np.clip(np.random.normal(37.0 + fragility * 0.9, 0.4), 35.0, 41.5)
            rr   = np.clip(np.random.normal(16 + fragility * 10, 3), 8, 45)
            pain = np.clip(np.random.normal(fragility * 7, 2), 0, 10)

            con_probs = np.array([
                max(0.05, 0.7 - fragility * 0.5),
                max(0.05, 0.2 + fragility * 0.2),
                max(0.03, 0.08 + fragility * 0.2),
                max(0.01, fragility * 0.1)
            ])
            con_probs /= con_probs.sum()
            consciousness = np.random.choice(['Alert','Confused','Drowsy','Unresponsive'], p=con_probs)
            mobility = np.random.choice([1,2,3], p=[
                max(0.05, 0.5-fragility*0.4), 0.3, min(0.95, 0.2+fragility*0.4)
            ])
            hour = np.random.randint(0, 24)
            days_since = max(0, np.random.exponential(7))

            # Deterioration probability — realistic clinical drivers
            det_prob = np.clip(
                fragility * 0.30 +
                max(0, (rr - 20) / 20) * 0.22 +
                max(0, (95 - o2) / 15) * 0.22 +
                (0.12 if consciousness in ['Drowsy', 'Unresponsive'] else 0) +
                (0.08 if consciousness == 'Confused' else 0) +
                (0.06 if 0 <= hour <= 5 else 0) +
                max(0, (pain - 5) / 5) * 0.08 +
                (0.05 if sbp < 90 else 0) +
                (0.05 if hr > 110 else 0),
                0.02, 0.95
            )

            records.append({
                PATIENT_ID_COLUMN:          patient_id,
                'age':                      round(age),
                'days_in_hospital':         days_in_hospital + i,
                'prior_episodes':           prior_episodes,
                'medications_count':        medications_count,
                'heart_rate':               round(hr, 1),
                'systolic_bp':              round(sbp, 1),
                'oxygen_saturation':        round(o2, 1),
                'temperature_c':            round(temp, 1),
                'respiratory_rate':         round(rr, 1),
                'pain_score':               round(pain, 1),
                'consciousness_level':      consciousness,
                'mobility_score':           mobility,
                'hour_of_day':              hour,
                'days_since_last_episode':  round(days_since, 1),
                TARGET_COLUMN:              int(np.random.random() < det_prob)
            })

    df = pd.DataFrame(records)
    print(f"  ✓ {len(df):,} readings | {df[TARGET_COLUMN].mean():.1%} deterioration rate")
    return df


# =============================================================================
# STEP 2: FEATURE ENGINEERING
# =============================================================================
# This is the single biggest lever for improving accuracy.
# Instead of just feeding the model a snapshot of one reading, we give it:
#  - Rolling averages (what has the trend been over the last 3 readings?)
#  - Rate-of-change (is O2 saturation dropping fast?)
#  - NEWS2 score (validated clinical early warning score used in the NHS)
#  - Vitals instability index (how much are vitals jumping around?)
#
# These features capture TRAJECTORY not just current state.
# A patient with O2 at 93% and FALLING is far more concerning than one at
# 93% and stable. The base model couldn't distinguish these.
# =============================================================================

def engineer_features(df):
    """Creates advanced features from raw vitals."""
    df = df.copy()

    # Encode consciousness first (needed for NEWS2)
    le = LabelEncoder()
    df['consciousness_encoded'] = le.fit_transform(df['consciousness_level'])
    # Alert=0, Confused=1, Drowsy=2, Unresponsive=3

    # Sort so rolling calculations are in time order per patient
    df = df.sort_values([PATIENT_ID_COLUMN, 'days_in_hospital']).reset_index(drop=True)

    # ── Rolling means (3-reading window per patient) ──────────────────────
    for col, new_col in [('heart_rate', 'hr_rolling_mean'),
                         ('oxygen_saturation', 'o2_rolling_mean'),
                         ('respiratory_rate', 'rr_rolling_mean')]:
        df[new_col] = df.groupby(PATIENT_ID_COLUMN)[col].transform(
            lambda x: x.rolling(3, min_periods=1).mean()
        )

    # ── Trends (rate of change vs previous reading) ───────────────────────
    for col, new_col in [('heart_rate', 'hr_trend'),
                         ('oxygen_saturation', 'o2_trend'),
                         ('respiratory_rate', 'rr_trend')]:
        df[new_col] = df.groupby(PATIENT_ID_COLUMN)[col].transform(
            lambda x: x.diff().fillna(0)
        )

    # ── NEWS2 Early Warning Score (validated NHS clinical score) ──────────
    # Each vital is scored 0-3 based on how far from normal it is.
    # Total score ≥ 5 = high risk in clinical practice.
    def news2_rr(rr):
        if rr <= 8: return 3
        elif rr <= 11: return 1
        elif rr <= 20: return 0
        elif rr <= 24: return 2
        else: return 3

    def news2_o2(o2):
        if o2 <= 91: return 3
        elif o2 <= 93: return 2
        elif o2 <= 95: return 1
        else: return 0

    def news2_sbp(sbp):
        if sbp <= 90: return 3
        elif sbp <= 100: return 2
        elif sbp <= 110: return 1
        elif sbp <= 219: return 0
        else: return 3

    def news2_hr(hr):
        if hr <= 40: return 3
        elif hr <= 50: return 1
        elif hr <= 90: return 0
        elif hr <= 110: return 1
        elif hr <= 130: return 2
        else: return 3

    def news2_temp(t):
        if t <= 35.0: return 3
        elif t <= 36.0: return 1
        elif t <= 38.0: return 0
        elif t <= 39.0: return 1
        else: return 2

    df['news2_score'] = (
        df['respiratory_rate'].apply(news2_rr) +
        df['oxygen_saturation'].apply(news2_o2) +
        df['systolic_bp'].apply(news2_sbp) +
        df['heart_rate'].apply(news2_hr) +
        df['temperature_c'].apply(news2_temp) +
        df['consciousness_encoded'].apply(lambda c: 3 if c >= 2 else (1 if c == 1 else 0))
    )

    # ── Night-time flag ───────────────────────────────────────────────────
    df['is_night'] = df['hour_of_day'].apply(lambda h: 1 if 0 <= h <= 6 else 0)

    # ── Vitals instability (std dev over last 3 readings) ─────────────────
    df['vitals_instability'] = df.groupby(PATIENT_ID_COLUMN)['heart_rate'].transform(
        lambda x: x.rolling(3, min_periods=1).std().fillna(0)
    )

    engineered = ['hr_rolling_mean','o2_rolling_mean','rr_rolling_mean',
                  'hr_trend','o2_trend','rr_trend',
                  'news2_score','is_night','vitals_instability']

    all_features = BASE_FEATURE_COLUMNS + engineered
    print(f"  ✓ Engineered {len(engineered)} additional features (rolling averages, trends, NEWS2 score)")
    print(f"  ✓ Total features: {len(all_features)}")
    return df, all_features


# =============================================================================
# STEP 3: TRAIN AN ENSEMBLE MODEL
# =============================================================================
# We use a Voting Classifier — three different models that each "vote".
# This is more robust than any single model because different algorithms
# catch different patterns. The final prediction is a weighted average.
#
# Models in the ensemble:
#  1. Random Forest — good with non-linear interactions, robust to outliers
#  2. Gradient Boosting — builds trees sequentially, very good at accuracy
#  3. Logistic Regression — a linear baseline that provides stability
# =============================================================================

def train_ensemble(X_train, y_train):
    """Trains a voting ensemble of three complementary models."""

    rf = RandomForestClassifier(
        n_estimators=400, max_depth=10, class_weight='balanced',
        min_samples_leaf=8, random_state=RANDOM_SEED, n_jobs=-1
    )
    gb = GradientBoostingClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, random_state=RANDOM_SEED
    )
    lr = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=RANDOM_SEED))
    ])

    ensemble = VotingClassifier(
        estimators=[('rf', rf), ('gb', gb), ('lr', lr)],
        voting='soft',      # soft = average predicted probabilities (better than hard vote)
        weights=[3, 3, 1]   # RF and GB get 3x the vote weight of LR
    )
    ensemble.fit(X_train, y_train)
    return ensemble, rf, gb


# =============================================================================
# STEP 4: EVALUATE
# =============================================================================

def evaluate(model, X_train, X_test, y_train, y_test):
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    accuracy  = accuracy_score(y_test, y_pred)
    auc_roc   = roc_auc_score(y_test, y_proba)
    avg_prec  = average_precision_score(y_test, y_proba)
    f1        = f1_score(y_test, y_pred)
    cm        = confusion_matrix(y_test, y_pred)

    cv = cross_val_score(
        model, X_train, y_train,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED),
        scoring='roc_auc', n_jobs=-1
    )

    tn, fp, fn, tp = cm.ravel()
    print("\n  ┌─────────────────────────────────────────────────────┐")
    print("  │              MODEL PERFORMANCE SUMMARY              │")
    print("  ├─────────────────────────────────────────────────────┤")
    print(f"  │  Accuracy:          {accuracy:.1%}                          │")
    print(f"  │  AUC-ROC:           {auc_roc:.3f}  (0.5=random, 1.0=perfect) │")
    print(f"  │  Avg Precision:     {avg_prec:.3f}                          │")
    print(f"  │  F1 Score:          {f1:.3f}                          │")
    print(f"  │  Cross-Val AUC:     {cv.mean():.3f} ± {cv.std():.3f}              │")
    print("  ├─────────────────────────────────────────────────────┤")
    print(f"  │  True Positives:    {tp:4d}  (caught deteriorations)      │")
    print(f"  │  True Negatives:    {tn:4d}  (correctly stable)           │")
    print(f"  │  False Positives:   {fp:4d}  (unnecessary alerts)         │")
    print(f"  │  False Negatives:   {fn:4d}  (missed — key metric)        │")
    print("  └─────────────────────────────────────────────────────┘")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Stable','Deteriorating'])}")

    return y_pred, y_proba, auc_roc, avg_prec, cv, cm


# =============================================================================
# STEP 5: GENERATE PERFORMANCE REPORT
# =============================================================================

def generate_report(model, rf_model, X_test, y_test, y_pred, y_proba,
                    auc_roc, avg_prec, cv_scores, cm, feature_columns):

    BLUE, RED, GREEN = '#2563EB', '#DC2626', '#16A34A'
    ORANGE, PURPLE, GRAY = '#EA580C', '#7C3AED', '#6B7280'
    BG = '#F8FAFC'

    fig = plt.figure(figsize=(22, 28), facecolor=BG)
    fig.suptitle(
        'Palliative Care Patient Deterioration Prediction\nEnhanced Model — Performance Report',
        fontsize=18, fontweight='bold', y=0.98, color='#1E293B'
    )
    gs = gridspec.GridSpec(4, 2, figure=fig, hspace=0.45, wspace=0.35,
                           top=0.94, bottom=0.04, left=0.07, right=0.97)

    # ── ROC Curve ─────────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor('white')
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    ax1.plot(fpr, tpr, color=BLUE, lw=2.5, label=f'Ensemble Model (AUC={auc_roc:.3f})')
    ax1.plot([0,1],[0,1], color=GRAY, lw=1.5, ls='--', label='Random (AUC=0.50)')
    ax1.fill_between(fpr, tpr, alpha=0.08, color=BLUE)
    ax1.set_xlabel('False Positive Rate', fontsize=9)
    ax1.set_ylabel('True Positive Rate', fontsize=9)
    ax1.set_title('ROC Curve', fontsize=11, fontweight='bold', pad=8)
    ax1.legend(fontsize=9)
    ax1.set_xlim([0,1]); ax1.set_ylim([0,1.02])

    # ── Precision-Recall ──────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor('white')
    prec, rec, thresholds_pr = precision_recall_curve(y_test, y_proba)
    ax2.plot(rec, prec, color=ORANGE, lw=2.5, label=f'Model (AP={avg_prec:.3f})')
    ax2.axhline(y=y_test.mean(), color=GRAY, lw=1.5, ls='--', label=f'Baseline: {y_test.mean():.2f}')
    ax2.fill_between(rec, prec, alpha=0.08, color=ORANGE)
    ax2.set_xlabel('Recall (% deteriorations caught)', fontsize=9)
    ax2.set_ylabel('Precision (% alerts that are real)', fontsize=9)
    ax2.set_title('Precision-Recall Curve', fontsize=11, fontweight='bold', pad=8)
    ax2.legend(fontsize=9)
    ax2.set_xlim([0,1]); ax2.set_ylim([0,1.02])

    # ── Confusion Matrix ──────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_facecolor('white')
    tn, fp, fn, tp = cm.ravel()
    total = cm.sum()
    labels = np.array([
        [f'True Negatives\n{tn:,}  ({tn/total:.1%})\n✓ Correctly stable',
         f'False Positives\n{fp:,}  ({fp/total:.1%})\nUnneeded alert'],
        [f'False Negatives\n{fn:,}  ({fn/total:.1%})\n✗ MISSED event',
         f'True Positives\n{tp:,}  ({tp/total:.1%})\n✓ Caught event']
    ])
    colors_cm = np.array([[GREEN, ORANGE],[RED, BLUE]])
    for i in range(2):
        for j in range(2):
            ax3.add_patch(plt.Rectangle((j,1-i),1,1,facecolor=colors_cm[i,j],alpha=0.15,edgecolor='white',linewidth=2))
            ax3.text(j+0.5, 1.5-i, labels[i,j], ha='center', va='center',
                     fontsize=8.5, fontweight='bold', color=colors_cm[i,j])
    ax3.set_xlim(0,2); ax3.set_ylim(0,2)
    ax3.set_xticks([0.5,1.5]); ax3.set_xticklabels(['Predicted: Stable','Predicted: Deteriorating'],fontsize=10)
    ax3.set_yticks([0.5,1.5]); ax3.set_yticklabels(['Actual: Deteriorating','Actual: Stable'],fontsize=10)
    ax3.set_title('Confusion Matrix', fontsize=11, fontweight='bold', pad=8)
    ax3.tick_params(length=0)

    # ── Feature Importance (from Random Forest component) ─────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor('white')
    # Extract the fitted RF from the ensemble's named estimators
    rf_component = model.named_estimators_['rf']
    importances = rf_component.feature_importances_
    indices = np.argsort(importances)[-15:]  # Top 15
    display_names = [FEATURE_DISPLAY_NAMES.get(feature_columns[i], feature_columns[i]) for i in indices]
    bar_colors = [BLUE if importances[i] > np.median(importances) else '#93C5FD' for i in indices]
    ax4.barh(range(len(indices)), importances[indices], color=bar_colors, edgecolor='white', height=0.7)
    ax4.set_yticks(range(len(indices))); ax4.set_yticklabels(display_names, fontsize=8)
    ax4.set_xlabel('Importance Score', fontsize=9)
    ax4.set_title('Feature Importance — Top 15 Predictors', fontsize=11, fontweight='bold', pad=8)
    for idx, val_idx in enumerate(indices):
        ax4.text(importances[val_idx]+0.001, idx, f'{importances[val_idx]:.3f}',
                 va='center', fontsize=7.5, color=BLUE)

    # ── Risk Score Distribution ───────────────────────────────────────────
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.set_facecolor('white')
    ax5.hist(y_proba[y_test==0], bins=40, alpha=0.55, color=GREEN, label='Stable', density=True, edgecolor='white')
    ax5.hist(y_proba[y_test==1], bins=40, alpha=0.55, color=RED, label='Deteriorated', density=True, edgecolor='white')
    ax5.axvline(x=0.5, color='black', lw=2, ls='--', label='Threshold (0.5)')
    ax5.axvline(x=0.35, color=ORANGE, lw=1.5, ls=':', label='Conservative (0.35)')
    ax5.set_xlabel('Predicted Risk Score', fontsize=9)
    ax5.set_ylabel('Density', fontsize=9)
    ax5.set_title('Risk Score Distributions\nClear separation = better model', fontsize=11, fontweight='bold', pad=8)
    ax5.legend(fontsize=8.5)

    # ── NEWS2 Score vs Model Score ────────────────────────────────────────
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.set_facecolor('white')
    if 'news2_score' in X_test.columns:
        news2_vals = X_test['news2_score'].values
        scatter = ax6.scatter(news2_vals, y_proba, c=y_test.values,
                              cmap='RdYlGn_r', alpha=0.4, s=15, edgecolors='none')
        plt.colorbar(scatter, ax=ax6, label='Actual Outcome (0=Stable, 1=Deteriorated)')
        ax6.set_xlabel('NEWS2 Clinical Score (validated NHS score)', fontsize=9)
        ax6.set_ylabel('Model Risk Score', fontsize=9)
        ax6.set_title('Model vs NEWS2 Score\nHigh correlation = model aligns with clinical practice', fontsize=11, fontweight='bold', pad=8)
        # Correlation
        corr = np.corrcoef(news2_vals, y_proba)[0,1]
        ax6.text(0.05, 0.92, f'Correlation: r={corr:.3f}', transform=ax6.transAxes,
                 fontsize=10, color=BLUE, fontweight='bold')

    # ── Cross-Validation ──────────────────────────────────────────────────
    ax7 = fig.add_subplot(gs[3, 0])
    ax7.set_facecolor('white')
    folds = [f'Fold {i+1}' for i in range(len(cv_scores))]
    bar_colors_cv = [GREEN if s >= cv_scores.mean() else BLUE for s in cv_scores]
    bars = ax7.bar(folds, cv_scores, color=bar_colors_cv, edgecolor='white', width=0.5)
    ax7.axhline(y=cv_scores.mean(), color=RED, lw=2, ls='--', label=f'Mean: {cv_scores.mean():.3f}')
    ax7.fill_between([-0.5, len(cv_scores)-0.5],
                     cv_scores.mean()-cv_scores.std(), cv_scores.mean()+cv_scores.std(),
                     alpha=0.1, color=RED, label=f'±1 SD: {cv_scores.std():.3f}')
    for bar, s in zip(bars, cv_scores):
        ax7.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
                 f'{s:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax7.set_ylabel('AUC-ROC', fontsize=9)
    ax7.set_ylim([0.5, 1.0])
    ax7.set_title('5-Fold Cross-Validation\nLow variance = model will generalise to new patients', fontsize=11, fontweight='bold', pad=8)
    ax7.legend(fontsize=9)

    # ── Calibration Curve ────────────────────────────────────────────────
    ax8 = fig.add_subplot(gs[3, 1])
    ax8.set_facecolor('white')
    fraction_of_positives, mean_predicted_value = calibration_curve(y_test, y_proba, n_bins=10)
    ax8.plot(mean_predicted_value, fraction_of_positives, 's-', color=BLUE, lw=2, label='Model')
    ax8.plot([0,1],[0,1], color=GRAY, lw=1.5, ls='--', label='Perfectly calibrated')
    ax8.fill_between([0,1],[0,1], alpha=0.05, color=GRAY)
    ax8.set_xlabel('Mean Predicted Risk Score', fontsize=9)
    ax8.set_ylabel('Actual Fraction That Deteriorated', fontsize=9)
    ax8.set_title('Calibration Curve\nDo risk scores match real-world probability?\n(dots on the diagonal = well calibrated)', fontsize=11, fontweight='bold', pad=8)
    ax8.legend(fontsize=9)
    ax8.set_xlim([0,1]); ax8.set_ylim([0,1])

    os.makedirs('outputs', exist_ok=True)
    out_path = 'outputs/model_performance_report.png'
    plt.savefig(out_path, dpi=160, bbox_inches='tight', facecolor=BG)
    plt.close()
    print(f"  ✓ Performance report → {out_path}")


# =============================================================================
# STEP 6: SAVE MODEL + METADATA
# =============================================================================

def save_model(model, feature_columns, auc_roc, cv_scores, label_encoder):
    os.makedirs('model', exist_ok=True)
    model_bundle = {
        'model':            model,
        'feature_columns':  feature_columns,
        'label_encoder':    label_encoder,
        'auc_roc':          auc_roc,
        'cv_mean':          float(cv_scores.mean()),
        'cv_std':           float(cv_scores.std()),
        'trained_at':       datetime.now().isoformat(),
        'target_column':    TARGET_COLUMN,
        'feature_display':  FEATURE_DISPLAY_NAMES,
    }
    with open('model/trained_model.pkl', 'wb') as f:
        pickle.dump(model_bundle, f)

    # Also save metadata as readable JSON
    meta = {k: v for k, v in model_bundle.items() if k not in ['model', 'label_encoder']}
    with open('model/model_metadata.json', 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"  ✓ Model saved → model/trained_model.pkl")
    print(f"  ✓ Metadata  → model/model_metadata.json")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='Train palliative care deterioration model')
    parser.add_argument('--data', type=str, default=None,
                        help='Path to Excel file with real patient data (optional)')
    parser.add_argument('--patients', type=int, default=1000,
                        help='Number of dummy patients to generate if no --data provided')
    args = parser.parse_args()

    print("=" * 60)
    print("  PALLIATIVE CARE AI — TRAINING")
    print("=" * 60)

    # Load data
    print("\n[1/6] Loading data...")
    if args.data:
        print(f"  Loading real data from: {args.data}")
        df = pd.read_excel(args.data)
        print(f"  ✓ Loaded {len(df):,} rows, {len(df.columns)} columns")
    else:
        print("  No --data file provided. Using dummy data.")
        df = generate_dummy_data(n_patients=args.patients)

    # Feature engineering
    print("\n[2/6] Engineering features...")
    df, feature_columns = engineer_features(df)

    X = df[feature_columns]
    y = df[TARGET_COLUMN]

    # Label encoder (needed for prediction later)
    le = LabelEncoder()
    le.fit(['Alert', 'Confused', 'Drowsy', 'Unresponsive'])

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_SEED, stratify=y
    )
    print(f"\n[3/6] Train: {len(X_train):,} | Test: {len(X_test):,}")

    # Train
    print("\n[4/6] Training ensemble model (RF + GradientBoosting + LogisticRegression)...")
    ensemble, rf_model, gb_model = train_ensemble(X_train, y_train)
    print("  ✓ Ensemble trained")

    # Evaluate
    print("\n[5/6] Evaluating...")
    y_pred, y_proba, auc_roc, avg_prec, cv_scores, cm = evaluate(
        ensemble, X_train, X_test, y_train, y_test
    )

    # Report
    print("\n[6/6] Generating report...")
    generate_report(ensemble, rf_model, X_test, y_test, y_pred, y_proba,
                    auc_roc, avg_prec, cv_scores, cm, feature_columns)

    # Save
    save_model(ensemble, feature_columns, auc_roc, cv_scores, le)

    print("\n" + "=" * 60)
    print("  ✅ TRAINING COMPLETE")
    print(f"  AUC-ROC: {auc_roc:.3f} | CV Mean: {cv_scores.mean():.3f}")
    print("  Next steps:")
    print("    Predict on new data:  python predict.py --data new_patients.xlsx")
    print("    Start web interface:  python app.py")
    print("=" * 60)


if __name__ == '__main__':
    main()
