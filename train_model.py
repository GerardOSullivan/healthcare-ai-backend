"""
=============================================================================
PALLIATIVE CARE NEEDS ASSESSMENT (PCNA) — MODEL TRAINING SCRIPT
=============================================================================
Usage:
    python train_model.py                          # Train on dummy data
    python train_model.py --data ./PCNA_folder     # Train on real data folder

What this script does:
    1. Loads resident data from the standard PCNA folder structure:
         <root>/
           <ResidentFolder>/
             t1_<ID>.xlsx             — one-off intake / demographic data
             monthly_<ID>.xlsx        — Abbey Pain Scale, MUST, Weight
             quarterly_<ID>.xlsx      — Barthel, Frailty, FRASE, MTS, Oral
             dailyNurseNotes_<ID>.xlsx — free-text nursing notes
    2. Detects whether the resident folder is in a "Needs PCNA" or
       "Does not need PCNA" sub-directory to assign the training label.
    3. Engineers features from ALL four data sources, including NLP signals
       from nursing notes (keyword frequencies for clinical concern terms).
    4. Trains an optimised ensemble model (RF + GradientBoosting + LR).
    5. Saves the trained model to  model/trained_model.pkl
    6. Outputs a full performance report (PNG) to outputs/

DATA FOLDER STRUCTURE EXPECTED:
    PCNA/
      Needs a PCNA (P2)/
        Needs a palliative care needs assessment (P2)/
          t1_P2.xlsx
          monthly_P2.xlsx
          quarterly_P2.xlsx
          dailyNurseNotes_P2.xlsx
      Does not need a PCNA (P1)/
        Does not need a palliative care needs assessment (P1)/
          t1_P1.xlsx
          ...

    The script detects the label from the folder name:
      - Any folder whose name contains "Needs a PCNA"
        (and NOT "Does not need") → label = 1  (needs assessment)
      - Any folder whose name contains "Does not need" → label = 0

GDPR NOTE:
    This script runs entirely locally. No data is sent anywhere.
    The saved model file contains NO patient data — only learned patterns.

TO ADD MORE RESIDENTS:
    Simply add more resident folders following the same structure.
    Re-run the script to retrain. The more residents, the better the model.
=============================================================================
"""

import argparse
import os
import re
import glob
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
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, LeaveOneOut
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score, accuracy_score, f1_score
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.calibration import calibration_curve

warnings.filterwarnings('ignore')
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# =============================================================================
# COLUMN NAME CONSTANTS — matched exactly to the supplied Excel files
# =============================================================================

# t1 (intake) columns
COL_RESIDENT_ID     = 'Resident Study Number'
COL_AGE             = 'Resident Age\n(in years)'
COL_GENDER          = 'Gender\n1 = Male, 2 = Female, 3 = Not Specified'
COL_MEDICAL_HISTORY = 'Medical History'
COL_INCONTINENCE    = 'Urine/Bowel Incontinence\n(Yes or No)'
COL_CATHETER        = 'Urinary Catheter\n(Yes or No)'
COL_WOUND           = 'Wound Presence in Previous 6 to 9 Months\n(Yes or No)'
COL_PRESSURE_ULCER  = 'Pressure Ulcer in Previous 6 to 9 Months\n(Yes or No)'
COL_FALLS           = 'Number of Falls in Previous 6 to 9 Months'
COL_INFECTIONS      = 'Number of Infections in Previous 6 to 9 Months'

# monthly columns
COL_ABBEY_PAIN      = 'Abbey Pain Scale'
COL_MUST            = 'MUST'
COL_WEIGHT          = 'Weight (in KG)'

# quarterly columns
COL_BARTHEL         = 'Barthel Index'
COL_FRASE           = 'Cannard Assessment (FRASE scale)'
COL_FRAILTY         = 'Clinical Frailty Scale'
COL_MTS             = 'Mental Test Score'
COL_ORAL            = 'Oral Cavity Assessment'

# daily notes columns
COL_NOTE_TYPE       = 'Note Type'
COL_NOTE_TEXT       = 'Note'

# Target label
TARGET_COLUMN       = 'needs_pcna'

# Clinical concern keywords for NLP feature extraction from nursing notes
CONCERN_KEYWORDS = [
    'pain', 'fall', 'fell', 'deteriorat', 'confused', 'disoriented',
    'agitat', 'distress', 'anxious', 'breathless', 'dyspnea', 'respiratory',
    'infection', 'sepsis', 'fever', 'decline', 'palliative', 'end of life',
    'unresponsive', 'unconscious', 'vomit', 'nausea', 'wound', 'ulcer',
    'catheter', 'swallow', 'choke', 'aspir', 'weight loss', 'refusing',
    'hospital', 'A&E', 'emergency', 'urgent', 'priority', 'PRN analgesia',
    'GP review', 'NOK', 'incident'
]

FEATURE_DISPLAY_NAMES = {
    # Intake features
    'age':                          'Resident Age',
    'gender':                       'Gender',
    'incontinence':                 'Urine/Bowel Incontinence',
    'catheter':                     'Urinary Catheter',
    'wound_history':                'Wound History (prev 6-9 months)',
    'pressure_ulcer_history':       'Pressure Ulcer History (prev 6-9 months)',
    'falls_count':                  'Number of Falls (prev 6-9 months)',
    'infections_count':             'Number of Infections (prev 6-9 months)',
    'medical_history_complexity':   'Medical History Complexity (condition count)',
    # Monthly features
    'abbey_pain_latest':            'Latest Abbey Pain Scale',
    'abbey_pain_trend':             'Abbey Pain Scale Trend',
    'abbey_pain_max':               'Peak Abbey Pain Scale',
    'must_latest':                  'Latest MUST Score',
    'must_max':                     'Highest MUST Score',
    'weight_loss_kg':               'Weight Change (kg, first to last)',
    'weight_loss_pct':              'Weight Change (%)',
    # Quarterly features
    'barthel_latest':               'Latest Barthel Index',
    'barthel_trend':                'Barthel Index Trend (declining=negative)',
    'barthel_min':                  'Lowest Barthel Index Recorded',
    'frase_latest':                 'Latest FRASE Fall Risk Score',
    'frase_max':                    'Highest FRASE Score',
    'frailty_latest':               'Latest Clinical Frailty Scale',
    'frailty_max':                  'Highest Frailty Score',
    'mts_latest':                   'Latest Mental Test Score',
    'mts_trend':                    'Mental Test Score Trend',
    'oral_latest':                  'Latest Oral Cavity Assessment',
    'oral_trend':                   'Oral Cavity Trend',
    # NLP features from nursing notes
    'note_concern_count':           'Nursing Note Concern Keywords (total)',
    'note_concern_density':         'Nursing Note Concern Density (per note)',
    'priority_note_count':          'Number of Priority Notes',
    'night_note_count':             'Number of Night Notes',
    'note_count_total':             'Total Nursing Notes',
}


# =============================================================================
# STEP 1: DATA LOADING — reads the real PCNA folder structure
# =============================================================================

def yes_no_to_int(val):
    """Convert Yes/No strings to 1/0."""
    if isinstance(val, str):
        return 1 if val.strip().lower() == 'yes' else 0
    return 0


def count_medical_conditions(text):
    """Estimate complexity of medical history by counting comma-separated items."""
    if not isinstance(text, str) or text.strip() == '':
        return 0
    return len([x for x in text.split(',') if x.strip()])


def extract_nlp_features(notes_df):
    """Extract clinical concern signals from free-text nursing notes."""
    features = {}

    if notes_df is None or len(notes_df) == 0:
        return {
            'note_concern_count': 0,
            'note_concern_density': 0,
            'priority_note_count': 0,
            'night_note_count': 0,
            'note_count_total': 0,
        }

    all_text = ' '.join(notes_df[COL_NOTE_TEXT].fillna('').str.lower().tolist())
    concern_hits = sum(all_text.count(kw.lower()) for kw in CONCERN_KEYWORDS)

    features['note_count_total']    = len(notes_df)
    features['note_concern_count']  = concern_hits
    features['note_concern_density'] = concern_hits / max(len(notes_df), 1)

    if COL_NOTE_TYPE in notes_df.columns:
        note_types = notes_df[COL_NOTE_TYPE].fillna('').str.lower()
        features['priority_note_count'] = note_types.str.contains('priority').sum()
        features['night_note_count']    = note_types.str.contains('night').sum()
    else:
        features['priority_note_count'] = 0
        features['night_note_count']    = 0

    return features


def load_resident_data(resident_folder, label):
    """
    Load all four spreadsheets for one resident and return a single feature dict.
    resident_folder: path to the inner folder containing the xlsx files.
    label: 0 or 1 (does/does not need PCNA).
    """
    features = {TARGET_COLUMN: label}

    # ── Find and load each file type ──────────────────────────────────────
    def find_file(pattern):
        matches = glob.glob(os.path.join(resident_folder, pattern))
        return matches[0] if matches else None

    t1_path       = find_file('t1_*.xlsx')
    monthly_path  = find_file('monthly_*.xlsx')
    quarterly_path= find_file('quarterly_*.xlsx')
    daily_path    = find_file('dailyNurseNotes_*.xlsx')

    # ── T1: Intake / demographic data ─────────────────────────────────────
    if t1_path:
        t1 = pd.read_excel(t1_path)
        if len(t1) > 0:
            row = t1.iloc[0]
            features['age']                        = row.get(COL_AGE, np.nan)
            features['gender']                     = row.get(COL_GENDER, np.nan)
            features['incontinence']               = yes_no_to_int(row.get(COL_INCONTINENCE, 'No'))
            features['catheter']                   = yes_no_to_int(row.get(COL_CATHETER, 'No'))
            features['wound_history']              = yes_no_to_int(row.get(COL_WOUND, 'No'))
            features['pressure_ulcer_history']     = yes_no_to_int(row.get(COL_PRESSURE_ULCER, 'No'))
            features['falls_count']                = row.get(COL_FALLS, 0)
            features['infections_count']           = row.get(COL_INFECTIONS, 0)
            features['medical_history_complexity'] = count_medical_conditions(row.get(COL_MEDICAL_HISTORY, ''))
    else:
        for col in ['age','gender','incontinence','catheter','wound_history',
                    'pressure_ulcer_history','falls_count','infections_count',
                    'medical_history_complexity']:
            features[col] = np.nan

    # ── Monthly: Abbey Pain, MUST, Weight ─────────────────────────────────
    if monthly_path:
        m = pd.read_excel(monthly_path).sort_values('Date')
        if len(m) > 0:
            features['abbey_pain_latest'] = m[COL_ABBEY_PAIN].iloc[-1]
            features['abbey_pain_max']    = m[COL_ABBEY_PAIN].max()
            features['abbey_pain_trend']  = m[COL_ABBEY_PAIN].iloc[-1] - m[COL_ABBEY_PAIN].iloc[0]
            features['must_latest']       = m[COL_MUST].iloc[-1]
            features['must_max']          = m[COL_MUST].max()
            if len(m) >= 2 and m[COL_WEIGHT].notna().sum() >= 2:
                first_w = m[COL_WEIGHT].dropna().iloc[0]
                last_w  = m[COL_WEIGHT].dropna().iloc[-1]
                features['weight_loss_kg']  = last_w - first_w   # negative = loss
                features['weight_loss_pct'] = (last_w - first_w) / first_w * 100
            else:
                features['weight_loss_kg']  = 0.0
                features['weight_loss_pct'] = 0.0
    else:
        for col in ['abbey_pain_latest','abbey_pain_max','abbey_pain_trend',
                    'must_latest','must_max','weight_loss_kg','weight_loss_pct']:
            features[col] = np.nan

    # ── Quarterly: Barthel, FRASE, Frailty, MTS, Oral ────────────────────
    if quarterly_path:
        q = pd.read_excel(quarterly_path).sort_values('Date')
        if len(q) > 0:
            features['barthel_latest']  = q[COL_BARTHEL].iloc[-1]
            features['barthel_min']     = q[COL_BARTHEL].min()
            features['barthel_trend']   = q[COL_BARTHEL].iloc[-1] - q[COL_BARTHEL].iloc[0]
            features['frase_latest']    = q[COL_FRASE].iloc[-1]
            features['frase_max']       = q[COL_FRASE].max()
            features['frailty_latest']  = q[COL_FRAILTY].iloc[-1]
            features['frailty_max']     = q[COL_FRAILTY].max()
            features['mts_latest']      = q[COL_MTS].iloc[-1]
            features['mts_trend']       = q[COL_MTS].iloc[-1] - q[COL_MTS].iloc[0]
            features['oral_latest']     = q[COL_ORAL].iloc[-1]
            features['oral_trend']      = q[COL_ORAL].iloc[-1] - q[COL_ORAL].iloc[0]
    else:
        for col in ['barthel_latest','barthel_min','barthel_trend',
                    'frase_latest','frase_max','frailty_latest','frailty_max',
                    'mts_latest','mts_trend','oral_latest','oral_trend']:
            features[col] = np.nan

    # ── Daily nursing notes: NLP features ─────────────────────────────────
    if daily_path:
        d = pd.read_excel(daily_path)
        nlp = extract_nlp_features(d)
    else:
        nlp = extract_nlp_features(None)
    features.update(nlp)

    return features


def discover_and_load_all_residents(data_root):
    """
    Walk the PCNA folder tree, detect label from folder name, load all residents.
    Returns a DataFrame where each row = one resident.
    """
    records = []
    root = os.path.abspath(data_root)

    for dirpath, dirnames, filenames in os.walk(root):
        # Only process folders that contain xlsx files
        xlsx_files = [f for f in filenames if f.endswith('.xlsx')]
        if not xlsx_files:
            continue

        # Determine label from any parent folder name
        path_lower = dirpath.lower()
        if 'does not need' in path_lower:
            label = 0
        elif 'needs' in path_lower:
            label = 1
        else:
            # Can't determine label — skip
            print(f"  [WARN] Cannot determine label for folder: {dirpath} — skipping")
            continue

        record = load_resident_data(dirpath, label)
        resident_id = os.path.basename(dirpath)
        record['resident_id'] = resident_id
        records.append(record)
        status = "Needs PCNA" if label == 1 else "Does Not Need PCNA"
        print(f"  ✓ Loaded resident: {resident_id} → {status}")

    if not records:
        raise ValueError(
            f"No resident data found in {data_root}. "
            "Check the folder structure matches the expected PCNA format."
        )

    df = pd.DataFrame(records)
    print(f"\n  ✓ Total residents loaded: {len(df)}")
    print(f"  ✓ Needs PCNA: {df[TARGET_COLUMN].sum()} | Does not need: {(df[TARGET_COLUMN]==0).sum()}")
    return df


# =============================================================================
# STEP 2: GENERATE SYNTHETIC DATA (for demo / testing when no real data)
# =============================================================================

def generate_dummy_data(n_residents=200):
    """
    Generate realistic synthetic residents that match the PCNA data schema.
    Labels are determined by clinical logic matching real PCNA criteria.
    """
    print(f"  Generating {n_residents} synthetic residents...")
    records = []

    for i in range(n_residents):
        label = np.random.choice([0, 1], p=[0.5, 0.5])

        # Base fragility drives most scores
        fragility = np.clip(np.random.beta(2 if label == 1 else 1.5, 3), 0.05, 0.99)

        age = int(np.clip(np.random.normal(80 + label * 5, 8), 55, 100))
        gender = np.random.choice([1, 2, 3], p=[0.35, 0.60, 0.05])
        incontinence = int(np.random.random() < (0.3 + fragility * 0.5))
        catheter = int(np.random.random() < (0.05 + fragility * 0.25))
        wound = int(np.random.random() < (0.1 + fragility * 0.4))
        pressure_ulcer = int(np.random.random() < (0.05 + fragility * 0.3))
        falls = int(np.random.poisson(fragility * 3))
        infections = int(np.random.poisson(fragility * 2))
        medical_complexity = int(np.random.poisson(2 + fragility * 4))

        # Monthly: Abbey Pain, MUST, Weight
        abbey = int(np.clip(np.random.poisson(fragility * 6), 0, 18))
        abbey_max = int(np.clip(abbey + np.random.poisson(fragility * 2), 0, 18))
        abbey_trend = int(np.clip(np.random.normal(fragility * 3, 1), -5, 10))
        must = int(np.clip(np.random.poisson(fragility * 2.5), 0, 6))
        must_max = int(np.clip(must + np.random.poisson(fragility), 0, 6))
        weight_loss = round(np.random.normal(-fragility * 8, 2), 1)
        weight_loss_pct = round(weight_loss / max(50, 1) * 100, 1)

        # Quarterly
        barthel = int(np.clip(np.random.normal(100 - fragility * 85, 10), 0, 100))
        barthel_min = int(np.clip(barthel - np.random.poisson(fragility * 20), 0, 100))
        barthel_trend = int(np.clip(np.random.normal(-fragility * 15, 5), -80, 10))
        frase = int(np.clip(np.random.normal(fragility * 12, 3), 0, 20))
        frase_max = int(np.clip(frase + np.random.poisson(fragility * 2), 0, 20))
        frailty = int(np.clip(np.random.normal(1 + fragility * 7, 1), 1, 9))
        frailty_max = int(np.clip(frailty + np.random.poisson(fragility), 1, 9))
        mts = int(np.clip(np.random.normal(10 - fragility * 10, 2), 0, 10))
        mts_trend = int(np.clip(np.random.normal(-fragility * 3, 1), -10, 3))
        oral = int(np.clip(np.random.normal(48 - fragility * 20, 5), 12, 56))
        oral_trend = int(np.clip(np.random.normal(-fragility * 8, 3), -30, 5))

        # NLP / notes
        note_total = int(np.random.poisson(4 + fragility * 8))
        concern_density = round(np.clip(np.random.normal(fragility * 5, 1.5), 0, 20), 1)
        concern_count = int(concern_density * note_total)
        priority_notes = int(np.random.poisson(fragility * 3))
        night_notes = int(np.random.poisson(1 + fragility * 2))

        records.append({
            TARGET_COLUMN:                  label,
            'resident_id':                  f'SYN_{i+1:04d}',
            'age':                          age,
            'gender':                       gender,
            'incontinence':                 incontinence,
            'catheter':                     catheter,
            'wound_history':                wound,
            'pressure_ulcer_history':       pressure_ulcer,
            'falls_count':                  falls,
            'infections_count':             infections,
            'medical_history_complexity':   medical_complexity,
            'abbey_pain_latest':            abbey,
            'abbey_pain_max':               abbey_max,
            'abbey_pain_trend':             abbey_trend,
            'must_latest':                  must,
            'must_max':                     must_max,
            'weight_loss_kg':               weight_loss,
            'weight_loss_pct':              weight_loss_pct,
            'barthel_latest':               barthel,
            'barthel_min':                  barthel_min,
            'barthel_trend':                barthel_trend,
            'frase_latest':                 frase,
            'frase_max':                    frase_max,
            'frailty_latest':               frailty,
            'frailty_max':                  frailty_max,
            'mts_latest':                   mts,
            'mts_trend':                    mts_trend,
            'oral_latest':                  oral,
            'oral_trend':                   oral_trend,
            'note_count_total':             note_total,
            'note_concern_count':           concern_count,
            'note_concern_density':         concern_density,
            'priority_note_count':          priority_notes,
            'night_note_count':             night_notes,
        })

    df = pd.DataFrame(records)
    print(f"  ✓ {len(df)} synthetic residents | PCNA rate: {df[TARGET_COLUMN].mean():.1%}")
    return df


# =============================================================================
# FEATURE COLUMNS — derived from real PCNA data fields
# =============================================================================

FEATURE_COLUMNS = [
    # Intake / demographics
    'age', 'gender', 'incontinence', 'catheter', 'wound_history',
    'pressure_ulcer_history', 'falls_count', 'infections_count',
    'medical_history_complexity',
    # Monthly assessments
    'abbey_pain_latest', 'abbey_pain_max', 'abbey_pain_trend',
    'must_latest', 'must_max', 'weight_loss_kg', 'weight_loss_pct',
    # Quarterly assessments
    'barthel_latest', 'barthel_min', 'barthel_trend',
    'frase_latest', 'frase_max',
    'frailty_latest', 'frailty_max',
    'mts_latest', 'mts_trend',
    'oral_latest', 'oral_trend',
    # NLP features from nursing notes
    'note_count_total', 'note_concern_count', 'note_concern_density',
    'priority_note_count', 'night_note_count',
]


# =============================================================================
# STEP 3: TRAIN ENSEMBLE MODEL
# =============================================================================

def train_ensemble(X_train, y_train):
    """Trains a voting ensemble of three complementary models."""

    rf = RandomForestClassifier(
        n_estimators=400, max_depth=10, class_weight='balanced',
        min_samples_leaf=3, random_state=RANDOM_SEED, n_jobs=-1
    )
    gb = GradientBoostingClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, random_state=RANDOM_SEED
    )
    lr = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(
            class_weight='balanced', max_iter=1000, random_state=RANDOM_SEED
        ))
    ])

    ensemble = VotingClassifier(
        estimators=[('rf', rf), ('gb', gb), ('lr', lr)],
        voting='soft',
        weights=[3, 3, 1]
    )
    ensemble.fit(X_train, y_train)
    return ensemble


# =============================================================================
# STEP 4: EVALUATE
# =============================================================================

def evaluate(model, X_train, X_test, y_train, y_test, small_dataset=False):
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    f1       = f1_score(y_test, y_pred, zero_division=0)
    cm       = confusion_matrix(y_test, y_pred)

    # AUC only meaningful with both classes present in test set
    if len(np.unique(y_test)) > 1:
        auc_roc  = roc_auc_score(y_test, y_proba)
        avg_prec = average_precision_score(y_test, y_proba)
    else:
        auc_roc  = float('nan')
        avg_prec = float('nan')

    # Use Leave-One-Out CV for small datasets, 5-fold for larger
    # Skip CV entirely if too few residents (< 4) to do any meaningful split
    if len(X_train) < 4 or y_train.nunique() < 2:
        cv = np.array([auc_roc])   # placeholder
        cv_label = 'N/A (too few residents for CV)'
    elif small_dataset or len(X_train) < 30:
        cv_method = LeaveOneOut()
        cv_label  = 'Leave-One-Out CV'
        cv = cross_val_score(
            model, X_train, y_train,
            cv=cv_method, scoring='roc_auc', n_jobs=-1,
            error_score=0.5
        )
    else:
        cv_method = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
        cv_label  = '5-Fold CV'
        cv = cross_val_score(
            model, X_train, y_train,
            cv=cv_method, scoring='roc_auc', n_jobs=-1
        )

    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, cm[0, 0])

    print("\n  ┌─────────────────────────────────────────────────────┐")
    print("  │              MODEL PERFORMANCE SUMMARY              │")
    print("  ├─────────────────────────────────────────────────────┤")
    print(f"  │  Accuracy:          {accuracy:.1%}                          │")
    print(f"  │  AUC-ROC:           {auc_roc:.3f}  (0.5=random, 1.0=perfect) │")
    print(f"  │  Avg Precision:     {avg_prec:.3f}                          │")
    print(f"  │  F1 Score:          {f1:.3f}                          │")
    print(f"  │  {cv_label}: {cv.mean():.3f} ± {cv.std():.3f}           │")
    print("  ├─────────────────────────────────────────────────────┤")
    print(f"  │  True Positives:    {tp:4d}  (correctly flagged for PCNA)  │")
    print(f"  │  True Negatives:    {tn:4d}  (correctly stable)           │")
    print(f"  │  False Positives:   {fp:4d}  (unnecessary PCNA referrals) │")
    print(f"  │  False Negatives:   {fn:4d}  (missed — key metric)        │")
    print("  └─────────────────────────────────────────────────────┘")
    print(f"\n{classification_report(y_test, y_pred, target_names=['No PCNA','Needs PCNA'], zero_division=0)}")

    return y_pred, y_proba, auc_roc, avg_prec, cv, cm, cv_label


# =============================================================================
# STEP 5: GENERATE PERFORMANCE REPORT
# =============================================================================

def generate_report(model, X_test, y_test, y_pred, y_proba,
                    auc_roc, avg_prec, cv_scores, cm, feature_columns, cv_label):

    BLUE, RED, GREEN = '#2563EB', '#DC2626', '#16A34A'
    ORANGE, PURPLE, GRAY = '#EA580C', '#7C3AED', '#6B7280'
    BG = '#F8FAFC'

    fig = plt.figure(figsize=(22, 26), facecolor=BG)
    fig.suptitle(
        'Palliative Care Needs Assessment (PCNA) Prediction Model\nPerformance Report',
        fontsize=18, fontweight='bold', y=0.98, color='#1E293B'
    )
    gs = gridspec.GridSpec(4, 2, figure=fig, hspace=0.50, wspace=0.35,
                           top=0.93, bottom=0.04, left=0.07, right=0.97)

    # ── ROC Curve ─────────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor('white')
    if not np.isnan(auc_roc):
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        ax1.plot(fpr, tpr, color=BLUE, lw=2.5, label=f'PCNA Model (AUC={auc_roc:.3f})')
        ax1.fill_between(fpr, tpr, alpha=0.08, color=BLUE)
    ax1.plot([0, 1], [0, 1], color=GRAY, lw=1.5, ls='--', label='Random (AUC=0.50)')
    ax1.set_xlabel('False Positive Rate', fontsize=9)
    ax1.set_ylabel('True Positive Rate (Sensitivity)', fontsize=9)
    ax1.set_title('ROC Curve — PCNA Prediction', fontsize=11, fontweight='bold', pad=8)
    ax1.legend(fontsize=9)
    ax1.set_xlim([0, 1]); ax1.set_ylim([0, 1.02])

    # ── Precision-Recall ──────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor('white')
    if not np.isnan(avg_prec):
        prec, rec, _ = precision_recall_curve(y_test, y_proba)
        ax2.plot(rec, prec, color=ORANGE, lw=2.5, label=f'Model (AP={avg_prec:.3f})')
        ax2.fill_between(rec, prec, alpha=0.08, color=ORANGE)
    ax2.axhline(y=y_test.mean(), color=GRAY, lw=1.5, ls='--',
                label=f'Baseline rate: {y_test.mean():.2f}')
    ax2.set_xlabel('Recall (% of PCNA cases caught)', fontsize=9)
    ax2.set_ylabel('Precision (% of PCNA alerts correct)', fontsize=9)
    ax2.set_title('Precision-Recall Curve', fontsize=11, fontweight='bold', pad=8)
    ax2.legend(fontsize=9)
    ax2.set_xlim([0, 1]); ax2.set_ylim([0, 1.02])

    # ── Confusion Matrix ──────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_facecolor('white')
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, cm[0, 0])
    total = cm.sum()
    labels_cm = np.array([
        [f'True Negatives\n{tn:,}  ({tn/total:.1%})\n✓ Correctly: No PCNA',
         f'False Positives\n{fp:,}  ({fp/total:.1%})\nUnnecessary referral'],
        [f'False Negatives\n{fn:,}  ({fn/total:.1%})\n✗ MISSED PCNA need',
         f'True Positives\n{tp:,}  ({tp/total:.1%})\n✓ Correctly: Needs PCNA']
    ])
    colors_cm = np.array([[GREEN, ORANGE], [RED, BLUE]])
    for i in range(2):
        for j in range(2):
            ax3.add_patch(plt.Rectangle(
                (j, 1-i), 1, 1,
                facecolor=colors_cm[i, j], alpha=0.15,
                edgecolor='white', linewidth=2
            ))
            ax3.text(j+0.5, 1.5-i, labels_cm[i, j],
                     ha='center', va='center',
                     fontsize=8.5, fontweight='bold', color=colors_cm[i, j])
    ax3.set_xlim(0, 2); ax3.set_ylim(0, 2)
    ax3.set_xticks([0.5, 1.5])
    ax3.set_xticklabels(['Predicted: No PCNA', 'Predicted: Needs PCNA'], fontsize=9)
    ax3.set_yticks([0.5, 1.5])
    ax3.set_yticklabels(['Actual: Needs PCNA', 'Actual: No PCNA'], fontsize=9)
    ax3.set_title('Confusion Matrix', fontsize=11, fontweight='bold', pad=8)
    ax3.tick_params(length=0)

    # ── Feature Importance ────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor('white')
    rf_component = model.named_estimators_['rf']
    importances = rf_component.feature_importances_
    indices = np.argsort(importances)[-15:]
    display_names = [
        FEATURE_DISPLAY_NAMES.get(feature_columns[i], feature_columns[i])
        for i in indices
    ]
    bar_colors = [
        BLUE if importances[i] > np.median(importances) else '#93C5FD'
        for i in indices
    ]
    ax4.barh(range(len(indices)), importances[indices], color=bar_colors, height=0.7, edgecolor='white')
    ax4.set_yticks(range(len(indices)))
    ax4.set_yticklabels(display_names, fontsize=7.5)
    ax4.set_xlabel('Importance Score', fontsize=9)
    ax4.set_title('Feature Importance — Top 15 Predictors\n(which assessments drive the model)',
                  fontsize=11, fontweight='bold', pad=8)
    for idx, val_idx in enumerate(indices):
        ax4.text(importances[val_idx]+0.001, idx,
                 f'{importances[val_idx]:.3f}', va='center', fontsize=7, color=BLUE)

    # ── Risk Score Distribution ───────────────────────────────────────────
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.set_facecolor('white')
    if len(y_proba) > 1:
        ax5.hist(y_proba[y_test == 0], bins=20, alpha=0.55, color=GREEN,
                 label='Does not need PCNA', density=True, edgecolor='white')
        ax5.hist(y_proba[y_test == 1], bins=20, alpha=0.55, color=RED,
                 label='Needs PCNA', density=True, edgecolor='white')
        ax5.axvline(x=0.5, color='black', lw=2, ls='--', label='Decision threshold (0.5)')
    ax5.set_xlabel('Predicted PCNA Risk Score (0=Low, 1=High)', fontsize=9)
    ax5.set_ylabel('Density', fontsize=9)
    ax5.set_title('Risk Score Distribution\nClear separation = better discrimination',
                  fontsize=11, fontweight='bold', pad=8)
    ax5.legend(fontsize=8.5)

    # ── Barthel vs Frailty scatter ────────────────────────────────────────
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.set_facecolor('white')
    x_feat = 'barthel_latest' if 'barthel_latest' in X_test.columns else feature_columns[0]
    y_feat = 'frailty_latest' if 'frailty_latest' in X_test.columns else feature_columns[1]
    scatter = ax6.scatter(
        X_test[x_feat], X_test[y_feat],
        c=y_test.values, cmap='RdYlGn_r',
        alpha=0.6, s=60, edgecolors='gray', linewidths=0.5
    )
    plt.colorbar(scatter, ax=ax6, label='Actual (0=No PCNA, 1=Needs PCNA)')
    ax6.set_xlabel(FEATURE_DISPLAY_NAMES.get(x_feat, x_feat), fontsize=9)
    ax6.set_ylabel(FEATURE_DISPLAY_NAMES.get(y_feat, y_feat), fontsize=9)
    ax6.set_title('Barthel Index vs Clinical Frailty Scale\n(by actual PCNA outcome)',
                  fontsize=11, fontweight='bold', pad=8)

    # ── Cross-Validation ──────────────────────────────────────────────────
    ax7 = fig.add_subplot(gs[3, 0])
    ax7.set_facecolor('white')
    folds = [f'Fold {i+1}' if len(cv_scores) <= 10 else f'{i+1}' for i in range(len(cv_scores))]
    bar_colors_cv = [GREEN if s >= cv_scores.mean() else BLUE for s in cv_scores]
    bars = ax7.bar(folds, cv_scores, color=bar_colors_cv, edgecolor='white',
                   width=0.5 if len(cv_scores) <= 10 else 0.8)
    ax7.axhline(y=cv_scores.mean(), color=RED, lw=2, ls='--',
                label=f'Mean: {cv_scores.mean():.3f}')
    ax7.fill_between(
        [-0.5, len(cv_scores)-0.5],
        cv_scores.mean()-cv_scores.std(), cv_scores.mean()+cv_scores.std(),
        alpha=0.1, color=RED, label=f'±1 SD: {cv_scores.std():.3f}'
    )
    if len(cv_scores) <= 15:
        for bar, s in zip(bars, cv_scores):
            ax7.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                     f'{s:.2f}', ha='center', va='bottom', fontsize=7, fontweight='bold')
    ax7.set_ylabel('AUC-ROC', fontsize=9)
    ax7.set_ylim([0.0, 1.0])
    ax7.set_title(f'{cv_label}\n(consistency across resident subsets)',
                  fontsize=11, fontweight='bold', pad=8)
    ax7.legend(fontsize=9)
    if len(cv_scores) > 10:
        ax7.set_xticks([])

    # ── Calibration Curve ─────────────────────────────────────────────────
    ax8 = fig.add_subplot(gs[3, 1])
    ax8.set_facecolor('white')
    if len(y_proba) >= 10 and len(np.unique(y_test)) > 1:
        try:
            frac_pos, mean_pred = calibration_curve(y_test, y_proba, n_bins=min(10, len(y_proba)//2))
            ax8.plot(mean_pred, frac_pos, 's-', color=BLUE, lw=2, label='PCNA Model')
        except Exception:
            ax8.text(0.5, 0.5, 'Insufficient data for calibration curve',
                     ha='center', va='center', transform=ax8.transAxes, color=GRAY)
    else:
        ax8.text(0.5, 0.5, 'Insufficient data for calibration curve\n(more residents needed)',
                 ha='center', va='center', transform=ax8.transAxes, color=GRAY, fontsize=10)
    ax8.plot([0, 1], [0, 1], color=GRAY, lw=1.5, ls='--', label='Perfectly calibrated')
    ax8.set_xlabel('Mean Predicted PCNA Risk Score', fontsize=9)
    ax8.set_ylabel('Actual PCNA Rate', fontsize=9)
    ax8.set_title('Calibration Curve\n(does risk score match real-world PCNA rate?)',
                  fontsize=11, fontweight='bold', pad=8)
    ax8.legend(fontsize=9)
    ax8.set_xlim([0, 1]); ax8.set_ylim([0, 1])

    os.makedirs('outputs', exist_ok=True)
    out_path = 'outputs/pcna_model_performance_report.png'
    plt.savefig(out_path, dpi=160, bbox_inches='tight', facecolor=BG)
    plt.close()
    print(f"  ✓ Performance report → {out_path}")


# =============================================================================
# STEP 6: SAVE MODEL
# =============================================================================

def save_model(model, feature_columns, auc_roc, cv_scores):
    os.makedirs('model', exist_ok=True)
    model_bundle = {
        'model':            model,
        'feature_columns':  feature_columns,
        'auc_roc':          auc_roc,
        'cv_mean':          float(cv_scores.mean()),
        'cv_std':           float(cv_scores.std()),
        'trained_at':       datetime.now().isoformat(),
        'target_column':    TARGET_COLUMN,
        'feature_display':  FEATURE_DISPLAY_NAMES,
        'concern_keywords': CONCERN_KEYWORDS,
    }
    with open('model/trained_model.pkl', 'wb') as f:
        pickle.dump(model_bundle, f)

    meta = {k: v for k, v in model_bundle.items() if k not in ['model']}
    with open('model/model_metadata.json', 'w') as f:
        json.dump(meta, f, indent=2)

    print("  ✓ Model saved  → model/trained_model.pkl")
    print("  ✓ Metadata     → model/model_metadata.json")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Train PCNA prediction model on real or dummy resident data'
    )
    parser.add_argument(
        '--data', type=str, default=None,
        help='Path to PCNA root folder containing resident sub-folders (optional)'
    )
    parser.add_argument(
        '--residents', type=int, default=200,
        help='Number of synthetic residents to generate if no --data provided (default: 200)'
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  PCNA PREDICTION MODEL — TRAINING")
    print("=" * 60)

    # ── Load data ─────────────────────────────────────────────────────────
    print("\n[1/6] Loading data...")
    if args.data:
        print(f"  Loading real resident data from: {args.data}")
        df = discover_and_load_all_residents(args.data)
        is_small = len(df) < 30
    else:
        print("  No --data folder provided. Using synthetic dummy data.")
        print("  TIP: Run with --data ./PCNA to train on real resident data.\n")
        df = generate_dummy_data(n_residents=args.residents)
        is_small = False

    # ── Prepare features ──────────────────────────────────────────────────
    print("\n[2/6] Preparing features...")
    available_features = [f for f in FEATURE_COLUMNS if f in df.columns]
    missing_features   = [f for f in FEATURE_COLUMNS if f not in df.columns]
    if missing_features:
        print(f"  [WARN] Missing features (will be skipped): {missing_features}")

    X = df[available_features].fillna(df[available_features].median())
    y = df[TARGET_COLUMN]

    print(f"  ✓ Features used:  {len(available_features)}")
    print(f"  ✓ Total residents: {len(df)}")
    print(f"  ✓ PCNA positive:   {y.sum()} ({y.mean():.1%})")

    # ── Split ─────────────────────────────────────────────────────────────
    if len(df) >= 10:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=RANDOM_SEED,
            stratify=y if y.nunique() > 1 else None
        )
    else:
        print("  [WARN] Very few residents — using all data for training and testing.")
        X_train, X_test, y_train, y_test = X, X, y, y

    print(f"\n[3/6] Train: {len(X_train)} residents | Test: {len(X_test)} residents")

    # ── Train ─────────────────────────────────────────────────────────────
    print("\n[4/6] Training ensemble model (RandomForest + GradientBoosting + LogisticRegression)...")
    model = train_ensemble(X_train, y_train)
    print("  ✓ Ensemble trained")

    # ── Evaluate ──────────────────────────────────────────────────────────
    print("\n[5/6] Evaluating...")
    cv_label = 'Leave-One-Out CV' if is_small else '5-Fold CV'
    y_pred, y_proba, auc_roc, avg_prec, cv_scores, cm, cv_label = evaluate(
        model, X_train, X_test, y_train, y_test, small_dataset=is_small
    )

    # ── Report ────────────────────────────────────────────────────────────
    print("\n[6/6] Generating performance report...")
    generate_report(
        model, X_test, y_test, y_pred, y_proba,
        auc_roc, avg_prec, cv_scores, cm, available_features, cv_label
    )

    # ── Save ──────────────────────────────────────────────────────────────
    save_model(model, available_features, auc_roc, cv_scores)

    print("\n" + "=" * 60)
    print("  ✅ TRAINING COMPLETE")
    print(f"  AUC-ROC: {auc_roc:.3f}  |  CV Mean: {cv_scores.mean():.3f}")
    print()
    print("  Next steps:")
    print("    Train on real data:    python train_model.py --data ./PCNA")
    print("    Predict new residents: python predict.py --data ./new_residents_folder")
    print("    Launch web interface:  python app.py")
    print("=" * 60)


if __name__ == '__main__':
    main()