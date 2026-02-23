"""
=============================================================================
PALLIATIVE CARE NEEDS ASSESSMENT (PCNA) — PREDICTION SCRIPT
=============================================================================
Run predictions on new, unseen resident data using the trained model.

TWO MODES:

  MODE 1 — BATCH (process a folder of resident data, e.g. nightly run):
    python predict.py --data ./new_residents_folder
    python predict.py --data ./new_residents_folder --threshold 0.4

  MODE 2 — SINGLE RESIDENT (manual entry via command line):
    python predict.py --single

  MODE 3 — CALLED FROM THE WEB APP:
    app.py calls predict_single() and predict_batch_folder() directly.

INPUT FORMAT (batch):
    The --data folder must follow the same structure as training data:
      <root>/
        <ResidentFolder>/
          t1_<ID>.xlsx
          monthly_<ID>.xlsx
          quarterly_<ID>.xlsx
          dailyNurseNotes_<ID>.xlsx

    Labels (Needs/Does not need PCNA) are NOT required for prediction —
    the model predicts them.

OUTPUTS:
    Batch mode saves:
      outputs/predictions_TIMESTAMP.xlsx      — full results with risk scores
      outputs/high_risk_alerts_TIMESTAMP.xlsx — only high-risk residents

GDPR NOTE:
    All processing is local. No data leaves this machine.
=============================================================================
"""

import argparse
import glob
import json
import os
import pickle
import sys
from datetime import datetime

import numpy as np
import pandas as pd

MODEL_PATH = 'model/trained_model.pkl'

# Risk thresholds — tune these based on clinical preference
ALERT_LEVELS = [
    (0.00, 0.35, 'LOW',    '✅ Low Risk',         'Routine monitoring. No immediate action needed.'),
    (0.35, 0.55, 'MEDIUM', '⚠️  Medium Risk',      'Increase review frequency. Flag for next clinical handover.'),
    (0.55, 0.70, 'HIGH',   '🚨 High Risk',         'Clinical review recommended within 24 hours.'),
    (0.70, 1.01, 'URGENT', '🔴 Urgent — Assess Now', 'Initiate palliative care needs assessment immediately.'),
]

# Concern keywords (must match those used in training)
CONCERN_KEYWORDS = [
    'pain', 'fall', 'fell', 'deteriorat', 'confused', 'disoriented',
    'agitat', 'distress', 'anxious', 'breathless', 'dyspnea', 'respiratory',
    'infection', 'sepsis', 'fever', 'decline', 'palliative', 'end of life',
    'unresponsive', 'unconscious', 'vomit', 'nausea', 'wound', 'ulcer',
    'catheter', 'swallow', 'choke', 'aspir', 'weight loss', 'refusing',
    'hospital', 'A&E', 'emergency', 'urgent', 'priority', 'PRN analgesia',
    'GP review', 'NOK', 'incident'
]

# Column names — must match training script exactly
COL_AGE             = 'Resident Age\n(in years)'
COL_GENDER          = 'Gender\n1 = Male, 2 = Female, 3 = Not Specified'
COL_MEDICAL_HISTORY = 'Medical History'
COL_INCONTINENCE    = 'Urine/Bowel Incontinence\n(Yes or No)'
COL_CATHETER        = 'Urinary Catheter\n(Yes or No)'
COL_WOUND           = 'Wound Presence in Previous 6 to 9 Months\n(Yes or No)'
COL_PRESSURE_ULCER  = 'Pressure Ulcer in Previous 6 to 9 Months\n(Yes or No)'
COL_FALLS           = 'Number of Falls in Previous 6 to 9 Months'
COL_INFECTIONS      = 'Number of Infections in Previous 6 to 9 Months'
COL_ABBEY_PAIN      = 'Abbey Pain Scale'
COL_MUST            = 'MUST'
COL_WEIGHT          = 'Weight (in KG)'
COL_BARTHEL         = 'Barthel Index'
COL_FRASE           = 'Cannard Assessment (FRASE scale)'
COL_FRAILTY         = 'Clinical Frailty Scale'
COL_MTS             = 'Mental Test Score'
COL_ORAL            = 'Oral Cavity Assessment'
COL_NOTE_TYPE       = 'Note Type'
COL_NOTE_TEXT       = 'Note'


# =============================================================================
# HELPERS
# =============================================================================

def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: No trained model found at {MODEL_PATH}")
        print("Run training first:  python train_model.py")
        sys.exit(1)
    with open(MODEL_PATH, 'rb') as f:
        bundle = pickle.load(f)
    return bundle


def get_alert_level(score):
    for low, high, level, label, action in ALERT_LEVELS:
        if low <= score < high:
            return level, label, action
    return 'URGENT', '🔴 Urgent — Assess Now', 'Initiate palliative care needs assessment immediately.'


def yes_no_to_int(val):
    if isinstance(val, str):
        return 1 if val.strip().lower() == 'yes' else 0
    return 0


def count_medical_conditions(text):
    if not isinstance(text, str) or not text.strip():
        return 0
    return len([x for x in text.split(',') if x.strip()])


def extract_nlp_features_from_df(notes_df):
    """Extract NLP concern signals from a daily notes DataFrame."""
    if notes_df is None or len(notes_df) == 0:
        return {
            'note_count_total': 0,
            'note_concern_count': 0,
            'note_concern_density': 0,
            'priority_note_count': 0,
            'night_note_count': 0,
        }
    all_text = ' '.join(notes_df[COL_NOTE_TEXT].fillna('').str.lower().tolist())
    concern_hits = sum(all_text.count(kw.lower()) for kw in CONCERN_KEYWORDS)
    note_types = notes_df[COL_NOTE_TYPE].fillna('').str.lower() if COL_NOTE_TYPE in notes_df.columns else pd.Series([])
    return {
        'note_count_total':    len(notes_df),
        'note_concern_count':  concern_hits,
        'note_concern_density': round(concern_hits / max(len(notes_df), 1), 3),
        'priority_note_count': int(note_types.str.contains('priority').sum()),
        'night_note_count':    int(note_types.str.contains('night').sum()),
    }


def extract_nlp_features_from_text(notes_text: str, note_type: str = 'day'):
    """Extract NLP features from a single free-text note (for single-resident mode)."""
    text_lower = notes_text.lower()
    concern_hits = sum(text_lower.count(kw.lower()) for kw in CONCERN_KEYWORDS)
    return {
        'note_count_total':    1,
        'note_concern_count':  concern_hits,
        'note_concern_density': float(concern_hits),
        'priority_note_count': 1 if 'priority' in note_type.lower() else 0,
        'night_note_count':    1 if 'night' in note_type.lower() else 0,
    }


# =============================================================================
# FEATURE ENGINEERING — mirrors train_model.py logic
# =============================================================================

def build_features_from_dicts(t1: dict, monthly: dict, quarterly: dict, nlp: dict) -> dict:
    """
    Assembles a flat feature dict from the four data source dicts.
    Missing values default to 0 or NaN as appropriate.
    """
    features = {}

    # Intake
    features['age']                        = t1.get('age', np.nan)
    features['gender']                     = t1.get('gender', np.nan)
    features['incontinence']               = t1.get('incontinence', 0)
    features['catheter']                   = t1.get('catheter', 0)
    features['wound_history']              = t1.get('wound_history', 0)
    features['pressure_ulcer_history']     = t1.get('pressure_ulcer_history', 0)
    features['falls_count']                = t1.get('falls_count', 0)
    features['infections_count']           = t1.get('infections_count', 0)
    features['medical_history_complexity'] = t1.get('medical_history_complexity', 0)

    # Monthly
    features['abbey_pain_latest']  = monthly.get('abbey_pain_latest', np.nan)
    features['abbey_pain_max']     = monthly.get('abbey_pain_max', np.nan)
    features['abbey_pain_trend']   = monthly.get('abbey_pain_trend', 0)
    features['must_latest']        = monthly.get('must_latest', np.nan)
    features['must_max']           = monthly.get('must_max', np.nan)
    features['weight_loss_kg']     = monthly.get('weight_loss_kg', 0)
    features['weight_loss_pct']    = monthly.get('weight_loss_pct', 0)

    # Quarterly
    features['barthel_latest']  = quarterly.get('barthel_latest', np.nan)
    features['barthel_min']     = quarterly.get('barthel_min', np.nan)
    features['barthel_trend']   = quarterly.get('barthel_trend', 0)
    features['frase_latest']    = quarterly.get('frase_latest', np.nan)
    features['frase_max']       = quarterly.get('frase_max', np.nan)
    features['frailty_latest']  = quarterly.get('frailty_latest', np.nan)
    features['frailty_max']     = quarterly.get('frailty_max', np.nan)
    features['mts_latest']      = quarterly.get('mts_latest', np.nan)
    features['mts_trend']       = quarterly.get('mts_trend', 0)
    features['oral_latest']     = quarterly.get('oral_latest', np.nan)
    features['oral_trend']      = quarterly.get('oral_trend', 0)

    # NLP
    features['note_count_total']    = nlp.get('note_count_total', 0)
    features['note_concern_count']  = nlp.get('note_concern_count', 0)
    features['note_concern_density']= nlp.get('note_concern_density', 0)
    features['priority_note_count'] = nlp.get('priority_note_count', 0)
    features['night_note_count']    = nlp.get('night_note_count', 0)

    return features


def load_resident_folder(folder_path: str) -> dict:
    """
    Load all four spreadsheets from one resident folder and return
    a feature dict ready for prediction.
    """
    def find(pattern):
        matches = glob.glob(os.path.join(folder_path, pattern))
        return matches[0] if matches else None

    t1_data, monthly_data, quarterly_data = {}, {}, {}

    # T1
    t1_path = find('t1_*.xlsx')
    if t1_path:
        t1 = pd.read_excel(t1_path)
        if len(t1) > 0:
            row = t1.iloc[0]
            t1_data = {
                'age':                        row.get(COL_AGE, np.nan),
                'gender':                     row.get(COL_GENDER, np.nan),
                'incontinence':               yes_no_to_int(row.get(COL_INCONTINENCE, 'No')),
                'catheter':                   yes_no_to_int(row.get(COL_CATHETER, 'No')),
                'wound_history':              yes_no_to_int(row.get(COL_WOUND, 'No')),
                'pressure_ulcer_history':     yes_no_to_int(row.get(COL_PRESSURE_ULCER, 'No')),
                'falls_count':                row.get(COL_FALLS, 0),
                'infections_count':           row.get(COL_INFECTIONS, 0),
                'medical_history_complexity': count_medical_conditions(row.get(COL_MEDICAL_HISTORY, '')),
            }

    # Monthly
    monthly_path = find('monthly_*.xlsx')
    if monthly_path:
        m = pd.read_excel(monthly_path).sort_values('Date')
        if len(m) > 0:
            first_w = m[COL_WEIGHT].dropna().iloc[0] if m[COL_WEIGHT].notna().sum() >= 1 else None
            last_w  = m[COL_WEIGHT].dropna().iloc[-1] if m[COL_WEIGHT].notna().sum() >= 1 else None
            monthly_data = {
                'abbey_pain_latest': m[COL_ABBEY_PAIN].iloc[-1],
                'abbey_pain_max':    m[COL_ABBEY_PAIN].max(),
                'abbey_pain_trend':  m[COL_ABBEY_PAIN].iloc[-1] - m[COL_ABBEY_PAIN].iloc[0],
                'must_latest':       m[COL_MUST].iloc[-1],
                'must_max':          m[COL_MUST].max(),
                'weight_loss_kg':    round(last_w - first_w, 2) if first_w and last_w else 0.0,
                'weight_loss_pct':   round((last_w - first_w) / first_w * 100, 2) if first_w and last_w else 0.0,
            }

    # Quarterly
    quarterly_path = find('quarterly_*.xlsx')
    if quarterly_path:
        q = pd.read_excel(quarterly_path).sort_values('Date')
        if len(q) > 0:
            quarterly_data = {
                'barthel_latest':  q[COL_BARTHEL].iloc[-1],
                'barthel_min':     q[COL_BARTHEL].min(),
                'barthel_trend':   q[COL_BARTHEL].iloc[-1] - q[COL_BARTHEL].iloc[0],
                'frase_latest':    q[COL_FRASE].iloc[-1],
                'frase_max':       q[COL_FRASE].max(),
                'frailty_latest':  q[COL_FRAILTY].iloc[-1],
                'frailty_max':     q[COL_FRAILTY].max(),
                'mts_latest':      q[COL_MTS].iloc[-1],
                'mts_trend':       q[COL_MTS].iloc[-1] - q[COL_MTS].iloc[0],
                'oral_latest':     q[COL_ORAL].iloc[-1],
                'oral_trend':      q[COL_ORAL].iloc[-1] - q[COL_ORAL].iloc[0],
            }

    # Daily notes
    daily_path = find('dailyNurseNotes_*.xlsx')
    if daily_path:
        d = pd.read_excel(daily_path)
        nlp_data = extract_nlp_features_from_df(d)
    else:
        nlp_data = extract_nlp_features_from_df(None)

    return build_features_from_dicts(t1_data, monthly_data, quarterly_data, nlp_data)


# =============================================================================
# PREDICT — SINGLE RESIDENT
# =============================================================================

def predict_single(raw_data: dict) -> dict:
    """
    Predict PCNA risk for ONE resident.
    Called by the web app and can be called directly in Python.

    Args:
        raw_data: dict containing any combination of the PCNA features, e.g.:
            {
                # Intake fields
                'age': 82,
                'gender': 2,
                'incontinence': 1,
                'catheter': 0,
                'wound_history': 1,
                'pressure_ulcer_history': 0,
                'falls_count': 2,
                'infections_count': 1,
                'medical_history_complexity': 3,

                # Monthly assessment fields
                'abbey_pain_latest': 4,
                'abbey_pain_max': 6,
                'abbey_pain_trend': 2,
                'must_latest': 2,
                'must_max': 3,
                'weight_loss_kg': -5.0,
                'weight_loss_pct': -6.5,

                # Quarterly assessment fields
                'barthel_latest': 65,
                'barthel_min': 60,
                'barthel_trend': -15,
                'frase_latest': 8,
                'frase_max': 10,
                'frailty_latest': 6,
                'frailty_max': 7,
                'mts_latest': 5,
                'mts_trend': -2,
                'oral_latest': 38,
                'oral_trend': -5,

                # Nursing notes signals
                'note_count_total': 8,
                'note_concern_count': 12,
                'note_concern_density': 1.5,
                'priority_note_count': 2,
                'night_note_count': 3,
            }

        Alternatively, if passing raw file data via the web app, structure
        the dict with keys 't1', 'monthly', 'quarterly', 'nlp' (sub-dicts).

    Returns:
        dict with risk_score, alert_level, label, action, and feature summary
    """
    bundle = load_model()
    model = bundle['model']
    feature_columns = bundle['feature_columns']

    # Support structured sub-dict format from the web app
    if 't1' in raw_data or 'monthly' in raw_data or 'quarterly' in raw_data:
        features = build_features_from_dicts(
            raw_data.get('t1', {}),
            raw_data.get('monthly', {}),
            raw_data.get('quarterly', {}),
            raw_data.get('nlp', {}),
        )
    else:
        features = raw_data

    row = {col: features.get(col, 0) for col in feature_columns}
    X = pd.DataFrame([row])

    # Fill any remaining NaN with column medians (same as training)
    X = X.fillna(0)

    risk_score = float(model.predict_proba(X)[0][1])
    alert_level, label, action = get_alert_level(risk_score)

    return {
        'risk_score':    round(risk_score, 4),
        'risk_percent':  f'{risk_score * 100:.1f}%',
        'alert_level':   alert_level,
        'alert_label':   label,
        'action':        action,
        'model_auc':     round(bundle.get('auc_roc', 0), 3),
        'predicted_at':  datetime.now().isoformat(),
        'features_used': feature_columns,
    }


# =============================================================================
# PREDICT — BATCH (folder of residents)
# =============================================================================

def predict_batch_folder(data_root: str, threshold: float = 0.5, output_dir: str = 'outputs') -> pd.DataFrame:
    """
    Run predictions on all residents found in a folder tree.
    Each sub-folder should contain the standard PCNA xlsx files.

    Args:
        data_root:  Path to folder containing resident sub-folders
        threshold:  Risk score above which resident is flagged (default 0.5)
        output_dir: Where to save result spreadsheets

    Returns:
        DataFrame with one row per resident, including risk scores
    """
    bundle = load_model()
    model = bundle['model']
    feature_columns = bundle['feature_columns']

    print(f"\n  Scanning for residents in: {data_root}")
    records = []

    for dirpath, dirnames, filenames in os.walk(data_root):
        xlsx_files = [f for f in filenames if f.endswith('.xlsx')]
        if not xlsx_files:
            continue

        resident_id = os.path.basename(dirpath)
        print(f"  → Loading: {resident_id}")

        try:
            features = load_resident_folder(dirpath)
            features['resident_id'] = resident_id
            records.append(features)
        except Exception as e:
            print(f"    [WARN] Could not load {resident_id}: {e}")

    if not records:
        print(f"\n  ERROR: No resident data found in {data_root}")
        print("  Ensure each resident folder contains t1_*.xlsx, monthly_*.xlsx, etc.")
        sys.exit(1)

    df = pd.DataFrame(records)
    print(f"\n  ✓ Loaded {len(df)} residents")

    # Align to model's expected features
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0
    X = df[feature_columns].fillna(0)

    probas = model.predict_proba(X)[:, 1]
    df['risk_score']   = np.round(probas, 4)
    df['risk_percent'] = (probas * 100).round(1).astype(str) + '%'
    df['alert_level']  = [get_alert_level(s)[0] for s in probas]
    df['alert_label']  = [get_alert_level(s)[1] for s in probas]
    df['action']       = [get_alert_level(s)[2] for s in probas]
    df['predicted_at'] = datetime.now().isoformat()

    # Sort by risk descending so highest risk appears first
    df = df.sort_values('risk_score', ascending=False).reset_index(drop=True)

    # Save outputs
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    full_path  = f'{output_dir}/predictions_{ts}.xlsx'
    alert_path = f'{output_dir}/high_risk_alerts_{ts}.xlsx'

    # Output columns — prediction results + key clinical features
    output_cols = ['resident_id', 'risk_score', 'risk_percent', 'alert_level', 'alert_label', 'action',
                   'age', 'frailty_latest', 'barthel_latest', 'barthel_trend',
                   'abbey_pain_latest', 'must_latest', 'weight_loss_kg',
                   'falls_count', 'frase_latest', 'note_concern_density',
                   'priority_note_count', 'predicted_at']
    output_cols = [c for c in output_cols if c in df.columns]

    df[output_cols].to_excel(full_path, index=False)
    high_risk = df[df['risk_score'] >= threshold]
    high_risk[output_cols].to_excel(alert_path, index=False)

    print(f"\n  ┌────────────────────────────────────────────────┐")
    print(f"  │         BATCH PREDICTION SUMMARY               │")
    print(f"  ├────────────────────────────────────────────────┤")
    print(f"  │  Total residents scored:  {len(df):>5}                │")
    print(f"  │  Flagged for PCNA (≥{threshold:.0%}):  {len(high_risk):>5}                │")
    print(f"  ├────────────────────────────────────────────────┤")
    for level in ['LOW', 'MEDIUM', 'HIGH', 'URGENT']:
        count = (df['alert_level'] == level).sum()
        print(f"  │  {level:<8}                   {count:>5}                │")
    print(f"  └────────────────────────────────────────────────┘")
    print(f"\n  Full results: {full_path}")
    print(f"  Alerts only:  {alert_path}")

    return df


# =============================================================================
# INTERACTIVE SINGLE-RESIDENT MODE
# =============================================================================

def interactive_single():
    """Prompt for all PCNA fields and return a prediction."""

    print("\nEnter resident data (press Enter to use defaults):\n")

    def ask(prompt, default, cast=float):
        val = input(f"  {prompt} [{default}]: ").strip()
        return cast(val) if val else default

    def ask_yn(prompt, default='No'):
        val = input(f"  {prompt} [Yes/No] [{default}]: ").strip()
        return 1 if val.strip().lower() in ('yes', 'y') else 0

    print("── Intake / Demographics ──────────────────────────")
    t1 = {
        'age':                        ask('Resident age (years)', 80, int),
        'gender':                     ask('Gender (1=Male, 2=Female, 3=Not specified)', 2, int),
        'incontinence':               ask_yn('Urine/Bowel Incontinence?'),
        'catheter':                   ask_yn('Urinary Catheter?'),
        'wound_history':              ask_yn('Wound in previous 6-9 months?'),
        'pressure_ulcer_history':     ask_yn('Pressure Ulcer in previous 6-9 months?'),
        'falls_count':                ask('Number of Falls in previous 6-9 months', 0, int),
        'infections_count':           ask('Number of Infections in previous 6-9 months', 0, int),
        'medical_history_complexity': ask('Number of medical conditions (e.g. 3 for COPD, CKD, Diabetes)', 1, int),
    }

    print("\n── Monthly Assessments ────────────────────────────")
    monthly = {
        'abbey_pain_latest': ask('Latest Abbey Pain Scale score', 0),
        'abbey_pain_max':    ask('Highest Abbey Pain Scale recorded', 0),
        'abbey_pain_trend':  ask('Abbey Pain trend (positive=worsening)', 0),
        'must_latest':       ask('Latest MUST score (0-6)', 0, int),
        'must_max':          ask('Highest MUST score recorded', 0, int),
        'weight_loss_kg':    ask('Weight change in kg (negative=loss)', 0.0),
        'weight_loss_pct':   ask('Weight change % (negative=loss)', 0.0),
    }

    print("\n── Quarterly Assessments ──────────────────────────")
    quarterly = {
        'barthel_latest':  ask('Latest Barthel Index (0-100)', 80, int),
        'barthel_min':     ask('Lowest Barthel Index recorded', 80, int),
        'barthel_trend':   ask('Barthel trend (negative=declining)', 0),
        'frase_latest':    ask('Latest FRASE fall risk score', 0, int),
        'frase_max':       ask('Highest FRASE score recorded', 0, int),
        'frailty_latest':  ask('Latest Clinical Frailty Scale (1-9)', 3, int),
        'frailty_max':     ask('Highest Frailty Scale recorded', 3, int),
        'mts_latest':      ask('Latest Mental Test Score (0-10)', 10, int),
        'mts_trend':       ask('Mental Test Score trend (negative=declining)', 0),
        'oral_latest':     ask('Latest Oral Cavity Assessment score', 48, int),
        'oral_trend':      ask('Oral Cavity trend (negative=worsening)', 0),
    }

    print("\n── Nursing Notes Signals ──────────────────────────")
    note_text = input("  Paste most recent nursing note (or press Enter to skip):\n  > ").strip()
    note_type = input("  Note type [Day note/Night note/Priority note]: ").strip() or 'Day note'
    if note_text:
        nlp = extract_nlp_features_from_text(note_text, note_type)
    else:
        nlp = {
            'note_count_total': ask('\n  Total number of nursing notes on file', 0, int),
            'note_concern_count': ask('Total concern keyword hits across all notes', 0, int),
            'note_concern_density': ask('Concern keywords per note (average)', 0.0),
            'priority_note_count': ask('Number of Priority notes', 0, int),
            'night_note_count': ask('Number of Night notes', 0, int),
        }

    result = predict_single({'t1': t1, 'monthly': monthly, 'quarterly': quarterly, 'nlp': nlp})

    print(f"\n  ┌────────────────────────────────────────────────┐")
    print(f"  │             PCNA PREDICTION RESULT             │")
    print(f"  ├────────────────────────────────────────────────┤")
    print(f"  │  PCNA Risk Score:  {result['risk_score']:.4f} ({result['risk_percent']})           │")
    print(f"  │  Alert Level:      {result['alert_level']:<34}│")
    print(f"  │  Status:           {result['alert_label']:<34}│")
    print(f"  ├────────────────────────────────────────────────┤")
    print(f"  │  ACTION: {result['action']:<42}│")
    print(f"  └────────────────────────────────────────────────┘")
    print(f"\n  Model AUC: {result['model_auc']}  |  Predicted at: {result['predicted_at']}")

    return result


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='PCNA Prediction — Palliative Care AI')
    parser.add_argument('--data',      type=str,   default=None,
                        help='Path to folder of resident data (batch mode)')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Risk threshold for flagging residents (default: 0.5)')
    parser.add_argument('--single',    action='store_true',
                        help='Manually enter a single resident for prediction')
    args = parser.parse_args()

    print("=" * 55)
    print("  PCNA PREDICTION — PALLIATIVE CARE AI")
    print("=" * 55)

    if args.single:
        interactive_single()
    elif args.data:
        predict_batch_folder(args.data, threshold=args.threshold)
    else:
        print("\nUsage:")
        print("  Batch (folder):  python predict.py --data ./residents_folder")
        print("  Single resident: python predict.py --single")
        print("  With threshold:  python predict.py --data ./folder --threshold 0.4")


if __name__ == '__main__':
    main()