"""
=============================================================================
PALLIATIVE CARE AI — PREDICTION SCRIPT
=============================================================================
Run predictions on new, unseen patient data using the trained model.

TWO MODES:

  MODE 1 — BATCH (process many patients at once, e.g. hourly cron job):
    python predict.py --data new_patients.xlsx
    python predict.py --data new_patients.xlsx --threshold 0.4

  MODE 2 — SINGLE PATIENT (one patient, via command line):
    python predict.py --single

  MODE 3 — CALLED FROM THE WEB APP:
    The app.py server calls predict_single() and predict_batch() directly.

OUTPUTS:
    Batch mode saves:
      outputs/predictions_TIMESTAMP.xlsx  — full results with risk scores
      outputs/high_risk_alerts_TIMESTAMP.xlsx — only high risk patients

GDPR NOTE:
    All processing is local. No data leaves this machine.
=============================================================================
"""

import argparse
import json
import os
import pickle
import sys
from datetime import datetime

import numpy as np
import pandas as pd

MODEL_PATH = 'model/trained_model.pkl'

CONSCIOUSNESS_MAP = {
    'alert': 0, 'Alert': 0,
    'confused': 1, 'Confused': 1,
    'drowsy': 2, 'Drowsy': 2,
    'unresponsive': 3, 'Unresponsive': 3
}

ALERT_LEVELS = [
    (0.00, 0.35, 'LOW',    '✅ Stable',          'Routine monitoring. No action needed.'),
    (0.35, 0.55, 'MEDIUM', '⚠️  Watch Closely',   'Increase check-in frequency. Review vitals trend.'),
    (0.55, 0.70, 'HIGH',   '🚨 High Risk',        'Request nurse assessment within 1 hour.'),
    (0.70, 1.01, 'URGENT', '🔴 URGENT',           'Immediate clinical review required.'),
]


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
    return 'URGENT', '🔴 URGENT', 'Immediate clinical review required.'


def engineer_single_patient_features(raw_data: dict, feature_columns: list) -> pd.DataFrame:
    """
    Prepares a single patient reading for prediction.
    For single readings (no history), rolling features default to the current value.
    """
    # Encode consciousness
    con_raw = raw_data.get('consciousness_level', 'Alert')
    raw_data['consciousness_encoded'] = CONSCIOUSNESS_MAP.get(con_raw, 0)

    # NEWS2 score
    rr   = raw_data.get('respiratory_rate', 16)
    o2   = raw_data.get('oxygen_saturation', 97)
    sbp  = raw_data.get('systolic_bp', 120)
    hr   = raw_data.get('heart_rate', 75)
    temp = raw_data.get('temperature_c', 37.0)
    con  = raw_data['consciousness_encoded']

    def n_rr(v):
        return 3 if v<=8 else (1 if v<=11 else (0 if v<=20 else (2 if v<=24 else 3)))
    def n_o2(v):
        return 3 if v<=91 else (2 if v<=93 else (1 if v<=95 else 0))
    def n_sbp(v):
        return 3 if v<=90 else (2 if v<=100 else (1 if v<=110 else (0 if v<=219 else 3)))
    def n_hr(v):
        return 3 if v<=40 else (1 if v<=50 else (0 if v<=90 else (1 if v<=110 else (2 if v<=130 else 3))))
    def n_temp(v):
        return 3 if v<=35.0 else (1 if v<=36.0 else (0 if v<=38.0 else (1 if v<=39.0 else 2)))

    raw_data['news2_score'] = n_rr(rr) + n_o2(o2) + n_sbp(sbp) + n_hr(hr) + n_temp(temp) + (3 if con>=2 else (1 if con==1 else 0))
    raw_data['is_night']    = 1 if 0 <= raw_data.get('hour_of_day', 12) <= 6 else 0

    # For single reading, rolling/trend features = current values (no history)
    raw_data.setdefault('hr_rolling_mean', hr)
    raw_data.setdefault('o2_rolling_mean', o2)
    raw_data.setdefault('rr_rolling_mean', rr)
    raw_data.setdefault('hr_trend', 0.0)
    raw_data.setdefault('o2_trend', 0.0)
    raw_data.setdefault('rr_trend', 0.0)
    raw_data.setdefault('vitals_instability', 0.0)

    row = {col: raw_data.get(col, 0) for col in feature_columns}
    return pd.DataFrame([row])


def predict_single(raw_data: dict) -> dict:
    """
    Predict risk for ONE patient reading.
    Called by the web app and can be called directly in Python.

    Args:
        raw_data: dict with patient vitals, e.g.:
            {
                'age': 75,
                'heart_rate': 92,
                'oxygen_saturation': 93,
                'respiratory_rate': 22,
                'systolic_bp': 105,
                'temperature_c': 37.9,
                'pain_score': 6,
                'consciousness_level': 'Confused',
                'mobility_score': 2,
                'hour_of_day': 3,
                'days_in_hospital': 12,
                'prior_episodes': 2,
                'medications_count': 8,
                'days_since_last_episode': 3
            }

    Returns:
        dict with risk_score, alert_level, label, action, news2_score
    """
    bundle = load_model()
    model = bundle['model']
    feature_columns = bundle['feature_columns']

    X = engineer_single_patient_features(raw_data, feature_columns)
    risk_score = float(model.predict_proba(X)[0][1])
    alert_level, label, action = get_alert_level(risk_score)

    news2 = int(X['news2_score'].values[0]) if 'news2_score' in X.columns else None
    news2_risk = 'Low' if news2 < 3 else ('Medium' if news2 < 5 else 'High')

    return {
        'risk_score':        round(risk_score, 4),
        'risk_percent':      f'{risk_score*100:.1f}%',
        'alert_level':       alert_level,
        'alert_label':       label,
        'action':            action,
        'news2_score':       news2,
        'news2_risk':        news2_risk,
        'model_auc':         round(bundle.get('auc_roc', 0), 3),
        'predicted_at':      datetime.now().isoformat(),
    }


def predict_batch(data_path: str, threshold: float = 0.5, output_dir: str = 'outputs') -> pd.DataFrame:
    """
    Run predictions on a batch of patients from an Excel or CSV file.
    This is what you'd call from a cron job every hour.

    Args:
        data_path:  Path to .xlsx or .csv file
        threshold:  Risk score above which patient is flagged (default 0.5)
        output_dir: Where to save results

    Returns:
        DataFrame with predictions appended
    """
    bundle = load_model()
    model = bundle['model']
    feature_columns = bundle['feature_columns']

    print(f"\n  Loading: {data_path}")
    if data_path.endswith('.csv'):
        df = pd.read_csv(data_path)
    else:
        df = pd.read_excel(data_path)
    print(f"  ✓ Loaded {len(df):,} patient readings")

    # Encode consciousness
    if 'consciousness_level' in df.columns:
        df['consciousness_encoded'] = df['consciousness_level'].map(CONSCIOUSNESS_MAP).fillna(0).astype(int)

    # Compute NEWS2 and engineered features
    def calc_news2(row):
        rr = row.get('respiratory_rate', 16)
        o2 = row.get('oxygen_saturation', 97)
        sbp = row.get('systolic_bp', 120)
        hr = row.get('heart_rate', 75)
        temp = row.get('temperature_c', 37.0)
        con = row.get('consciousness_encoded', 0)
        def n_rr(v): return 3 if v<=8 else (1 if v<=11 else (0 if v<=20 else (2 if v<=24 else 3)))
        def n_o2(v): return 3 if v<=91 else (2 if v<=93 else (1 if v<=95 else 0))
        def n_sbp(v): return 3 if v<=90 else (2 if v<=100 else (1 if v<=110 else (0 if v<=219 else 3)))
        def n_hr(v): return 3 if v<=40 else (1 if v<=50 else (0 if v<=90 else (1 if v<=110 else (2 if v<=130 else 3))))
        def n_temp(v): return 3 if v<=35.0 else (1 if v<=36.0 else (0 if v<=38.0 else (1 if v<=39.0 else 2)))
        return n_rr(rr)+n_o2(o2)+n_sbp(sbp)+n_hr(hr)+n_temp(temp)+(3 if con>=2 else (1 if con==1 else 0))

    df['news2_score']       = df.apply(calc_news2, axis=1)
    df['is_night']          = df['hour_of_day'].apply(lambda h: 1 if 0<=h<=6 else 0) if 'hour_of_day' in df.columns else 0
    df['hr_rolling_mean']   = df.get('heart_rate', 75)
    df['o2_rolling_mean']   = df.get('oxygen_saturation', 97)
    df['rr_rolling_mean']   = df.get('respiratory_rate', 16)
    df['hr_trend']          = 0.0
    df['o2_trend']          = 0.0
    df['rr_trend']          = 0.0
    df['vitals_instability']= 0.0

    # Fill missing columns with zeros
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0

    X = df[feature_columns]
    probas = model.predict_proba(X)[:, 1]

    df['risk_score']    = np.round(probas, 4)
    df['risk_percent']  = (probas * 100).round(1).astype(str) + '%'
    df['alert_level']   = [get_alert_level(s)[0] for s in probas]
    df['alert_label']   = [get_alert_level(s)[1] for s in probas]
    df['action']        = [get_alert_level(s)[2] for s in probas]
    df['predicted_at']  = datetime.now().isoformat()

    # Save full results
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    full_path  = f'{output_dir}/predictions_{ts}.xlsx'
    alert_path = f'{output_dir}/high_risk_alerts_{ts}.xlsx'

    df.to_excel(full_path, index=False)
    high_risk = df[df['risk_score'] >= threshold]
    high_risk.to_excel(alert_path, index=False)

    print(f"\n  ┌────────────────────────────────────────┐")
    print(f"  │         BATCH PREDICTION SUMMARY       │")
    print(f"  ├────────────────────────────────────────┤")
    print(f"  │  Total patients scored:  {len(df):>6,}        │")
    print(f"  │  High risk (≥{threshold:.0%}):      {len(high_risk):>6,}        │")
    print(f"  │  Threshold used:         {threshold:.0%}          │")
    print(f"  ├────────────────────────────────────────┤")
    for level in ['LOW','MEDIUM','HIGH','URGENT']:
        count = (df['alert_level']==level).sum()
        print(f"  │  {level:<8}                {count:>6,}        │")
    print(f"  └────────────────────────────────────────┘")
    print(f"\n  Saved: {full_path}")
    print(f"  Alerts: {alert_path}")

    return df


def main():
    parser = argparse.ArgumentParser(description='Palliative Care AI — Predictions')
    parser.add_argument('--data',      type=str,   default=None,  help='Excel/CSV file with patient readings')
    parser.add_argument('--threshold', type=float, default=0.5,   help='Risk threshold for flagging (default: 0.5)')
    parser.add_argument('--single',    action='store_true',        help='Enter a single patient manually')
    args = parser.parse_args()

    print("=" * 55)
    print("  PALLIATIVE CARE AI — PREDICTION")
    print("=" * 55)

    if args.single:
        # Interactive single-patient mode
        print("\nEnter patient vitals (press Enter to use defaults):\n")
        def ask(prompt, default, cast=float):
            val = input(f"  {prompt} [{default}]: ").strip()
            return cast(val) if val else default

        raw = {
            'age':                     ask('Age', 75, int),
            'heart_rate':              ask('Heart rate (bpm)', 80),
            'systolic_bp':             ask('Systolic BP (mmHg)', 120),
            'oxygen_saturation':       ask('Oxygen saturation (%)', 96),
            'temperature_c':           ask('Temperature (°C)', 37.0),
            'respiratory_rate':        ask('Respiratory rate (breaths/min)', 16),
            'pain_score':              ask('Pain score (0-10)', 3),
            'consciousness_level':     input("  Consciousness [Alert/Confused/Drowsy/Unresponsive] [Alert]: ").strip() or 'Alert',
            'mobility_score':          ask('Mobility (1=mobile, 2=limited, 3=bedbound)', 1, int),
            'hour_of_day':             ask('Hour of day (0-23)', 12, int),
            'days_in_hospital':        ask('Days in hospital', 5, int),
            'prior_episodes':          ask('Prior deterioration episodes', 0, int),
            'medications_count':       ask('Number of medications', 5, int),
            'days_since_last_episode': ask('Days since last episode', 30),
        }

        result = predict_single(raw)
        print(f"\n  ┌────────────────────────────────────────┐")
        print(f"  │           PREDICTION RESULT            │")
        print(f"  ├────────────────────────────────────────┤")
        print(f"  │  Risk Score:    {result['risk_score']:.4f} ({result['risk_percent']})        │")
        print(f"  │  Alert Level:   {result['alert_level']:<32}│")
        print(f"  │  Status:        {result['alert_label']:<32}│")
        print(f"  │  NEWS2 Score:   {result['news2_score']} ({result['news2_risk']} clinical risk)     │")
        print(f"  ├────────────────────────────────────────┤")
        print(f"  │  ACTION: {result['action']:<40}│")
        print(f"  └────────────────────────────────────────┘")

    elif args.data:
        predict_batch(args.data, threshold=args.threshold)

    else:
        print("\nUsage:")
        print("  Batch mode:   python predict.py --data patients.xlsx")
        print("  Single mode:  python predict.py --single")
        print("  With threshold: python predict.py --data patients.xlsx --threshold 0.4")


if __name__ == '__main__':
    main()
