"""
=============================================================================
PALLIATIVE CARE NEEDS ASSESSMENT (PCNA) — LOCAL FLASK SERVER  (app.py)
=============================================================================
This server runs on the care home PC/server. The React dashboard connects
to it over the local network. All resident data stays on-premise.

USAGE:
    python app.py                           # localhost:5000 only
    python app.py --host 0.0.0.0            # accessible on local network
    python app.py --port 8080               # custom port

ENDPOINTS:
    GET  /api/status                    Model info and health check
    POST /api/predict/single            Single resident risk score (JSON body)
    POST /api/predict/folder            Point at a resident data folder → predictions
    POST /api/predict/upload            Upload individual xlsx files for one resident
    GET  /api/alerts/current            Latest high-risk residents (for live dashboard)
    GET  /api/predictions/history       List of previous batch runs

RESIDENT DATA FORMAT (for /api/predict/single):
    Send a JSON body with any of these keys:

    {
        "age": 82, "gender": 2, "incontinence": 1, "catheter": 0,
        "wound_history": 1, "pressure_ulcer_history": 0,
        "falls_count": 2, "infections_count": 1,
        "medical_history_complexity": 3,

        "abbey_pain_latest": 4, "abbey_pain_max": 6, "abbey_pain_trend": 2,
        "must_latest": 2, "must_max": 3,
        "weight_loss_kg": -5.0, "weight_loss_pct": -6.5,

        "barthel_latest": 65, "barthel_min": 60, "barthel_trend": -15,
        "frase_latest": 8, "frase_max": 10,
        "frailty_latest": 6, "frailty_max": 7,
        "mts_latest": 5, "mts_trend": -2,
        "oral_latest": 38, "oral_trend": -5,

        "note_count_total": 8, "note_concern_count": 12,
        "note_concern_density": 1.5,
        "priority_note_count": 2, "night_note_count": 3
    }

    OR send structured sub-dicts (mirroring the xlsx files):
    {
        "t1":       { "age": 82, "gender": 2, ... },
        "monthly":  { "abbey_pain_latest": 4, ... },
        "quarterly":{ "barthel_latest": 65, ... },
        "nlp":      { "note_concern_density": 1.5, ... }
    }

GDPR NOTE:
    Patient data is processed locally and never sent externally.
    Set --host 0.0.0.0 only on a network you trust (care home LAN).
=============================================================================
"""

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

try:
    from flask import Flask, request, jsonify
    from flask_cors import CORS
except ImportError:
    print("❌  Flask not installed. Run:  pip install flask flask-cors")
    sys.exit(1)

sys.path.insert(0, os.path.dirname(__file__))
from predict import predict_single, predict_batch_folder, load_resident_folder, load_model

MODEL_PATH  = 'model/trained_model.pkl'
OUTPUTS_DIR = 'outputs'
CACHE_FILE  = 'outputs/.latest_batch_cache.json'

os.makedirs(OUTPUTS_DIR, exist_ok=True)

app = Flask(__name__)

# Allow requests from any origin (for local network use).
# In production restrict to your frontend URL:
#   CORS(app, origins=["https://your-app.netlify.app"])
CORS(app, origins='*')


# =============================================================================
# HEALTH / STATUS
# =============================================================================

@app.route('/api/status')
def status():
    meta_path = 'model/model_metadata.json'
    if not os.path.exists(MODEL_PATH):
        return jsonify({
            'status':  'no_model',
            'message': 'No trained model found. Run: python train_model.py'
        }), 503

    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)

    return jsonify({
        'status':           'ready',
        'trained_at':       meta.get('trained_at'),
        'auc_roc':          meta.get('auc_roc'),
        'cv_mean':          meta.get('cv_mean'),
        'cv_std':           meta.get('cv_std'),
        'feature_count':    len(meta.get('feature_columns', [])),
        'features':         meta.get('feature_columns', []),
        'target':           meta.get('target_column'),
        'server_time':      datetime.now().isoformat(),
    })


# =============================================================================
# SINGLE RESIDENT PREDICTION
# =============================================================================

@app.route('/api/predict/single', methods=['POST'])
def api_single():
    """
    Accept either:
      (a) Flat JSON dict of feature values
      (b) Structured dict with keys 't1', 'monthly', 'quarterly', 'nlp'

    Returns risk score, alert level, and recommended action.
    """
    data = request.get_json(silent=True)
    if not data:
        return jsonify({'error': 'No JSON body provided'}), 400

    try:
        result = predict_single(data)
        return jsonify({'success': True, **result})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# =============================================================================
# BATCH — POINT AT A FOLDER OF RESIDENTS
# =============================================================================

@app.route('/api/predict/folder', methods=['POST'])
def api_batch_folder():
    """
    Body: { "folder_path": "/path/to/residents", "threshold": 0.5 }

    Walks the folder, loads all resident xlsx data, and returns predictions
    for every resident found. Also saves results to outputs/.
    """
    data = request.get_json(silent=True) or {}
    folder_path = data.get('folder_path')
    threshold   = float(data.get('threshold', 0.5))

    if not folder_path:
        return jsonify({'error': 'folder_path is required'}), 400
    if not os.path.isdir(folder_path):
        return jsonify({'error': f'Folder not found: {folder_path}'}), 400

    try:
        df = predict_batch_folder(folder_path, threshold=threshold, output_dir=OUTPUTS_DIR)
        high_risk = df[df['risk_score'] >= threshold]

        # Build the response payload
        all_records   = _df_to_records(df)
        alert_records = _df_to_records(high_risk)

        # Cache for the live dashboard
        _write_cache(all_records, threshold, len(df))

        return jsonify({
            'success':            True,
            'total_residents':    len(df),
            'flagged_for_pcna':   len(high_risk),
            'threshold':          threshold,
            'alert_breakdown':    df['alert_level'].value_counts().to_dict(),
            'high_risk_residents': alert_records,
            'all_residents':      all_records,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# =============================================================================
# BATCH — UPLOAD INDIVIDUAL FILES FOR ONE RESIDENT
# =============================================================================

@app.route('/api/predict/upload', methods=['POST'])
def api_upload():
    """
    Upload the four xlsx files for a single resident via multipart form-data.
    File fields:  t1, monthly, quarterly, daily_notes (all optional)
    Form field:   resident_id (optional label)

    Returns the PCNA risk prediction for that resident.
    """
    resident_id = request.form.get('resident_id', 'Unknown')

    # Save uploaded files to a temp folder
    tmp_dir = tempfile.mkdtemp()
    file_map = {
        't1':           f't1_{resident_id}.xlsx',
        'monthly':      f'monthly_{resident_id}.xlsx',
        'quarterly':    f'quarterly_{resident_id}.xlsx',
        'daily_notes':  f'dailyNurseNotes_{resident_id}.xlsx',
    }

    saved_any = False
    for field, filename in file_map.items():
        if field in request.files:
            f = request.files[field]
            save_path = os.path.join(tmp_dir, filename)
            f.save(save_path)
            saved_any = True

    if not saved_any:
        return jsonify({'error': 'No files uploaded. Send at least one xlsx file.'}), 400

    try:
        features = load_resident_folder(tmp_dir)
        features['resident_id'] = resident_id
        result = predict_single(features)
        result['resident_id'] = resident_id
        return jsonify({'success': True, **result})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        # Clean up temp files
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)


# =============================================================================
# LIVE DASHBOARD — current resident alerts
# =============================================================================

@app.route('/api/alerts/current')
def alerts_current():
    """
    Returns the cached results from the most recent batch run.
    The live dashboard polls this endpoint periodically.
    """
    if not os.path.exists(CACHE_FILE):
        return jsonify({
            'residents': [],
            'run_at':    None,
            'message':   'No batch results yet. Run a batch prediction first.',
        })
    with open(CACHE_FILE) as f:
        cache = json.load(f)
    return jsonify(cache)


# =============================================================================
# PREDICTION HISTORY
# =============================================================================

@app.route('/api/predictions/history')
def predictions_history():
    """Returns a list of previous batch result files in the outputs folder."""
    files = sorted(Path(OUTPUTS_DIR).glob('predictions_*.xlsx'), reverse=True)
    history = [
        {
            'filename': f.name,
            'created':  datetime.fromtimestamp(f.stat().st_mtime).isoformat(),
            'size_kb':  round(f.stat().st_size / 1024, 1),
        }
        for f in files[:20]
    ]
    return jsonify({'files': history})


# =============================================================================
# HELPERS
# =============================================================================

def _df_to_records(df):
    """Convert prediction DataFrame to a clean list of dicts for the API response."""
    output_cols = [
        'resident_id', 'risk_score', 'risk_percent', 'alert_level', 'alert_label', 'action',
        'age', 'frailty_latest', 'barthel_latest', 'barthel_trend',
        'abbey_pain_latest', 'must_latest', 'weight_loss_kg',
        'falls_count', 'frase_latest', 'note_concern_density',
        'priority_note_count', 'predicted_at'
    ]
    cols = [c for c in output_cols if c in df.columns]
    return df[cols].to_dict(orient='records')


def _write_cache(all_records, threshold, total):
    """Write the latest batch results to the cache file for the live dashboard."""
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    with open(CACHE_FILE, 'w') as f:
        json.dump({
            'residents': all_records,
            'run_at':    datetime.now().isoformat(),
            'total':     total,
            'threshold': threshold,
        }, f)


# =============================================================================
# MAIN
# =============================================================================

def main():
    port=int(os.environ.get("PORT", 5000))
    host = os.environ.get("HOST", "0.0.0.0")
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1",
                        help="Host address. Use 0.0.0.0 for local network access.")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    print("=" * 60)
    print("  PALLIATIVE CARE AI — LOCAL SERVER")
    print("=" * 60)
    print(f"\n  URL:   http://{host}:{port}")
    print(f"  GDPR:  Data stays on this machine")

    print("\n  Press Ctrl+C to stop\n")
    app.run(host=host, port=port, debug=False)


if __name__ == "__main__":
    main()