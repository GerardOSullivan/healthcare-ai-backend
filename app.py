"""
=============================================================================
PALLIATIVE CARE AI — LOCAL PYTHON SERVER  (app.py)
=============================================================================
This server runs on a hospital PC/server. The Netlify React dashboard
connects to it over the local network. All patient data stays on-premise.

USAGE:
    python app.py                           # localhost:5000 only
    python app.py --host 0.0.0.0            # accessible on local network
    python app.py --port 8080               # custom port

NETLIFY SETUP:
    1. Deploy the React app to Netlify (see README)
    2. Run this server on the hospital machine:
         python app.py --host 0.0.0.0
    3. Open the Netlify URL in a browser on the hospital network
    4. Click "⚙ SERVER" → enter http://<hospital-pc-ip>:5000
    5. Done — nurses can now use the dashboard from any PC on the ward

ENDPOINTS:
    GET  /api/status                Model info and health check
    POST /api/predict/single        Single patient risk score
    POST /api/predict/batch         Batch file upload → predictions
    GET  /api/alerts/current        Latest high-risk patients (for dashboard)
    GET  /api/predictions/history   List of previous batch runs

GDPR NOTE:
    Patient data is processed locally and never sent to Netlify.
    The Netlify app only receives the visual interface files.
    Set --host 0.0.0.0 only on a network you trust (hospital LAN).
=============================================================================
"""

import argparse
import json
import os
import pickle
import sys
import tempfile
from datetime import datetime
from pathlib import Path

try:
    from flask import Flask, request, jsonify, send_from_directory
    from flask_cors import CORS
except ImportError:
    print("❌  Flask not installed. Run:  pip install flask flask-cors")
    sys.exit(1)

sys.path.insert(0, os.path.dirname(__file__))
from predict import predict_single, predict_batch, load_model

MODEL_PATH  = "model/trained_model.pkl"
OUTPUTS_DIR = "outputs"
CACHE_FILE  = "outputs/.latest_batch_cache.json"

os.makedirs(OUTPUTS_DIR, exist_ok=True)

app = Flask(__name__)

# Allow requests from Netlify (or any origin for local network use).
# Restrict to your Netlify URL in production:
#   CORS(app, origins=["https://your-app.netlify.app"])
CORS(app, origins="*")


# ─────────────────────────────────────────────────────────────────────────────
# HEALTH / STATUS
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/status")
def status():
    meta_path = "model/model_metadata.json"
    if not os.path.exists(MODEL_PATH):
        return jsonify({"status": "no_model",
                        "message": "Run: python train_model.py"}), 503
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    return jsonify({
        "status":      "ready",
        "trained_at":  meta.get("trained_at"),
        "auc_roc":     meta.get("auc_roc"),
        "cv_mean":     meta.get("cv_mean"),
        "features":    meta.get("feature_columns", []),
        "server_time": datetime.now().isoformat(),
    })


# ─────────────────────────────────────────────────────────────────────────────
# SINGLE PATIENT PREDICTION
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/predict/single", methods=["POST"])
def api_single():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "No JSON body provided"}), 400
    try:
        result = predict_single(data)
        return jsonify({"success": True, **result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# BATCH PREDICTION
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/predict/batch", methods=["POST"])
def api_batch():
    threshold = float(request.form.get("threshold", 0.5))

    if "file" in request.files:
        file = request.files["file"]
        suffix = ".csv" if file.filename.endswith(".csv") else ".xlsx"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            file.save(tmp.name)
            tmp_path = tmp.name
    else:
        data = request.get_json(silent=True)
        if data and isinstance(data, list):
            import pandas as pd
            df_in = pd.DataFrame(data)
            with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
                df_in.to_excel(tmp.name, index=False)
                tmp_path = tmp.name
        else:
            return jsonify({"error": "Provide a file or JSON array"}), 400

    try:
        df_result = predict_batch(tmp_path, threshold=threshold)
        os.unlink(tmp_path)

        high_risk = df_result[df_result["alert_level"].isin(["HIGH", "URGENT"])]

        # Pull the columns we want to return (handling missing columns gracefully)
        def safe_cols(df, cols):
            return df[[c for c in cols if c in df.columns]].to_dict(orient="records")

        patient_records = safe_cols(high_risk, [
            "patient_id", "risk_score", "alert_level", "alert_label",
            "news2_score", "action", "oxygen_saturation", "respiratory_rate"
        ])

        # Cache the full results for the live dashboard
        all_records = safe_cols(df_result, [
            "patient_id", "risk_score", "alert_level", "alert_label",
            "news2_score", "action", "oxygen_saturation", "respiratory_rate"
        ])
        with open(CACHE_FILE, "w") as f:
            json.dump({
                "patients":    all_records,
                "run_at":      datetime.now().isoformat(),
                "total":       len(df_result),
                "threshold":   threshold,
            }, f)

        summary = {
            "success":              True,
            "total_patients":       len(df_result),
            "high_risk_count":      len(high_risk),
            "threshold":            threshold,
            "alert_breakdown":      df_result["alert_level"].value_counts().to_dict(),
            "high_risk_patients":   patient_records,
        }
        return jsonify(summary)

    except Exception as e:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        return jsonify({"error": str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# LIVE DASHBOARD — current patient alerts
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/alerts/current")
def alerts_current():
    """Returns the cached results from the most recent batch run.
    The live dashboard polls this every minute."""
    if not os.path.exists(CACHE_FILE):
        return jsonify({
            "patients":  [],
            "run_at":    None,
            "message":   "No batch results yet. Run a batch prediction first.",
        })
    with open(CACHE_FILE) as f:
        cache = json.load(f)
    return jsonify(cache)


# ─────────────────────────────────────────────────────────────────────────────
# PREDICTION HISTORY
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/predictions/history")
def predictions_history():
    files = sorted(Path(OUTPUTS_DIR).glob("predictions_*.xlsx"), reverse=True)
    history = [
        {
            "filename": f.name,
            "created":  datetime.fromtimestamp(f.stat().st_mtime).isoformat(),
            "size_kb":  round(f.stat().st_size / 1024, 1),
        }
        for f in files[:20]
    ]
    return jsonify({"files": history})


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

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
