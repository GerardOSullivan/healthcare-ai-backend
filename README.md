# 🏥 Palliative Care AI — Deterioration Prediction

A GDPR-compliant, locally-run machine learning system to predict patient deterioration 
risk in palliative care, 24 hours before it occurs.

---

## 📁 Folder Structure

```
palliative_care_ai/
│
├── train_model.py        ← STEP 1: Train the model (run this first)
├── predict.py            ← STEP 2: Make predictions (batch or single patient)
├── app.py                ← STEP 3: Start the local web dashboard
│
├── model/
│   ├── trained_model.pkl     (created after training — the AI model)
│   └── model_metadata.json   (model stats — AUC, trained date, features)
│
├── data/
│   └── (put your Excel data files here)
│
├── outputs/
│   ├── model_performance_report.png    (auto-generated after training)
│   ├── predictions_TIMESTAMP.xlsx      (batch prediction results)
│   └── high_risk_alerts_TIMESTAMP.xlsx (only high-risk patients)
│
├── logs/                 (prediction logs for audit trail)
│
└── web/
    └── App.jsx           ← React web dashboard source
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install scikit-learn pandas numpy matplotlib seaborn openpyxl flask flask-cors
```

### 2. Train the model

```bash
# Using dummy data (to test everything works)
python train_model.py

# Using your real Excel data
python train_model.py --data data/palliative_sample_data_format.xlsx
```

This creates `model/trained_model.pkl` and `outputs/model_performance_report.png`

### 3. Make predictions

**Batch mode** (all patients from an Excel file — use this for the cron job):
```bash
python predict.py --data data/patients.xlsx

# With a more sensitive threshold (flag patients above 40% risk instead of 50%)
python predict.py --data data/patients.xlsx --threshold 0.4
```

**Single patient** (interactive CLI — useful for testing):
```bash
python predict.py --single
```

### 4. Start the web dashboard

```bash
pip install flask flask-cors
python app.py
# Open http://localhost:5000 in your browser
```

---

## 🌐 Web Dashboard

The web dashboard has three sections:

| Tab | Purpose |
|-----|---------|
| **Single Patient** | Enter vitals manually and get an instant risk score. Has presets for stable/medium/high risk patients. |
| **Batch Predict** | Upload an Excel/CSV file of multiple patients. Shows a breakdown by risk level and lists all high-risk patients. |
| **Model Status** | Shows model AUC score, training date, and all available CLI commands. |

---

## 📊 How to Use the Excel Data Format

Your Excel file should have these columns (column names must match exactly):

| Column | Type | Example | Description |
|--------|------|---------|-------------|
| `patient_id` | number/text | 1042 | Unique patient identifier |
| `age` | number | 74 | Patient age in years |
| `heart_rate` | number | 82 | Beats per minute |
| `systolic_bp` | number | 118 | Systolic blood pressure mmHg |
| `oxygen_saturation` | number | 95.5 | O2 sat percentage |
| `temperature_c` | number | 37.2 | Body temperature Celsius |
| `respiratory_rate` | number | 18 | Breaths per minute |
| `pain_score` | number | 4 | Patient-reported 0-10 |
| `consciousness_level` | text | Alert | Alert / Confused / Drowsy / Unresponsive |
| `mobility_score` | number | 2 | 1=Mobile, 2=Limited, 3=Bedbound |
| `hour_of_day` | number | 14 | Hour reading was taken (0-23) |
| `days_in_hospital` | number | 8 | Days since admission |
| `prior_episodes` | number | 1 | Previous deterioration events this stay |
| `medications_count` | number | 6 | Number of active medications |
| `days_since_last_episode` | number | 12 | Days since last deterioration |
| `deteriorated_within_24h` | 0 or 1 | 1 | **TARGET**: Did they deteriorate? (TRAINING ONLY) |

**Note:** The `deteriorated_within_24h` column is only needed when training. 
For predictions on new data, leave it out.

---

## ⏰ Setting Up Hourly Predictions (Cron Job)

On Linux/Mac, add to crontab (`crontab -e`):

```bash
# Run predictions every hour, save results automatically
0 * * * * cd /path/to/palliative_care_ai && python predict.py --data data/live_export.xlsx --threshold 0.45
```

On Windows, use Task Scheduler to run:
```
python C:\path\to\palliative_care_ai\predict.py --data data\live_export.xlsx
```

**The workflow:**
1. Your hospital system exports patient data to `data/live_export.xlsx` (or your IT team automates this)
2. The cron job runs predict.py every hour
3. Results are saved to `outputs/predictions_TIMESTAMP.xlsx`
4. High-risk patients are in `outputs/high_risk_alerts_TIMESTAMP.xlsx`
5. Nurses check the alerts file at the start of each shift

---

## 🔒 GDPR Compliance

- **All processing is local** — no data ever leaves the machine
- The web server only listens on `localhost` (127.0.0.1) by default
- The trained model file (`trained_model.pkl`) contains **no patient data** — only learned statistical patterns
- Prediction logs are stored locally in `outputs/`
- To restrict access further, run the server with a firewall rule blocking port 5000

---

## 📈 Understanding the Model

### What the model predicts
**"Will this patient have a deterioration event within the next 24 hours?"**  
Output: a risk score from 0 (very safe) to 1 (very high risk)

### Risk levels
| Level | Score | Action |
|-------|-------|--------|
| LOW | 0–35% | Routine monitoring |
| MEDIUM | 35–55% | Increase check-in frequency |
| HIGH | 55–70% | Nurse assessment within 1 hour |
| URGENT | 70–100% | Immediate clinical review |

### How the model works
The model is a **Voting Ensemble** of three algorithms:
1. **Random Forest** — 400 decision trees, good with complex non-linear patterns
2. **Gradient Boosting** — builds trees sequentially, high accuracy
3. **Logistic Regression** — linear baseline, adds stability

Each model votes on the risk score; the final output is a weighted average.

### Feature engineering (what boosts accuracy beyond raw vitals)
The model automatically creates these additional signals from raw vitals:
- **Rolling averages** — what was the trend over the last 3 readings?
- **Rate of change** — is O2 saturation dropping fast?
- **NEWS2 score** — the validated NHS Early Warning Score
- **Vitals instability** — how much are vitals jumping around?
- **Night-time flag** — is this a 3am reading? (higher risk)

### AUC-ROC interpretation
| AUC | Interpretation |
|-----|---------------|
| 0.5 | Random guessing (useless) |
| 0.65 | Some predictive ability |
| 0.75 | Reasonable for clinical use |
| 0.85+ | Good — suitable for clinical support tool |
| 0.95+ | Excellent (with good quality real data) |

---

## 🔄 When to Retrain

Retrain the model when:
- You have 3+ months of new outcome data
- The hospital's patient population changes significantly  
- Model AUC on new data drops more than 5 points
- New clinical variables become available

To retrain:
```bash
python train_model.py --data data/updated_full_dataset.xlsx
```

---

## 🏥 Architectural Tiers — How Data Gets to the Model

| Tier | Description | Effort |
|------|-------------|--------|
| **Tier 1 (now)** | Nurse enters readings into web dashboard manually | Zero IT needed |
| **Tier 2** | Hospital system exports CSV/Excel on a schedule; cron job runs predictions | Low effort |
| **Tier 3** | Direct integration with EMR/bedside monitors via HL7 or API | Requires IT/informatics team |

Start with Tier 1 for the POC, move to Tier 2 once the model is validated.

---

## ❓ Troubleshooting

**"No trained model found"**  
→ Run `python train_model.py` first

**"Cannot reach server"**  
→ Start the server with `python app.py` and check http://localhost:5000/api/status

**Flask not installed**  
→ `pip install flask flask-cors`

**Excel file not loading**  
→ Make sure column names match exactly (case-sensitive). Check the format table above.
