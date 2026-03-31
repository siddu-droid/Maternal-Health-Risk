# 🧬 MaternAI — Maternal Health Risk Predictor

A futuristic, cyberpunk-themed **Streamlit** web application for predicting maternal health risk levels using machine learning.

## 🚀 Live Demo
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app-url.streamlit.app)

---

## 📸 Features

| Feature | Description |
|---|---|
| 📊 **Dataset Explorer** | Interactive EDA with donut charts, violin plots, correlation heatmaps |
| 🤖 **Model Performance** | Accuracy comparison across Logistic Regression, Decision Tree, Random Forest |
| 🔮 **Risk Predictor** | Live inference with probability bars — input vitals, get instant risk level |
| 📈 **Feature Analysis** | Feature importance, box plots, interactive scatter analysis |

---

## 🧠 Models Used

- **Logistic Regression** — Baseline (accuracy ~55–60%)
- **Decision Tree** — Best split (accuracy ~82%)
- **Random Forest** — Ensemble (accuracy ~88%+)

---

## 📁 Repository Structure

```
├── app.py                              # Main Streamlit application
├── requirements.txt                    # Python dependencies
├── Maternal_Health_Risk_Data_Set.csv  # Dataset (place in root)
└── README.md
```

---

## ⚙️ Running Locally

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/maternal-health-risk.git
cd maternal-health-risk

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

---

## ☁️ Deploying on Streamlit Community Cloud

1. Push this repo to **GitHub**
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app**
4. Select your GitHub repo → branch `main` → file `app.py`
5. Click **Deploy!** 🎉

> ⚠️ Make sure `Maternal_Health_Risk_Data_Set.csv` is in the root of the repo so Streamlit Cloud can find it.

---

## 📊 Dataset

**Maternal Health Risk Data Set** — IoT-based patient monitoring data from hospitals, community clinics, and rural areas.

| Feature | Description |
|---|---|
| Age | Patient age in years |
| SystolicBP | Systolic blood pressure (mmHg) |
| DiastolicBP | Diastolic blood pressure (mmHg) |
| BS | Blood sugar level (mmol/L) |
| BodyTemp | Body temperature (°F) |
| HeartRate | Heart rate (bpm) |
| RiskLevel | Target — `low risk`, `mid risk`, `high risk` |

---

## 🛠️ Tech Stack

- [Streamlit](https://streamlit.io) — Web app framework
- [scikit-learn](https://scikit-learn.org) — ML models
- [Plotly](https://plotly.com) — Interactive charts
- [Pandas](https://pandas.pydata.org) — Data manipulation

---

*Made with 🧬 and caffeine*
