## Demo

Run locally or share via Radmin VPN / ngrok.

---

## Features

- Predicts survival probability using a trained ML model
- Interactive sliders and inputs via Streamlit UI
- Instant results with visual feedback
- Lightweight and easy to run locally

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core language |
| Streamlit | Web UI |
| scikit-learn | ML model |
| pandas / numpy | Data processing |

---

## Installation

```bash
git clone https://github.com/yourusername/zombie-survival-predictor.git
cd zombie-survival-predictor

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -r requirements.txt

streamlit run app.py
