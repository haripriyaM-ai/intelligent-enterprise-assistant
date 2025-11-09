# Intelligent Enterprise Assistant (Single-file Streamlit App)

A demo chatbot for HR/IT/Events + document processing with 2FA, profanity filter, and fast responses (<5s).
- Single-file code: `app.py`
- Upload a PDF (8–10 pages), get summary + keywords
- 2FA via email OTP (SMTP optional; console fallback)
- Logs saved to `chat_logs.csv`

## Quick Start
```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py

