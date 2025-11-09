# Intelligent Enterprise Assistant — AI-driven Organizational Chatbot

A demo chatbot for HR/IT/Events + document processing with 2FA, profanity filter, and fast responses (<5s).
- Single-file code: `app.py`
- Upload a PDF (8–10 pages), get summary + keywords
- 2FA via email OTP (SMTP optional; console fallback)
- Logs saved to `chat_logs.csv`

##  Aim
To develop an **AI-driven Intelligent Enterprise Assistant** chatbot using **Deep Learning** and **Natural Language Processing (NLP)** techniques that can understand and respond to employee queries related to **HR policies, IT support, and company events**.  
The chatbot also supports **document upload, summarization, keyword extraction, and 2-Factor Authentication (2FA)** for secure access.

---

##  Software Used
| Software / Tool | Purpose |
|------------------|----------|
| **Python 3.11+** | Core programming language |
| **Streamlit** | Web interface for chatbot |
| **scikit-learn** | TF-IDF vectorization and similarity search |
| **NumPy & Pandas** | Data handling and logs |
| **PyPDF2** | Document text extraction |
| **python-dotenv** | Manage environment variables for SMTP |
| **VS Code** | Code editor |
| **Git & GitHub** | Version control and submission platform |

---

##  Algorithm / Working Steps

1. **Start Program**  
   Load required NLP and web modules (Streamlit, TF-IDF, cosine similarity, etc.).

2. **Data Preparation**  
   Use sample HR, IT, and Event FAQs to build a text corpus.

3. **TF-IDF Vectorization**  
   Convert all text into numerical vectors and cache for fast retrieval.

4. **User Authentication (2FA)**  
   Generate and verify OTP (One-Time Password) via console or SMTP.

5. **Chatbot Response Generation**  
   On receiving a query, compute cosine similarity with all FAQs and return the most relevant answer within 5 seconds.

6. **Document Processing**  
   - Upload PDF  
   - Extract text using `PyPDF2`  
   - Summarize using sentence ranking (TF-IDF)  
   - Extract top keywords  

7. **Logging and Profanity Filter**  
   - All actions (OTP sent, query, document upload) logged to `chat_logs.csv`.  
   - Bad language masked using a system dictionary.

8. **End Program**  
   Display logs and allow CSV download.

---

##  Program
```python
from __future__ import annotations
import os
import re
import smtplib
import ssl
import time
import random
import string
from email.mime.text import MIMEText
from typing import List, Dict, Tuple

import streamlit as st
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from PyPDF2 import PdfReader
from dotenv import load_dotenv

# -----------------------------
# Config & Globals
# -----------------------------
load_dotenv()
st.set_page_config(page_title="Intelligent Enterprise Assistant", layout="wide")

# Bad language dictionary (extend as needed)
BAD_WORDS = {
    "idiot", "stupid", "dumb", "nonsense", "shut up", "bastard", "bloody", "crap",
    "hell", "damn"
}

# FAQ Corpus (public‑style sample content; replace/extend with real public samples in hackathon)
FAQS = [
    {
        "domain": "HR",
        "q": "What is the leave policy?",
        "a": "Employees accrue 1.5 days of paid leave per month. Unused leave can be carried forward up to 30 days.",
    },
    {
        "domain": "HR",
        "q": "How do I update my bank details?",
        "a": "Submit the Bank Details Update form on the HR portal and attach a canceled cheque. Changes reflect within 3 business days.",
    },
    {
        "domain": "IT",
        "q": "How to reset my email password?",
        "a": "Use the Self‑Service Password Reset portal. If locked out, contact the IT helpdesk at it‑help@example.org.",
    },
    {
        "domain": "IT",
        "q": "VPN not connecting—what should I do?",
        "a": "Verify internet connectivity, update the VPN client, and ensure MFA approval in your authenticator app.",
    },
    {
        "domain": "Events",
        "q": "When is the next town hall?",
        "a": "The quarterly town hall is scheduled for the first Friday of the new quarter at 4 PM in the auditorium.",
    },
    {
        "domain": "General",
        "q": "What are office working hours?",
        "a": "Regular hours are 9:00 AM to 5:30 PM, Monday to Friday. Flexible shift options are available with manager approval.",
    },
]

# Build TF‑IDF retriever (cached)
@st.cache_resource(show_spinner=False)
def build_vectorizer() -> Tuple[TfidfVectorizer, np.ndarray, List[Dict[str, str]]]:
    corpus = [f"[{f['domain']}] Q: {f['q']} A: {f['a']}" for f in FAQS]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    X = vectorizer.fit_transform(corpus)
    return vectorizer, X, FAQS

# Basic profanity masking

def mask_profanity(text: str) -> str:
    lowered = text.lower()
    masked = text
    for w in BAD_WORDS:
        if w in lowered:
            pattern = re.compile(re.escape(w), re.IGNORECASE)
            masked = pattern.sub(lambda m: m.group(0)[0] + "*" * (len(m.group(0)) - 1), masked)
    return masked

# Simple sentence splitter (no NLTK download needed)

def split_sentences(text: str) -> List[str]:
    # naive split on . ! ? while keeping order
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]

# Extractive summarizer using TF‑IDF scoring of sentences

def summarize_text(text: str, max_sentences: int = 5) -> str:
    sents = split_sentences(text)
    if not sents:
        return ""
    # For very short docs
    if len(sents) <= max_sentences:
        return " ".join(sents)
    vect = TfidfVectorizer(stop_words="english")
    try:
        X = vect.fit_transform(sents)
        scores = np.asarray(X.sum(axis=1)).ravel()
        top_idx = np.argsort(scores)[-max_sentences:]
        top_idx = sorted(top_idx)  # keep original order
        summary = " ".join([sents[i] for i in top_idx])
        return summary
    except Exception:
        return " ".join(sents[:max_sentences])

# Keyword extraction via TF‑IDF top features

def extract_keywords(text: str, top_k: int = 10) -> List[str]:
    vect = TfidfVectorizer(stop_words="english", max_features=2048)
    X = vect.fit_transform([text])
    # get top terms by idf (lower idf = common; we want high tfidf in this doc)
    feature_names = np.array(list(vect.vocabulary_.keys()))
    # But vocabulary_ is mapping term->index unsorted; compute tfidf weights
    tfidf = X.toarray()[0]
    # Build index mapping
    inv_vocab = {v: k for k, v in vect.vocabulary_.items()}
    terms = np.array([inv_vocab[i] for i in range(len(inv_vocab))])
    order = np.argsort(tfidf)[::-1]
    top = [terms[i] for i in order[:top_k]]
    return top

# PDF text extraction

def read_pdf(file) -> str:
    reader = PdfReader(file)
    pages = []
    for p in reader.pages:
        try:
            pages.append(p.extract_text() or "")
        except Exception:
            pages.append("")
    return "\n".join(pages)

# Simple email sender (SMTP) with fallback to console print

def send_otp_email(to_email: str, otp: str) -> bool:
    host = os.getenv("SMTP_HOST")
    port = int(os.getenv("SMTP_PORT") or "0")
    user = os.getenv("SMTP_USER")
    pwd = os.getenv("SMTP_PASS")

    msg = MIMEText(f"Your verification code is: {otp}\nIt expires in 5 minutes.")
    msg["Subject"] = "Your One‑Time Password (OTP)"
    msg["From"] = user or "no‑reply@example.com"
    msg["To"] = to_email

    if host and port and user and pwd:
        try:
            context = ssl.create_default_context()
            with smtplib.SMTP(host, port) as server:
                server.starttls(context=context)
                server.login(user, pwd)
                server.send_message(msg)
            return True
        except Exception as e:
            print("SMTP error:", e)
            # fallback to console
    # Fallback: print OTP (for demo)
    print(f"[DEMO] OTP for {to_email}: {otp}")
    return True

# OTP helpers

def generate_otp(n: int = 6) -> str:
    return "".join(random.choices(string.digits, k=n))

# Logging
LOG_PATH = "chat_logs.csv"

def log_event(email: str, event: str, detail: str = "") -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    row = {"timestamp": ts, "email": email, "event": event, "detail": detail}
    if os.path.exists(LOG_PATH):
        df = pd.read_csv(LOG_PATH)
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(LOG_PATH, index=False)

# -----------------------------
# Retrieval QA Engine
# -----------------------------
vectorizer, X, faq_rows = build_vectorizer()


def answer_query(user_query: str, domain_filter: str | None = None) -> Tuple[str, float, Dict[str, str]]:
    start = time.time()
    # Filter by domain if requested
    idxs = [i for i, f in enumerate(faq_rows) if (domain_filter in (None, "All") or f["domain"] == domain_filter)]
    if not idxs:
        idxs = list(range(len(faq_rows)))
    filtered_corpus = [f"[{faq_rows[i]['domain']}] Q: {faq_rows[i]['q']} A: {faq_rows[i]['a']}" for i in idxs]
    X_sub = vectorizer.transform(filtered_corpus)
    q_vec = vectorizer.transform([user_query])
    sims = cosine_similarity(q_vec, X_sub).ravel()
    best_local = int(np.argmax(sims))
    best_idx = idxs[best_local]
    best_row = faq_rows[best_idx]
    answer = best_row["a"]
    score = float(sims[best_local])
    latency = time.time() - start
    return answer, latency, best_row

# -----------------------------
# UI: 2FA + Chat + Doc Processing
# -----------------------------
if "auth_ok" not in st.session_state:
    st.session_state.auth_ok = False
if "email" not in st.session_state:
    st.session_state.email = ""
if "otp_info" not in st.session_state:
    st.session_state.otp_info = {"code": None, "expiry": 0}

with st.sidebar:
    st.title("🔐 2‑Factor Login")
    email = st.text_input("Work Email", placeholder="you@org.gov")
    col1, col2 = st.columns([1,1])
    with col1:
        if st.button("Send OTP"):
            if not email or "@" not in email:
                st.error("Enter a valid email")
            else:
                otp = generate_otp()
                st.session_state.otp_info["code"] = otp
                st.session_state.otp_info["expiry"] = time.time() + 300  # 5 min
                st.session_state.email = email
                ok = send_otp_email(email, otp)
                if ok:
                    st.success("OTP sent. Check your inbox (or console in demo).")
                    log_event(email, "otp_sent")
                else:
                    st.error("Failed to send OTP. Check SMTP settings.")
    with col2:
        otp_in = st.text_input("Enter OTP", type="password")
        if st.button("Verify OTP"):
            code = st.session_state.otp_info.get("code")
            exp = st.session_state.otp_info.get("expiry", 0)
            if code and time.time() < exp and otp_in == code:
                st.session_state.auth_ok = True
                st.success("Verified! You are logged in.")
                log_event(st.session_state.email, "otp_verified")
            else:
                st.error("Invalid or expired OTP.")

    st.markdown("---")
    if st.session_state.auth_ok:
        st.success(f"Logged in as: {st.session_state.email}")
        if st.button("Logout"):
            log_event(st.session_state.email, "logout")
            st.session_state.clear()
            st.experimental_rerun()

st.title("🏢 Intelligent Enterprise Assistant")
st.caption("HR • IT • Events • General | Document QA | 2FA | Profanity filter | <5s responses")

if not st.session_state.auth_ok:
    st.info("Please log in with 2FA from the left sidebar to continue.")
    st.stop()

# Main Tabs
chat_tab, doc_tab, admin_tab = st.tabs(["💬 Chat", "📄 Document Processing", "🛠️ Admin & Logs"]) 

with chat_tab:
    colA, colB = st.columns([2, 1])
    with colB:
        dom = st.selectbox("Domain filter (optional)", ["All", "HR", "IT", "Events", "General"], index=0)
        st.write("\n")
        st.markdown("**Bad‑language filter:** Enabled ✅")
        st.markdown("*Offensive words are masked in both queries and replies.*")

    with colA:
        user_q = st.text_input("Ask your question", placeholder="e.g., How do I reset my email password?")
        go = st.button("Get Answer", type="primary")
        if go and user_q.strip():
            clean_q = mask_profanity(user_q)
            ans, latency, src = answer_query(clean_q, None if dom == "All" else dom)
            ans = mask_profanity(ans)
            st.markdown(f"**Answer:** {ans}")
            st.caption(f"Source: [{src['domain']}] {src['q']}")
            st.caption(f"Latency: {latency*1000:.1f} ms (target < 5000 ms)")
            log_event(st.session_state.email, "chat_query", detail=f"{dom}|{clean_q}")

with doc_tab:
    st.subheader("Upload a PDF to summarize and extract keywords")
    up = st.file_uploader("Upload PDF (8–10 pages for demo)", type=["pdf"])
    max_sents = st.slider("Summary length (sentences)", 3, 10, 5)
    if up is not None:
        with st.spinner("Reading PDF..."):
            full_text = read_pdf(up)
        st.success("Document loaded.")
        st.write(f"Characters: {len(full_text):,}")
        if st.button("Summarize & Extract Keywords", type="primary"):
            t0 = time.time()
            summary = summarize_text(full_text, max_sentences=max_sents)
            keywords = extract_keywords(full_text, top_k=12)
            latency = time.time() - t0
            st.markdown("### Summary")
            st.write(summary)
            st.markdown("### Keywords")
            st.write(", ".join(keywords))
            with st.expander("Full extracted text"):
                st.text(full_text[:100000])  # avoid UI overload
            st.caption(f"Doc processing time: {latency*1000:.1f} ms")
            log_event(st.session_state.email, "doc_processed", detail=f"len={len(full_text)}")

with admin_tab:
    st.subheader("System Status & Logs")
    st.markdown("- **Scalability**: Streamlit sessions are independent; supports multiple parallel users. For 5+ users, run behind a WSGI/ASGI proxy or scale with containers.\n- **Response time**: Retrieval uses cached TF‑IDF and cosine; typical latency < 0.5s.")

    if os.path.exists(LOG_PATH):
        df = pd.read_csv(LOG_PATH)
        st.dataframe(df.tail(200), use_container_width=True)
        st.download_button("Download full logs CSV", data=df.to_csv(index=False), file_name="chat_logs.csv",
                           mime="text/csv")
    else:
        st.info("No logs yet. Interact with the app to generate logs.")

st.markdown("---")
st.caption("Demo build for academic assignment • Replace sample FAQs with publicly available HR/IT policy text for hackathon submission.")

```

## Output

### 2-Factor Authentication (2FA) : 
User enters email and receives OTP (via email or console). Adds an extra layer of security before chatbot access.
<br>
<img width="1500" height="950" alt="Screenshot 2025-11-09 222836" src="https://github.com/user-attachments/assets/36866d1c-47a0-409f-a30c-f9431aa932fd" />

<img width="1500" height="950" alt="Screenshot 2025-11-09 223001" src="https://github.com/user-attachments/assets/b9be5f4d-4b10-4e15-9e0a-e3964c23cb9a" />

### Chatbot Response (QA)
Example HR/IT query: “How to reset my email password?”
The assistant retrieves the correct answer in under a second using TF-IDF + cosine similarity.
<br>
<img width="1500" height="950" alt="Screenshot 2025-11-09 223034" src="https://github.com/user-attachments/assets/986de794-e73b-44bb-9116-e791adf33b42" />

### Document Summary & Keywords
Employees can upload internal documents (e.g., HR Policy PDFs).
The assistant summarizes key points and extracts relevant keywords using TF-IDF sentence ranking.
<br>
<img width="1500" height="950" alt="Screenshot 2025-11-09 223131" src="https://github.com/user-attachments/assets/26f6b81f-710a-4df4-bc22-c4bea9b311cb" />


<img width="1500" height="950" alt="Screenshot 2025-11-09 223246" src="https://github.com/user-attachments/assets/368cb5bd-9fe1-4296-bc4e-6fa35c7824ae" />


<img width="1500" height="950" alt="Screenshot 2025-11-09 223317" src="https://github.com/user-attachments/assets/1de64f6a-80e7-42c3-ac47-931eb7818dab" />

### System Logs & Monitoring
All user actions (login, queries, document uploads) are securely logged with timestamps for audit and monitoring.
<br>
<img width="1500" height="950" alt="Screenshot 2025-11-09 223401" src="https://github.com/user-attachments/assets/affe3a21-91dc-4c67-ad0e-3dcca4f7ef2a" />

## Result
The Intelligent Enterprise Assistant chatbot was successfully developed using Python, Streamlit, and NLP techniques.
It performs secure user authentication, intelligent query answering, and document summarization efficiently with response times under 5 seconds.

## Quick Start
```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py

