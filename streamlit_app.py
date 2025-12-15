import streamlit as st
import requests
import uuid
import pandas as pd
from io import StringIO


st.set_page_config(page_title="Portfolio Agent UI", page_icon="📈", layout="centered")

st.markdown(
    """
    <style>
    /* Subtle app-wide styling */
    .stApp {background: linear-gradient(180deg, #0b1220 0%, #0f1830 100%);} /* dark gradient */
    .block-container {padding-top: 2rem;}
    h1, h2, h3, h4, h5, h6, p, span {color: #e8eefc !important;}
    .metric-chip {display:inline-block; padding:6px 10px; border:1px solid #2b3a68; border-radius:12px; margin-right:6px; background:#11182a; color:#cdd9ff; font-size:12px}
    .card {background:#0f1a33; border:1px solid #1f305c; border-radius:10px; padding:16px;}
    .soft {opacity: 0.9}
    .assistant-bubble {background:#17264b; border:1px solid #2b3a68; padding:12px 14px; border-radius:12px;}
    .user-bubble {background:#1e3a5f; border:1px solid #2b3a68; padding:12px 14px; border-radius:12px;}
    .pill {display:inline-block; padding:4px 10px; border-radius:999px; background:#102548; border:1px solid #2b3a68; color:#cdd9ff; margin-right:6px; margin-bottom:6px; cursor:pointer}
    .success {border-color:#2e7d32;}
    .warning {border-color:#ef6c00;}
    .error {border-color:#c62828;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📈 Portfolio Agent")
st.caption("Upload your portfolio and chat for analysis and recommendations.")

with st.sidebar:
    st.header("⚙️ Settings")
    backend_url = st.text_input("Backend URL", value="http://127.0.0.1:8000", help="Your FastAPI server")
    openai_key = st.text_input("OpenAI API Key (optional)", value="", type="password",
                               help="Sent to backend as header 'openai_api_key'")

    # Backend status ping
    status_col1, status_col2 = st.columns([1, 1])
    try:
        r = requests.get(f"{backend_url}/docs", timeout=5)
        ok = r.status_code == 200
    except Exception:
        ok = False
    with status_col1:
        st.metric("Backend", "Online" if ok else "Offline")
    with status_col2:
        st.markdown(f"<span class='metric-chip'>{backend_url}</span>", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Session")
    if 'session_id' not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())[:8]
    st.markdown(f"<span class='metric-chip'>ID: {st.session_state.session_id}</span>", unsafe_allow_html=True)
    if st.button("🔄 New Session"):
        st.session_state.session_id = str(uuid.uuid4())[:8]
        st.session_state.pop('messages', None)
        st.session_state.pop('queued_prompt', None)
        st.toast("Started a new session", icon="✅")

def _safe_rerun():
    try:
        st.rerun()
    except Exception:
        try:
            st.experimental_rerun()
        except Exception:
            pass

st.markdown("### 📤 Portfolio Upload")

uploaded = st.file_uploader("Upload Portfolio CSV", type=["csv"]) 

if uploaded and st.button("Upload Portfolio"):
    files = {"file": (uploaded.name, uploaded.getvalue(), "text/csv")}
    try:
        r = requests.post(f"{backend_url}/upload-portfolio/", files=files, timeout=30)
        if r.ok:
            st.success("Portfolio uploaded to backend ✅")
            # Local quick preview
            try:
                df_preview = pd.read_csv(StringIO(uploaded.getvalue().decode("utf-8")))
            except Exception:
                df_preview = None
            with st.expander("Preview (first 10 rows)", expanded=bool(df_preview is not None)):
                if df_preview is not None:
                    st.dataframe(df_preview.head(10), use_container_width=True)
                    st.caption(f"Columns: {', '.join(map(str, df_preview.columns.tolist()))}")
                else:
                    st.caption("(Could not parse CSV locally for preview)")
        else:
            st.error(f"Upload failed: {r.status_code} {r.text}")
    except Exception as e:
        st.error(f"Error uploading: {e}")

st.divider()

# Suggested prompts
st.markdown("### 💬 Ask about your portfolio")
suggestions = [
    "Give me a structured analysis of my portfolio",
    "Which sectors am I missing and what should I add?",
    "Why is my portfolio underperforming vs NIFTY?"
]
scols = st.columns(len(suggestions))
for i, s in enumerate(suggestions):
    if scols[i].button(s):
        st.session_state['queued_prompt'] = s
        _safe_rerun()

# Render prior messages (if any)
if 'messages' not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages[-30:]:
    role = m.get("role", "assistant")
    bubble_class = "assistant-bubble" if role != "user" else "user-bubble"
    with st.chat_message("assistant" if role != "user" else "user"):
        st.markdown(f"<div class='{bubble_class}'>" + (m.get("content", "")) + "</div>", unsafe_allow_html=True)

# Chat input at bottom
prompt = st.chat_input("Type your question and press Enter")
if not prompt and st.session_state.get('queued_prompt'):
    prompt = st.session_state.pop('queued_prompt')

if prompt:
    # Show user message immediately
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(f"<div class='user-bubble'>{prompt}</div>", unsafe_allow_html=True)
    # Call backend for response
    try:
        headers = {"openai_api_key": openai_key} if openai_key else None
        params = {"question": prompt, "session_id": st.session_state.session_id}
        with st.spinner("Thinking..."):
            r = requests.post(f"{backend_url}/chat/", params=params, headers=headers, timeout=120)
        if not r.ok:
            ans = f"Backend error: {r.status_code} {r.text}"
            st.session_state.messages.append({"role": "assistant", "content": ans})
            with st.chat_message("assistant"):
                st.markdown(f"<div class='assistant-bubble'>{ans}</div>", unsafe_allow_html=True)
        else:
            data = r.json()
            resp = data.get("response")
            content = str(resp) if isinstance(resp, dict) else (resp or "(No response)")
            st.session_state.messages.append({"role": "assistant", "content": content})
            with st.chat_message("assistant"):
                st.markdown(f"<div class='assistant-bubble'>{content}</div>", unsafe_allow_html=True)
    except Exception as e:
        err = f"Error calling backend: {e}"
        st.session_state.messages.append({"role": "assistant", "content": err})
        with st.chat_message("assistant"):
            st.markdown(f"<div class='assistant-bubble'>{err}</div>", unsafe_allow_html=True)

# Chat help text
if len(st.session_state.get('messages', [])) == 0:
    st.info("Tip: Upload your portfolio CSV, then chat below. Session memory is automatic per browser session. Use the sidebar to manage session and backend settings.")
