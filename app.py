import base64
import html
import time
from pathlib import Path

import streamlit as st
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ----------------------------------------------------------------------------
# CONFIG  (change only this block)
# ----------------------------------------------------------------------------
MODEL_ID = "funny007/depression-detection-bert"
MAX_LENGTH = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_DIR = Path(__file__).parent
VIDEO_DEPRESSED = BASE_DIR / "videos" / "depressed.mp4"          # shown when prediction = Depression
VIDEO_NOT_DEPRESSED = BASE_DIR / "videos" / "not_depressed.mp4"  # shown when prediction = Non-Depression

LABELS = {0: "Non-Depression", 1: "Depression"}
COLORS = {0: "#3ddc84", 1: "#ff5a4d"}

SAMPLES = {
    "😔 Low mood": "I have been feeling low lately and find it difficult to enjoy things I used to like.",
    "😄 Good day": "I had a good day today and enjoyed spending time with my friends.",
    "😴 Exhausted": "I feel empty and tired all the time and nothing seems to matter anymore.",
    "🎉 Excited": "Just got my results and I am so happy, cannot wait to celebrate tonight!",
}

st.set_page_config(
    page_title="Depression Text Classification",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ----------------------------------------------------------------------------
# STYLING
# ----------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;600;700;800&family=Space+Grotesk:wght@500;700&display=swap');
:root { --violet:#7c5cff; --cyan:#35d0ff; --card:rgba(255,255,255,.06); --line:rgba(255,255,255,.13); --muted:#b9b6d3; }

.stApp {
    background:
        radial-gradient(circle at 8% 12%, rgba(124,92,255,.22), transparent 32%),
        radial-gradient(circle at 92% 18%, rgba(53,208,255,.16), transparent 30%),
        linear-gradient(135deg,#0c0b16,#15122a,#0c0b16);
    color:white; font-family:'DM Sans',sans-serif;
}
[data-testid="stHeader"], #MainMenu, footer { display:none !important; }
.block-container { max-width:1500px; padding-top:1.2rem; padding-bottom:1rem; }

.topbar {
    display:flex; align-items:center; justify-content:space-between; gap:20px;
    padding:16px 26px; border-radius:20px;
    background:linear-gradient(120deg,rgba(124,92,255,.3),rgba(53,208,255,.12));
    border:1px solid rgba(255,255,255,.15); animation:fadeUp .8s ease;
}
.brand { display:flex; align-items:center; gap:16px; }
.logo { font-size:46px; animation:float 4s ease-in-out infinite; }
.eyebrow { color:var(--cyan); letter-spacing:3px; font-weight:800; font-size:11px; }
.brand h1 { font-family:'Space Grotesk',sans-serif; font-size:32px; line-height:1.15; margin:2px 0 0; padding:0; color:white; }
.brand h1 span { color:var(--cyan); }
.chips { display:flex; gap:12px; }
.chip { background:rgba(0,0,0,.28); border:1px solid var(--line); border-radius:14px; padding:8px 16px; text-align:center; min-width:92px; }
.chip b { display:block; color:var(--cyan); font-family:'Space Grotesk',sans-serif; font-size:21px; }
.chip span { color:var(--muted); font-size:12px; }

.pane-title { font-family:'Space Grotesk',sans-serif; font-size:22px; font-weight:700; margin:4px 0 8px; }
.panel { background:var(--card); border:1px solid var(--line); border-radius:18px; padding:20px; animation:fadeUp .8s ease; }
.empty { min-height:440px; display:flex; flex-direction:column; align-items:center; justify-content:center; text-align:center; border-style:dashed; }
.ghost { font-size:64px; opacity:.25; }
.empty p { color:var(--muted); margin-top:10px; font-size:16px; }

.stTextArea label { display:none; }
.stTextArea textarea {
    background:rgba(255,255,255,.07) !important; color:white !important;
    border-radius:14px !important; border:1px solid rgba(255,255,255,.2) !important; font-size:16px !important;
}
.stTextArea textarea:focus { border-color:var(--cyan) !important; box-shadow:0 0 0 1px var(--cyan) !important; }
.stButton button, .stFormSubmitButton button {
    width:100%; background:linear-gradient(90deg,#7c5cff,#5b8cff) !important; color:white !important;
    border:none !important; border-radius:12px !important; font-weight:800 !important; transition:.25s ease !important;
}
.stButton button:hover, .stFormSubmitButton button:hover { transform:translateY(-3px); box-shadow:0 8px 25px rgba(124,92,255,.45); }
[data-testid="stForm"] { border:none !important; padding:0 !important; }
.sample-label { color:var(--muted); font-size:13px; margin-bottom:2px; }

.verdict { display:flex; align-items:center; justify-content:space-between; gap:14px; padding:14px 18px; border-radius:16px; animation:popIn .5s ease; }
.verdict h2 { margin:0; font-family:'Space Grotesk',sans-serif; font-size:30px; }
.verdict small { color:var(--muted); }
.bar-row { display:flex; align-items:center; gap:12px; margin:8px 0; }
.bar-label { width:110px; font-size:14px; color:#dedaf5; }
.bar-track { flex:1; height:14px; background:rgba(255,255,255,.09); border-radius:99px; overflow:hidden; }
.bar-fill { height:100%; border-radius:99px; animation:grow 1s ease; }
.bar-value { width:60px; text-align:right; font-size:14px; font-weight:700; }
.meme-wrap { margin-top:14px; display:flex; justify-content:center; }
.meme-wrap video { max-height:330px; max-width:100%; border-radius:16px; border:2px solid var(--line); animation:popIn .5s ease; }
.note { color:var(--muted); font-size:12.5px; margin-top:8px; }
.footer { text-align:center; color:#8d8aa8; padding:18px 0 4px; font-size:13px; }

@keyframes fadeUp { from{opacity:0; transform:translateY(16px);} to{opacity:1; transform:translateY(0);} }
@keyframes popIn { from{opacity:0; transform:scale(.92);} to{opacity:1; transform:scale(1);} }
@keyframes float { 0%,100%{transform:translateY(0);} 50%{transform:translateY(-7px);} }
@keyframes grow { from{width:0;} }
@media (max-width:900px){ .topbar{flex-direction:column; align-items:flex-start;} .chips{flex-wrap:wrap;} }
</style>
""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# MODEL
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model.to(DEVICE)
    model.eval()
    return tokenizer, model


def predict_text(text, tokenizer, model):
    inputs = tokenizer(
        text,
        max_length=MAX_LENGTH,
        padding="max_length",
        truncation=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        probs = F.softmax(model(**inputs).logits, dim=1)[0]
    return torch.argmax(probs).item(), probs.cpu().tolist()


@st.cache_data(show_spinner=False)
def video_to_b64(path_str: str) -> str:
    return base64.b64encode(Path(path_str).read_bytes()).decode()


def meme_html(path: Path, sound: bool) -> str:
    """Autoplaying looping <video>. A unique nonce forces the browser to restart it
    on every prediction, even when the same clip is shown twice in a row."""
    if not path.exists():
        return (
            f'<div class="panel" style="text-align:center;color:#ffbc00">'
            f"Meme video not found:<br><code>{html.escape(path.name)}</code><br>"
            f"Put it in the <b>videos</b> folder next to app.py.</div>"
        )
    b64 = video_to_b64(str(path))
    muted = "" if sound else "muted"
    nonce = time.time_ns()
    return (
        f'<div class="meme-wrap"><video autoplay loop playsinline controls {muted} '
        f'id="meme-{nonce}"><source src="data:video/mp4;base64,{b64}#t={nonce % 1000}" '
        f'type="video/mp4"></video></div>'
    )


def set_sample(text):
    st.session_state["user_text"] = text


def clear_all():
    st.session_state["user_text"] = ""
    st.session_state["result"] = None


st.session_state.setdefault("result", None)
st.session_state.setdefault("user_text", "")

# ----------------------------------------------------------------------------
# TOP BAR
# ----------------------------------------------------------------------------
st.markdown(
    """
<div class="topbar">
    <div class="brand">
        <div class="logo">🧠</div>
        <div>
            <div class="eyebrow">BERT · TEXT CLASSIFICATION</div>
            <h1>Depression Text <span>Classifier</span></h1>
        </div>
    </div>
    <div class="chips">
        <div class="chip"><b>97.97%</b><span>Accuracy</span></div>
        <div class="chip"><b>99.32%</b><span>Precision</span></div>
        <div class="chip"><b>96.54%</b><span>Recall</span></div>
        <div class="chip"><b>97.91%</b><span>F1 Score</span></div>
    </div>
</div>
""",
    unsafe_allow_html=True,
)
st.write("")

# ----------------------------------------------------------------------------
# MAIN ROW:  input (left)  ->  result + meme (right)
# ----------------------------------------------------------------------------
left, right = st.columns(2, gap="large")

with left:
    st.markdown('<div class="pane-title">✍️ Type Anything</div>', unsafe_allow_html=True)
    st.markdown('<div class="sample-label">Try a sample:</div>', unsafe_allow_html=True)
    cols = st.columns(len(SAMPLES))
    for col, (name, txt) in zip(cols, SAMPLES.items()):
        with col:
            st.button(name, key=f"s_{name}", on_click=set_sample, args=(txt,))

    with st.form("input_form"):
        text = st.text_area(
            "Enter your text",
            key="user_text",
            height=220,
            max_chars=3000,
            placeholder="Type how you feel, or any sentence, and let BERT decide...",
        )
        b1, b2 = st.columns([3, 1])
        with b1:
            submitted = st.form_submit_button("✦ Analyze Text")
        with b2:
            st.form_submit_button("↺ New", on_click=clear_all)

    sound = st.toggle("🔊 Play meme sound", value=True,
                      help="If your browser blocks autoplay sound, press play on the video once.")

if submitted:
    if not (text or "").strip():
        st.session_state["result"] = None
        with left:
            st.warning("Please enter some text.")
    else:
        try:
            with right:
                with st.spinner("BERT is thinking..."):
                    tokenizer, model = load_model()
                    pred, probs = predict_text(text.strip(), tokenizer, model)
            st.session_state["result"] = {"pred": pred, "probs": probs, "text": text.strip()}
        except Exception as error:
            st.session_state["result"] = None
            with right:
                st.error("Prediction failed.")
                st.exception(error)

with right:
    st.markdown('<div class="pane-title">🎯 Verdict</div>', unsafe_allow_html=True)
    res = st.session_state["result"]

    if not res:
        st.markdown(
            '<div class="panel empty"><div class="ghost">🎬</div>'
            "<p>Write something and press <b>Analyze</b>.<br>The verdict (and a surprise) appears here.</p></div>",
            unsafe_allow_html=True,
        )
    else:
        pred, probs = res["pred"], res["probs"]
        color = COLORS[pred]
        conf = probs[pred] * 100
        video = VIDEO_DEPRESSED if pred == 1 else VIDEO_NOT_DEPRESSED

        bars = "".join(
            f'<div class="bar-row"><div class="bar-label">{LABELS[i]}</div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{max(p * 100, 0.5):.1f}%;'
            f'background:{COLORS[i]}"></div></div><div class="bar-value">{p * 100:.1f}%</div></div>'
            for i, p in enumerate(probs)
        )

        st.markdown(
            f"""
<div class="panel">
    <div class="verdict" style="background:{color}1f;border:1px solid {color}">
        <div><small>Classification</small><h2 style="color:{color}">{LABELS[pred]}</h2></div>
        <div style="text-align:right"><small>Confidence</small><h2>{conf:.1f}%</h2></div>
    </div>
    <div style="margin-top:12px">{bars}</div>
    {meme_html(video, sound)}
</div>
""",
            unsafe_allow_html=True,
        )

st.write("")

with st.expander("ℹ️ About this project and disclaimer"):
    st.markdown(
        """
**Model:** BERT Base Uncased fine-tuned on a labelled Reddit dataset (2 classes, max length 128).
Test accuracy 97.97%, precision 99.32%, recall 96.54%, F1 97.91%.

**Important:** this is a fun, educational text-classification demo. It predicts labels learned from a
Reddit dataset, so it can pick up writing style as well as content. It does **not** diagnose depression
or assess anyone's mental health, and its predictions can be wrong. If you or someone you know is
struggling, please talk to a trusted person or a mental-health professional.
"""
    )

st.markdown(
    '<div class="footer">Built with Python · PyTorch · Hugging Face Transformers · Streamlit</div>',
    unsafe_allow_html=True,
)
