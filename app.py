"""Chat screen for the BigBasket food and grocery finder. Run: streamlit run app.py"""
import html
import os
import re

import streamlit as st

import rag

st.set_page_config(page_title="BigBasket Food & Grocery Finder", page_icon="🛒", layout="centered")

# On Streamlit Cloud the key lives in the app's Secrets; locally it lives in chatbot/.env
try:
    for name in ("LLM_API_KEY", "LLM_MODEL", "LLM_URL"):
        if name in st.secrets and name not in os.environ:
            os.environ[name] = str(st.secrets[name])
except Exception:  # no secrets file, which is normal on a laptop
    pass

STARTERS = [
    "Snack for kids without maida",
    "Green tea under Rs 200",
    "Ghee for making sweets",
    "Something spicy to eat with tea",
]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&family=Atkinson+Hyperlegible:wght@400;700&display=swap');
:root { --leaf:#1F6B3A; --leaf-dark:#123F22; --turmeric:#F2B705; --chili:#B3311A; --page:#F3F6F1; --ink:#1E2420; --muted:#5B6660; }
html, body, .stApp, .stMarkdown p, .stMarkdown li, .stChatInput textarea, .stButton button, .tag { font-family:'Atkinson Hyperlegible', system-ui, sans-serif; }
.stApp { background:var(--page); }
.block-container { padding-top:2.2rem; max-width:760px; }
h1.bb-title { font-family:'Bricolage Grotesque', sans-serif; font-weight:800; font-size:2.6rem; line-height:1.02;
  letter-spacing:-0.02em; color:var(--leaf-dark); margin:0 0 .4rem 0; }
p.bb-sub { color:var(--muted); font-size:1rem; max-width:60ch; margin:0 0 1.2rem 0; }
.tag { display:flex; align-items:stretch; background:#fff; border:1px solid #D9E2D6; border-radius:10px;
  margin:.45rem 0; overflow:hidden; }
.tag summary { list-style:none; cursor:pointer; display:flex; width:100%; align-items:stretch; }
.tag summary::-webkit-details-marker { display:none; }
.tag summary:focus-visible { outline:3px solid var(--turmeric); outline-offset:-3px; }
.tag details { width:100%; }
.tag .num { background:var(--leaf); color:#fff; font-weight:700; padding:.55rem .7rem; min-width:2.4rem; text-align:center; }
.tag .what { padding:.5rem .8rem; flex:1; line-height:1.3; }
.tag .what b { color:var(--ink); }
.tag .what small { display:block; color:var(--muted); }
.tag .price { position:relative; background:var(--turmeric); color:var(--ink); font-family:'Bricolage Grotesque', sans-serif;
  font-weight:800; font-size:1.05rem; padding:.55rem .9rem .55rem 1.2rem; white-space:nowrap; display:flex; align-items:center;
  clip-path:polygon(12px 0, 100% 0, 100% 100%, 12px 100%, 0 50%); }
.tag .price::before { content:""; position:absolute; left:9px; top:50%; width:6px; height:6px; margin-top:-3px;
  border-radius:50%; background:#fff; }
.tag .body { font-size:.9rem; color:var(--ink); background:#F8FAF7; padding:.7rem .9rem; border-top:1px dashed #D9E2D6; line-height:1.5; }
.tag .body .facts { color:var(--muted); font-size:.82rem; margin:0 0 .4rem 0; }
.tag .body p { margin:0 0 .5rem 0; }
.tag .body .proof { background:#FFF8DD; border-left:4px solid var(--turmeric); padding:.35rem .6rem; border-radius:4px; }
.tag .used { display:inline-block; background:#E4ECE1; color:var(--leaf-dark); font-size:.72rem; font-weight:700;
  padding:.05rem .45rem; border-radius:999px; margin-left:.4rem; vertical-align:middle; }
.refuse { border-left:5px solid var(--turmeric); background:#FFF8DD; padding:.7rem .9rem; border-radius:6px; color:var(--ink); }
.fail { border-left:5px solid var(--chili); background:#FBE9E5; padding:.7rem .9rem; border-radius:6px; color:var(--ink); }
.meta { color:var(--muted); font-size:.82rem; margin-top:.3rem; }
div[data-testid="stButton"] button { border-radius:999px; border:1px solid var(--leaf); color:var(--leaf-dark); background:#fff; }
div[data-testid="stButton"] button:hover { background:var(--leaf); color:#fff; border-color:var(--leaf); }
@media (max-width:600px) { h1.bb-title { font-size:2rem; } .tag .price { font-size:.95rem; padding-left:1rem; } }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Opening the catalogue. The first start takes a few minutes...")
def load():
    return rag.build_retriever()


def tag(n, chunk, used=False):
    p = chunk["product"]
    lines = chunk["text"].split("\n")[1:]  # line 0 is the product header, shown below as facts
    proof = [line for line in lines if line.startswith("Product text says:")]
    text = " ".join(line for line in lines if not line.startswith("Product text says:"))
    facts = " | ".join(x for x in (f'{p["category"]} > {p["sub_category"]}', p.get("type") or "",
                                    f'Rating {p["rating"]}' if p.get("rating") else "Not rated") if x)
    body = (f'<div class="facts">{html.escape(facts)}</div><p>{html.escape(text)}</p>'
            + "".join(f'<div class="proof">{html.escape(line)}</div>' for line in proof))
    badge = '<span class="used">used in answer</span>' if used else ""
    return (f'<div class="tag"><details><summary>'
            f'<span class="num">{n}</span>'
            f'<span class="what"><b>{html.escape(p["product"])}</b>{badge}'
            f'<small>{html.escape(p["brand"])}, Excel row {p["row"]}. Click to read the listing.</small></span>'
            f'<span class="price">Rs {p["price"]:g}</span>'
            f'</summary><div class="body">{body}</div></details></div>')


def tidy(text):
    """Puts each recommended product on its own list line, whatever shape the model used."""
    text = re.sub(r"\s+(?=[-*•]\s+\*\*)", "\n", text.strip())  # "- **Name**" items run together on one line
    lines = [re.sub(r"^[*•]\s", "- ", line.strip()) for line in text.split("\n") if line.strip()]
    return "\n".join(lines)


def show(reply):
    """Draws one bot reply: answer, refusal or error, then its sources."""
    if reply["status"] == "answered":
        st.markdown(tidy(reply["text"]))
    elif reply["status"] == "error":
        st.markdown(f'<div class="fail">{html.escape(reply["text"])} The matching products are still listed below.</div>',
                    unsafe_allow_html=True)
    else:  # declined or empty
        st.markdown(f'<div class="refuse">{html.escape(reply["text"])}</div>', unsafe_allow_html=True)
    if reply["sources"]:
        cited = {int(x) for x in re.findall(r"\[(\d+)\]", reply["text"])} if reply["status"] == "answered" else set()
        st.markdown('<div class="meta">Sources: the best matches from the catalogue. Click one to read its listing.</div>'
                    + "".join(tag(n, c, n in cited) for n, c in enumerate(reply["sources"], start=1)),
                    unsafe_allow_html=True)
    if "similarity" in reply:
        st.markdown(f'<div class="meta">Best match similarity {reply["similarity"]:.2f}. '
                    f'The bot declines below {rag.MIN_SIMILARITY}.</div>', unsafe_allow_html=True)


with st.sidebar:
    st.markdown("**How it works**")
    st.markdown("Your question is matched against 12,133 food products from a public Kaggle copy of the "
                "BigBasket catalogue, by meaning and by keywords. The best 5 go to Gemini, which may only use those. "
                "Every answer lists its products with the Excel row, so you can check them.")
    st.markdown("Ingredient claims are the listing's own words, so check the pack. Prices are not live.")
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.caption("Class project for Origins of AI and Chatbot Making. Not affiliated with BigBasket.")

st.markdown('<h1 class="bb-title">Ask for groceries in your own words</h1>'
            '<p class="bb-sub">Say what you need, not the product name. Answers come only from the catalogue, '
            'with sources, and the bot says so when the catalogue cannot answer.</p>', unsafe_allow_html=True)

try:
    retriever = load()
except Exception as error:
    st.markdown(f'<div class="fail">The chatbot could not start: {html.escape(str(error))}</div>', unsafe_allow_html=True)
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

picked = None
if not st.session_state.messages:
    st.markdown("Try one of these, or type your own below.")
    columns = st.columns(2)
    for i, starter in enumerate(STARTERS):
        if columns[i % 2].button(starter, key=f"starter{i}", use_container_width=True):
            picked = starter

for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar="🧑" if message["role"] == "user" else "🛒"):
        if message["role"] == "user":
            st.markdown(message["text"])
        else:
            show(message["reply"])

query = st.chat_input("Ask for a food or grocery product") or picked
if query is not None:
    st.session_state.messages.append({"role": "user", "text": query})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(query)
    with st.chat_message("assistant", avatar="🛒"):
        with st.spinner("Searching the catalogue..."):
            reply = rag.answer(query, retriever)
        show(reply)
    st.session_state.messages.append({"role": "assistant", "reply": reply})
    if len(st.session_state.messages) == 2:
        st.rerun()  # first question: redraw so the starter buttons disappear
