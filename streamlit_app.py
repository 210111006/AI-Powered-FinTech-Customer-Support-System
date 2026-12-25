import os
import streamlit as st
import streamlit.components.v1 as components
from backend.rag_engine import EnterpriseRAGEngine

st.set_page_config(
    page_title="AI-Powered FinTech Customer Support System",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CSS = """<style>
@import url('https://googleapis.com');
html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; }
[data-testid="collapsedControl"], section[data-testid="stSidebar"] { display: none !important; }
.block-container { padding-top: 3.8rem !important; padding-bottom: 3rem; max-width: 1160px; }
.hero-wrap { background: linear-gradient(125deg, #0f172a 0%, #1e1b4b 48%, #0f766e 100%); border-radius: 20px; padding: 1.9rem 1.8rem; border: 1px solid rgba(255,255,255,0.12); box-shadow: 0 14px 32px rgba(0,0,0,0.3); margin-top: 0.6rem; margin-bottom: 1.4rem; }
.hero-pill { display: inline-block; background: rgba(20,184,166,0.22); color: #5eead4; border: 1px solid rgba(94,234,212,0.4); padding: 4px 13px; border-radius: 999px; font-size: 0.78rem; font-weight: 700; margin-bottom: 0.65rem; }
.hero-h1 { color: #ffffff; font-size: clamp(1.6rem, 3.5vw, 2.4rem); font-weight: 800; line-height: 1.2; margin: 0 0 0.5rem 0; }
.hero-p { color: #cbd5e1; font-size: clamp(0.9rem, 1.5vw, 1.02rem); line-height: 1.55; margin: 0; max-width: 850px; }
.sec-heading { font-size: 1.2rem; font-weight: 800; color: #f8fafc; margin: 1.2rem 0 0.75rem 0; }
.chat-header { background: linear-gradient(90deg, rgba(20,184,166,0.16), rgba(99,102,241,0.16)); border: 1px solid rgba(94,234,212,0.3); border-radius: 14px; padding: 0.85rem 1.1rem; margin-bottom: 1rem; color: #e2e8f0; font-size: 0.92rem; }
.srv-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 14px; margin-bottom: 1.6rem; }
.srv-card { border-radius: 16px; padding: 1.15rem 1.2rem; border: 1px solid rgba(255,255,255,0.1); transition: transform 0.2s ease; }
.srv-card:hover { transform: translateY(-3px); }
.c-blue { background: linear-gradient(145deg, #172554, #0f172a); border-top: 3px solid #38bdf8; }
.c-purple { background: linear-gradient(145deg, #2e1065, #0f172a); border-top: 3px solid #c084fc; }
.c-teal { background: linear-gradient(145deg, #134e4a, #0f172a); border-top: 3px solid #2dd4bf; }
.c-amber { background: linear-gradient(145deg, #451a03, #0f172a); border-top: 3px solid #fbbf24; }
.c-rose { background: linear-gradient(145deg, #4c0519, #0f172a); border-top: 3px solid #fb7185; }
.c-emerald { background: linear-gradient(145deg, #064e3b, #0f172a); border-top: 3px solid #34d399; }
.srv-top { display: flex; align-items: center; gap: 9px; margin-bottom: 0.45rem; }
.srv-ico { font-size: 1.4rem; }
.srv-name { color: #ffffff; font-weight: 700; font-size: 0.98rem; }
.srv-txt { color: #cbd5e1; font-size: 0.83rem; line-height: 1.48; margin: 0; }
.rev-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(270px, 1fr)); gap: 14px; margin-bottom: 1.8rem; }
.rev-card { background: #111827; border: 1px solid #1f2937; border-left: 4px solid #14b8a6; border-radius: 14px; padding: 1.1rem 1.2rem; }
.rev-stars { color: #fbbf24; font-size: 0.9rem; margin-bottom: 0.35rem; }
.rev-quote { color: #e2e8f0; font-size: 0.85rem; line-height: 1.5; font-style: italic; margin: 0 0 0.6rem 0; }
.rev-user { color: #5eead4; font-size: 0.8rem; font-weight: 700; margin: 0; }
.admin-box { background: #0f172a; border: 1px solid #334155; border-radius: 18px; padding: 1.5rem; margin-top: 0.8rem; }
.dev-footer { margin-top: 2.5rem; background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 55%, #0f766e 100%); border: 1px solid rgba(94,234,212,0.35); border-radius: 20px; padding: 1.9rem 1.4rem; text-align: center; box-shadow: 0 12px 28px rgba(0,0,0,0.3); }
.dev-badge { display: inline-block; background: rgba(251,191,36,0.18); color: #fde68a; border: 1px solid rgba(251,191,36,0.4); padding: 4px 13px; border-radius: 999px; font-size: 0.78rem; font-weight: 700; margin-bottom: 0.55rem; }
.dev-title { color: #ffffff; font-size: 1.32rem; font-weight: 800; margin: 0 0 0.3rem 0; }
.dev-name { color: #5eead4; font-size: 1.08rem; font-weight: 700; margin: 0 0 1rem 0; }
.contact-links { display: flex; flex-wrap: wrap; justify-content: center; gap: 11px; margin-bottom: 0.9rem; }
.c-btn { text-decoration: none !important; padding: 8px 16px; border-radius: 10px; font-size: 0.86rem; font-weight: 700; display: inline-flex; align-items: center; gap: 6px; }
.btn-phone { background: #1e293b; color: #38bdf8 !important; border: 1px solid #38bdf8; }
.btn-mail { background: #1e293b; color: #34d399 !important; border: 1px solid #34d399; }
.btn-linkedin { background: #0a66c2; color: #ffffff !important; border: 1px solid #38bdf8; }
.dev-sub { color: #94a3b8; font-size: 0.78rem; margin: 0; }
</style>"""
st.markdown(CSS, unsafe_allow_html=True)

@st.cache_resource
def load_engine():
    return EnterpriseRAGEngine()

rag_engine = load_engine()
UPLOAD_DIR = "uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)

if "page" not in st.session_state:
    st.session_state.page = "home"
if "is_admin" not in st.session_state:
    st.session_state.is_admin = False
if "messages" not in st.session_state:
    st.session_state.messages = []
nav_l, nav_c, nav_r = st.columns([3, 1, 1])
with nav_c:
    if st.session_state.page == "home" and len(st.session_state.messages) > 0:
        if st.button("🏠 Home / New Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
with nav_r:
    if st.session_state.page == "home":
        if st.button("🔐 Admin Mode", use_container_width=True, type="primary"):
            st.session_state.page = "admin"
            st.rerun()
    else:
        if st.button("🏠 Back to Home", use_container_width=True, type="primary"):
            st.session_state.page = "home"
            st.rerun()

if st.session_state.page == "admin":
    st.markdown('<div class="admin-box">', unsafe_allow_html=True)
    st.subheader("🔐 Admin Mode — Knowledge Base Management")
    if not st.session_state.is_admin:
        st.info("Demo RBAC: Enter any password (minimum 4 characters) to unlock Admin controls.")
        pwd = st.text_input("Set / Enter Demo Admin Password", type="password", placeholder="e.g. demo123")
        if st.button("Enter Admin Panel", type="primary"):
            if len(pwd.strip()) >= 4:
                st.session_state.is_admin = True
                st.rerun()
            else:
                st.warning("Please enter at least 4 characters to unlock Admin Mode.")
    else:
        c1, c2 = st.columns([4, 1])
        c1.success("✅ Authenticated as Admin — Upload or remove knowledge base documents below.")
        if c2.button("Lock Admin", use_container_width=True):
            st.session_state.is_admin = False
            st.rerun()

        st.divider()
        st.markdown("#### 📂 Upload New Policy Documents (PDF, DOCX, TXT)")
        files = st.file_uploader("Choose files", type=["pdf", "docx", "txt"], accept_multiple_files=True)
        if st.button("Upload & Index into Vector Store", type="primary"):
            if files:
                with st.spinner("Indexing documents into vector store..."):
                    for f in files:
                        fp = os.path.join(UPLOAD_DIR, f.name)
                        with open(fp, "wb") as buf:
                            buf.write(f.getbuffer())
                        cnt = rag_engine.ingest_document(fp, f.name)
                        st.write(f"✅ **{f.name}** — {cnt} chunks indexed")
                    st.rerun()
            else:
                st.warning("Select at least one file first.")

        st.divider()
        st.markdown("#### 📚 Active Knowledge Base")
        docs = rag_engine.get_indexed_documents()
        if docs:
            st.caption(f"Loaded Documents: **{len(docs)}** | Total Chunks: **{len(rag_engine.chunks)}**")
            for d in docs:
                col_a, col_b = st.columns([5, 1])
                col_a.markdown(f"📄 `{d}`")
                if col_b.button("🗑️ Delete", key=f"del_{d}", use_container_width=True):
                    rag_engine.delete_document(d)
                    fp = os.path.join(UPLOAD_DIR, d)
                    if os.path.exists(fp):
                        os.remove(fp)
                    st.rerun()
        else:
            st.info("No documents indexed yet.")
    st.markdown('</div>', unsafe_allow_html=True)

else:
    MIC_DOCK_JS = (
        '<script>'
        'const pDoc = window.parent.document;'
        'if (!pDoc.getElementById("dockMicBtn")) {'
        '  const btn = pDoc.createElement("button");'
        '  btn.id = "dockMicBtn";'
        '  btn.innerHTML = "🎙️";'
        '  btn.title = "Speak Your Question";'
        '  btn.style.cssText = "position:fixed;bottom:22px;right:78px;z-index:999999;background:linear-gradient(135deg,#0d9488,#4f46e5);color:#fff;border:none;width:40px;height:40px;border-radius:50%;cursor:pointer;font-size:17px;box-shadow:0 4px 14px rgba(0,0,0,0.4);";'
        '  btn.onclick = function() {'
        '    const SR = window.parent.SpeechRecognition || window.parent.webkitSpeechRecognition;'
        '    if (!SR) { alert("Voice input works on Chrome or Edge."); return; }'
        '    const r = new SR(); r.lang = "en-IN";'
        '    btn.innerHTML = "🔴";'
        '    r.onresult = (e) => {'
        '      const t = e.results[0][0].transcript;'
        '      const inp = pDoc.querySelector(\'textarea[data-testid="stChatInputTextArea"]\');'
        '      if (inp) {'
        '        Object.getOwnPropertyDescriptor(window.parent.HTMLTextAreaElement.prototype, "value").set.call(inp, t);'
        '        inp.dispatchEvent(new Event("input", { bubbles: true })); inp.focus();'
        '      }'
        '    };'
        '    r.onend = () => { btn.innerHTML = "🎙️"; };'
        '    r.start();'
        '  };'
        '  pDoc.body.appendChild(btn);'
        '}'
        '</script>'
    )
    components.html(MIC_DOCK_JS, height=0)

    prompt = st.chat_input("Ask anything from the FinTech knowledge base...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})

    if len(st.session_state.messages) > 0:
        st.markdown('<div class="chat-header">💬 <b>AI-Powered FinTech Live Assistant</b> — Policy-grounded answers with exact document citations.</div>', unsafe_allow_html=True)

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message.get("sources"):
                    with st.expander("📌 View Verified Document Citations"):
                        for src in message["sources"]:
                            st.write(f"- {src}")

        if st.session_state.messages[-1]["role"] == "user":
            last_q = st.session_state.messages[-1]["content"]
            with st.chat_message("assistant"):
                with st.spinner("Retrieving verified policy clauses..."):
                    answer, sources, _ = rag_engine.ask(last_q, st.session_state.messages[:-1])
                    st.markdown(answer)
                    if sources:
                        with st.expander("📌 View Verified Document Citations"):
                            for src in sources:
                                st.write(f"- {src}")
                    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
    else:
        HERO_HTML = (
            '<div class="hero-wrap">'
            '<div class="hero-pill">⚡ 24/7 Intelligent FinTech Support Desk • Hybrid RAG Engine</div>'
            '<h1 class="hero-h1">AI-Powered FinTech Customer Support System</h1>'
            '<p class="hero-p">Where Financial Intelligence meets Precision AI — ask complex banking, loan, card, UPI, or compliance queries via text or voice and get instant, zero-hallucination answers backed by exact policy citations.</p>'
            '</div>'
        )
        st.markdown(HERO_HTML, unsafe_allow_html=True)

        st.markdown('<div class="sec-heading">🚀 Platform Capabilities & Services</div>', unsafe_allow_html=True)
        CAPABILITIES_HTML = (
            '<div class="srv-grid">'
            '<div class="srv-card c-blue"><div class="srv-top"><span class="srv-ico">📂</span><span class="srv-name">Multi-Format Document Ingestion</span></div><p class="srv-txt">Supports 3 core document types — PDF, DOCX, and TXT — allowing instant knowledge base updates with structured chunking.</p></div>'
            '<div class="srv-card c-purple"><div class="srv-top"><span class="srv-ico">🖨️</span><span class="srv-name">Scanned Document & Table OCR</span></div><p class="srv-txt">Built-in Layout-Aware RapidOCR extracts clean text and fee tables even from scanned or image-based financial PDFs.</p></div>'
            '<div class="srv-card c-teal"><div class="srv-top"><span class="srv-ico">🧠</span><span class="srv-name">Multi-Query & Complex Reasoning</span></div><p class="srv-txt">Breaks multi-part customer queries into independent sub-queries and combines FAISS semantic + BM25 keyword search.</p></div>'
            '<div class="srv-card c-amber"><div class="srv-top"><span class="srv-ico">⚡</span><span class="srv-name">Finance + AI Tech Fusion</span></div><p class="srv-txt">Combines deep FinTech domain rules with Cross-Encoder Reranking and strict zero-hallucination citation guardrails.</p></div>'
            '<div class="srv-card c-rose"><div class="srv-top"><span class="srv-ico">🔐</span><span class="srv-name">Role-Based Access Control (RBAC)</span></div><p class="srv-txt">Dedicated password-protected Admin Mode to upload or delete policies while keeping User Mode clean and tamper-proof.</p></div>'
            '<div class="srv-card c-emerald"><div class="srv-top"><span class="srv-ico">🎙️</span><span class="srv-name">Hands-Free Voice Support</span></div><p class="srv-txt">Real-time browser voice recognition lets customers speak their queries naturally alongside standard text chat.</p></div>'
            '</div>'
        )
        st.markdown(CAPABILITIES_HTML, unsafe_allow_html=True)

        st.markdown('<div class="sec-heading">⭐ What Users Say About This Platform</div>', unsafe_allow_html=True)
        FEEDBACK_HTML = (
            '<div class="rev-grid">'
            '<div class="rev-card"><div class="rev-stars">★★★★★</div><p class="rev-quote">"Zero hallucination and pinpoint accuracy! Every loan fee and UPI limit comes directly with the exact policy section and page number. Feels like talking to an expert support desk."</p><p class="rev-user">— Vipra Sharma</p></div>'
            '<div class="rev-card"><div class="rev-stars">★★★★★</div><p class="rev-quote">"Even when I asked two different questions together about credit card lounge access and forex markup, the multi-query engine answered both cleanly without missing a single detail."</p><p class="rev-user">— Priya Verma</p></div>'
            '<div class="rev-card"><div class="rev-stars">★★★★★</div><p class="rev-quote">"Super clean interface, smooth voice input, and instant refusal whenever something is outside the policy documents. Truly reliable FinTech AI engineering."</p><p class="rev-user">— Rohan Mehta</p></div>'
            '</div>'
        )
        st.markdown(FEEDBACK_HTML, unsafe_allow_html=True)

FOOTER_HTML = (
    '<div class="dev-footer">'
    '<div class="dev-badge">🤝 Connect & Collaborate</div>'
    '<div class="dev-title">Always open for your suggestions</div>'
    '<div class="dev-name">Developer: Nikhil Sharma</div>'
    '<div class="contact-links">'
    '<a class="c-btn btn-phone" href="tel:+918218003021">📞 +91 8218003021</a>'
    '<a class="c-btn btn-mail" href="mailto:nsharma.mit21@gmail.com">✉️ nsharma.mit21@gmail.com</a>'
    '<a class="c-btn btn-linkedin" href="https://www.linkedin.com/in/nikhil-sharma-298744250" target="_blank">🔗 Follow me on LinkedIn</a>'
    '</div>'
    '<div class="dev-sub">AI-Powered FinTech Customer Support System • Engineered with Multi-Stage Hybrid RAG & Grounded Citations</div>'
    '</div>'
)
st.markdown(FOOTER_HTML, unsafe_allow_html=True)
