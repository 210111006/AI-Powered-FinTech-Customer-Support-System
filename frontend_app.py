import requests
import streamlit as st

API_BASE_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Enterprise Hybrid RAG System",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Enterprise Hybrid RAG System")
st.caption(
    "Multi-Stage Retrieval (FAISS + BM25 + Cross-Encoder Reranking) with"
    " Role-Based Knowledge Management & Source Citations"
)

if "is_admin" not in st.session_state:
    st.session_state.is_admin = False
if "admin_password" not in st.session_state:
    st.session_state.admin_password = ""

# --- SIDEBAR: Role-Based Access (Employee View vs. Admin Panel) ---
with st.sidebar:
    st.header("🔐 Access Control")

    if not st.session_state.is_admin:
        st.info("Current Mode: **Employee (Read & Query Only)**")
        pwd_input = st.text_input(
            "Admin Password (to manage documents)", type="password"
        )
        if st.button("Login as Admin", use_container_width=True):
            res = requests.post(
                f"{API_BASE_URL}/verify-admin",
                headers={"x-admin-password": pwd_input},
            )
            if res.status_code == 200:
                st.session_state.is_admin = True
                st.session_state.admin_password = pwd_input
                st.rerun()
            else:
                st.error("❌ Incorrect Admin Password")
    else:
        st.success("Current Mode: **Admin (Full Control)**")
        if st.button("Logout Admin", use_container_width=True):
            st.session_state.is_admin = False
            st.session_state.admin_password = ""
            st.rerun()

        st.divider()
        st.subheader("📂 Upload Documents (Admin)")
        uploaded_files = st.file_uploader(
            "Choose PDF, DOCX, or TXT files",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
        )

        if st.button(
            "Upload & Index Documents", type="primary", use_container_width=True
        ):
            if uploaded_files:
                with st.spinner("Processing documents & updating vector store..."):
                    files_payload = [
                        ("files", (f.name, f.getvalue(), f.type))
                        for f in uploaded_files
                    ]
                    res = requests.post(
                        f"{API_BASE_URL}/upload",
                        files=files_payload,
                        headers={
                            "x-admin-password": st.session_state.admin_password
                        },
                    )
                    if res.status_code == 200:
                        data = res.json()
                        st.success(data["message"])
                        for item in data["details"]:
                            st.write(
                                f"✅ **{item['filename']}** —"
                                f" {item['chunks_indexed']} chunks indexed"
                            )
                        st.rerun()
                    else:
                        st.error(f"Upload failed: {res.text}")
            else:
                st.warning("Please select at least one file first.")

    st.divider()
    st.subheader("📚 Active Documents")
    try:
        health = requests.get(f"{API_BASE_URL}/").json()
        docs = health.get("indexed_documents", [])
        if docs:
            for d in docs:
                if st.session_state.is_admin:
                    col1, col2 = st.columns([4, 1])
                    col1.markdown(f"📄 `{d}`")
                    if col2.button("🗑️", key=f"del_{d}", help=f"Delete {d}"):
                        del_res = requests.post(
                            f"{API_BASE_URL}/delete",
                            json={"filename": d},
                            headers={
                                "x-admin-password": (
                                    st.session_state.admin_password
                                )
                            },
                        )
                        if del_res.status_code == 200:
                            st.rerun()
                        else:
                            st.error(f"Delete failed: {del_res.text}")

                else:
                    st.markdown(f"📄 `{d}`")
            st.info(f"Total Knowledge Chunks: **{health.get('total_chunks', 0)}**")
        else:
            st.write("No documents available yet.")
    except Exception:
        st.error("⚠️ FastAPI Backend is offline! Start uvicorn first.")

# --- MAIN CHAT INTERFACE (Available to All Employees & Admin) ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("📌 View Sources Cited"):
                for src in message["sources"]:
                    st.write(f"- {src}")

if prompt := st.chat_input("Ask a question from the company knowledge base..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base & generating answer..."):
            try:
                response = requests.post(
                    f"{API_BASE_URL}/ask", json={"question": prompt}
                )
                if response.status_code == 200:
                    result = response.json()
                    answer = result["answer"]
                    sources = result.get("sources", [])

                    st.markdown(answer)
                    if sources:
                        with st.expander("📌 View Sources Cited"):
                            for src in sources:
                                st.write(f"- {src}")

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    })
                else:
                    st.error(f"Error: {response.text}")
            except Exception as e:
                st.error(f"Could not reach backend server: {e}")
