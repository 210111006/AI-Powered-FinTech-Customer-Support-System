import os, pickle, faiss, fitz, numpy as np
from docx import Document as DocxDocument
from dotenv import load_dotenv
from groq import Groq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from rapidocr_onnxruntime import RapidOCR
from sentence_transformers import CrossEncoder, SentenceTransformer

load_dotenv()

class EnterpriseRAGEngine:
    def __init__(self, store_dir="vector_store", data_dir="Data"):
        self.store_dir, self.data_dir = store_dir, data_dir
        self.index_path = os.path.join(store_dir, "faiss_index.bin")
        self.meta_path = os.path.join(store_dir, "metadata.pkl")
        os.makedirs(store_dir, exist_ok=True)
        self.embed_model = SentenceTransformer("all-MiniLM-L6-v2")
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.ocr_engine = RapidOCR()
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            try:
                import streamlit as st
                api_key = st.secrets.get("GROQ_API_KEY")
            except Exception:
                pass
        self.client = Groq(api_key=api_key)
        self.chunks, self.index, self.bm25 = [], None, None
        self._load_or_init_store()
        self.sync_data_directory()

    def _chat_completion(self, messages, temperature=0.1):
        for model_name in ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-120b"]:
            try:
                return self.client.chat.completions.create(model=model_name, messages=messages, temperature=temperature)
            except Exception:
                continue
        return None

    def _load_or_init_store(self):
        if os.path.exists(self.index_path) and os.path.exists(self.meta_path):
            self.index = faiss.read_index(self.index_path)
            with open(self.meta_path, "rb") as f:
                self.chunks = pickle.load(f)
            self._rebuild_bm25()
        else:
            self.index = faiss.IndexFlatL2(384)
            self.chunks = []

    def sync_data_directory(self):
        if not os.path.exists(self.data_dir):
            return
        indexed = {c["source"] for c in self.chunks}
        for fname in sorted(os.listdir(self.data_dir)):
            if fname.lower().endswith((".pdf", ".docx", ".txt")) and fname not in indexed:
                self.ingest_document(os.path.join(self.data_dir, fname), fname)

    def _rebuild_bm25(self):
        self.bm25 = BM25Okapi([c["text"].lower().split() for c in self.chunks]) if self.chunks else None

    def _save_store(self):
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "wb") as f:
            pickle.dump(self.chunks, f)

    def _clean_text(self, text):
        return text.replace("■", "₹").replace("\x00", "").strip()

    def _ocr_with_layout(self, img_bytes):
        res, _ = self.ocr_engine(img_bytes)
        if not res:
            return ""
        items = sorted([((b[0][1] + b[2][1]) / 2.0, b[0][0], t) for b, t, _ in res], key=lambda x: x[0])
        rows, cur = [], [items[0]]
        for it in items[1:]:
            if abs(it[0] - cur[-1][0]) <= 18:
                cur.append(it)
            else:
                rows.append(cur)
                cur = [it]
        rows.append(cur)
        return "\n".join([" | ".join([w[2] for w in sorted(r, key=lambda x: x[1])]) for r in rows])

    def _extract_pages(self, file_path, filename):
        ext = os.path.splitext(filename)[1].lower()
        out = []
        if ext == ".pdf":
            reader, pdf_doc = PdfReader(file_path), fitz.open(file_path)
            for i, page in enumerate(reader.pages):
                txt = self._clean_text(page.extract_text() or "")
                if len(txt) < 20:
                    txt = self._clean_text(self._ocr_with_layout(pdf_doc[i].get_pixmap(dpi=250).tobytes("png")))
                if txt:
                    out.append({"text": f"Document Name: {filename} | Page {i+1}\n{txt}", "page": i + 1})
            pdf_doc.close()
        elif ext == ".docx":
            doc = DocxDocument(file_path)
            txt = self._clean_text("\n".join([p.text for p in doc.paragraphs if p.text.strip()]))
            if txt:
                out.append({"text": f"Document Name: {filename}\n{txt}", "page": 1})
        elif ext == ".txt":
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                txt = self._clean_text(f.read())
            if txt:
                out.append({"text": f"Document Name: {filename}\n{txt}", "page": 1})
        return out
    def ingest_document(self, file_path, filename):
        pages = self._extract_pages(file_path, filename)
        splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)
        new_chunks = [{"text": ct, "source": filename, "page": it["page"]} for it in pages for ct in splitter.split_text(it["text"])]
        if not new_chunks:
            return 0
        if filename in {c["source"] for c in self.chunks}:
            self.chunks = [c for c in self.chunks if c["source"] != filename] + new_chunks
            emb = np.array(self.embed_model.encode([c["text"] for c in self.chunks])).astype("float32")
            self.index = faiss.IndexFlatL2(384)
            self.index.add(emb)
        else:
            emb = np.array(self.embed_model.encode([c["text"] for c in new_chunks])).astype("float32")
            self.index.add(emb)
            self.chunks.extend(new_chunks)
        self._rebuild_bm25()
        self._save_store()
        return len(new_chunks)

    def hybrid_search(self, query, top_k=4):
        if not self.chunks:
            return []
        k = min(15, len(self.chunks))
        _, v_idx = self.index.search(np.array(self.embed_model.encode([query])).astype("float32"), k=k)
        b_idx = np.argsort(self.bm25.get_scores(query.lower().split()))[::-1][:k]
        cands = [self.chunks[i] for i in set(v_idx[0].tolist()).union(set(b_idx.tolist()))]
        scores = self.reranker.predict([[query, c["text"]] for c in cands])
        ranked = sorted(zip(cands, scores), key=lambda x: x[1], reverse=True)
        return [{**c, "confidence": round(float(1 / (1 + np.exp(-s))) * 100, 1)} for c, s in ranked[:top_k]]

    def _decompose_query(self, query):
        res = self._chat_completion([{"role": "user", "content": f"Break this FinTech support question into 1-3 simple search queries, one per line:\n{query}"}], temperature=0.0)
        if not res:
            return [query]
        lines = [l.strip("-•1234567890. ") for l in res.choices[0].message.content.strip().splitlines() if l.strip()]
        return lines[:3] if lines else [query]

    def ask(self, query, chat_history=None):
        if not self.chunks:
            return "No financial policy documents are loaded yet.", [], 0.0
        uniq = {}
        for sq in self._decompose_query(query):
            for c in self.hybrid_search(sq, top_k=3):
                key = (c["source"], c["page"], c["text"][:60])
                if key not in uniq or c["confidence"] > uniq[key]["confidence"]:
                    uniq[key] = c
        top = sorted(uniq.values(), key=lambda x: x["confidence"], reverse=True)[:5]
        max_conf = top[0]["confidence"] if top else 0.0
        ctx, cand_src = "", set()
        for c in top:
            lbl = f"{c['source']} (Page {c['page']})"
            ctx += f"\nSource: {lbl}\n{c['text']}\n"
            cand_src.add(lbl)
        hist = "\nRecent Chat:\n" + "\n".join([f"{m['role']}: {m['content']}" for m in chat_history[-4:]]) if chat_history else ""
        sys_p = (
            "You are an official AI-Powered FinTech Customer Support Assistant for FinBase. Follow this 3-tier rule strictly:\n"
            "1. COMPANY-SPECIFIC POLICIES & NUMBERS: For any question about FinBase policies, loans, cards, savings, FDs, UPI limits, fees, or eligibility, answer strictly using ONLY the provided context in clear, polite English. Use ₹ for currency and mention exact Policy Name and Section numbers when available. End with a new line: USED_SOURCES: <comma-separated exact source labels used>\n"
            "2. GENERAL FINTECH & BANKING CONCEPTS: If the user greets you or asks a general educational concept (e.g., 'What is FinTech?', 'What is CIBIL?', 'What is GST on loans?', 'What is TDS?', 'What is KYC?'), provide a clear, accurate explanation of the financial concept, and briefly mention how it relates to FinBase support. Do NOT attach USED_SOURCES for general definitions.\n"
            "3. UNSUPPORTED COMPANY SERVICES / MISSING POLICY DATA: If the user asks about a specific FinBase product, rate, or service that is NOT present in the context (e.g., home loans in London, unsupported schemes), reply strictly with: 'I could not find this information in the provided FinBase knowledge base.'"
        )
        res = self._chat_completion([{"role": "system", "content": sys_p}, {"role": "user", "content": f"{hist}\n\nContext:\n{ctx}\n\nQuestion: {query}"}], temperature=0.1)
        if not res:
            return "Our support desk is experiencing high traffic right now. Please wait 10 seconds and ask again.", [], 0.0
        raw = res.choices[0].message.content.strip()
        if "I could not find this information" in raw:
            return "I could not find this information in the provided FinBase knowledge base.", [], max_conf
        used = []
        if "USED_SOURCES:" in raw:
            ans, cited = raw.split("USED_SOURCES:")[0].strip(), raw.split("USED_SOURCES:")[1].strip()
            used = [s for s in cand_src if s in cited]
        else:
            ans = raw
        return ans, sorted(used), max_conf

    def get_indexed_documents(self):
        return sorted(list({c["source"] for c in self.chunks}))

    def delete_document(self, filename):
        if filename not in {c["source"] for c in self.chunks}:
            return False
        self.chunks = [c for c in self.chunks if c["source"] != filename]
        self.index = faiss.IndexFlatL2(384)
        if self.chunks:
            self.index.add(np.array(self.embed_model.encode([c["text"] for c in self.chunks])).astype("float32"))
        self._rebuild_bm25()
        self._save_store()
        return True

    def transcribe_audio(self, audio_bytes):
        return self.client.audio.transcriptions.create(
            file=("query.wav", audio_bytes),
            model="whisper-large-v3-turbo",
            response_format="text",
        ).strip()
