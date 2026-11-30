import os
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from groq import Groq

load_dotenv()

st.set_page_config(
    page_title="DocuMind AI | Enterprise Document Intelligence",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 50%, #2563EB 100%);
        padding: 1.8rem 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px -5px rgba(37, 99, 235, 0.25);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.15);
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        margin-bottom: 0.6rem;
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .hero-banner p {
        margin: 0.4rem 0 0 0;
        font-size: 0.95rem;
        color: #E2E8F0;
    }

    .metric-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
    }
    .metric-label {
        font-size: 0.8rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 600;
    }
    .metric-value {
        font-size: 1.35rem;
        font-weight: 700;
        color: #3B82F6;
        margin-top: 0.2rem;
    }

    .empty-state {
        border: 2px dashed rgba(59, 130, 246, 0.4);
        border-radius: 16px;
        padding: 3rem 2rem;
        text-align: center;
        background: rgba(59, 130, 246, 0.03);
        margin-top: 1rem;
    }
    .empty-state h3 {
        margin-bottom: 0.5rem;
        font-weight: 600;
    }
    .empty-state p {
        color: #64748B;
        font-size: 0.95rem;
    }

    .stButton>button {
        width: 100%;
        border-radius: 10px;
        font-weight: 600;
        padding: 0.5rem 1rem;
        transition: all 0.2s ease;
    }
    .stButton>button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.2);
    }

    .stChatMessage {
        border-radius: 12px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.75rem;
        border: 1px solid rgba(148, 163, 184, 0.15);
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero-banner">
    <div class="hero-badge">⚡ RAG-Powered AI Workspace</div>
    <h1>✨ DocuMind AI — Intelligent Document Assistant</h1>
    <p>Transform static PDFs into interactive knowledge bases. Ask questions, verify sources, and extract insights in seconds.</p>
</div>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def load_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")

def get_pdf_data(pdf_file):
    text = ""
    reader = PdfReader(pdf_file)
    num_pages = len(reader.pages)
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"
    return text, num_pages

def get_text_chunks(text, chunk_size=1000, overlap=200):
    chunks = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += step
    return chunks

def encode_chunks_with_progress(chunks, embedder, progress_bar, status_text, batch_size=32):
    all_embeddings = []
    total = len(chunks)
    for i in range(0, total, batch_size):
        batch = chunks[i:i + batch_size]
        batch_emb = embedder.encode(batch)
        all_embeddings.append(batch_emb)
        done = min(i + batch_size, total)
        pct = 70 + int((done / max(1, total)) * 25)
        progress_bar.progress(min(pct, 95))
        status_text.caption(f"⚙️ Generating embeddings... {pct}% ({done}/{total} chunks)")
    return np.vstack(all_embeddings)

def find_relevant_chunks(question, chunks, chunk_embeddings, embedder, top_k=3):
    q_embedding = embedder.encode(question)
    denom = (np.linalg.norm(chunk_embeddings, axis=1) * np.linalg.norm(q_embedding)) + 1e-10
    similarities = np.dot(chunk_embeddings, q_embedding) / denom
    top_k = min(top_k, len(chunks))
    top_indices = np.argsort(similarities)[-top_k:][::-1]
    return [(chunks[i], float(similarities[i])) for i in top_indices]

def ask_groq(context, question, groq_api_key, model_name):
    client = Groq(api_key=groq_api_key)
    prompt = f"""
    Answer the user's question clearly, structured with bullet points where helpful, based strictly on the provided context.
    If the answer is not present in the context, state: "I could not find this information in the uploaded document."
    Do not fabricate information outside the context.

    Context:
    {context}

    Question:
    {question}
    """
    chat_completion = client.chat.completions.create(
        messages=[
            {"role": "system", "content": "You are an enterprise-grade AI document analyst."},
            {"role": "user", "content": prompt}
        ],
        model=model_name,
        temperature=0.2,
    )
    return chat_completion.choices[0].message.content

def render_sources(sources):
    if not sources:
        return
    with st.expander("🔍 View Retrieved Document Sources"):
        for idx, (src_text, score) in enumerate(sources, 1):
            st.markdown(f"**Source {idx}** *(Relevance Score: {score:.2f})*")
            st.caption(src_text)
            if idx < len(sources):
                st.divider()

for key, default in {
    "chunks": None,
    "embeddings": None,
    "messages": [],
    "doc_stats": None,
    "quick_prompt": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.markdown("### ⚙️ Control Panel")
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        api_key = st.text_input("Groq API Key", type="password", placeholder="gsk_...")
    else:
        st.success("🟢 API Key Connected")

    selected_model = st.selectbox(
        "AI Model",
        ["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
        index=0,
        help="120B is best for deep reasoning; 20B is ultra-fast."
    )

    st.markdown("---")
    st.markdown("### 📂 Knowledge Source")
    uploaded_file = st.file_uploader("Upload PDF Document", type=["pdf"])
    process_btn = st.button("🚀 Index Document", type="primary")
    progress_slot = st.empty()
    status_slot = st.empty()
    note_slot = st.empty()

    if st.session_state.messages:
        st.markdown("---")
        if st.button("🗑️ Reset Conversation"):
            st.session_state.messages = []
            st.rerun()

    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; padding: 1rem 0.8rem; background: rgba(59, 130, 246, 0.06); border-radius: 12px; border: 1px solid rgba(59, 130, 246, 0.25);">
        <p style="margin: 0 0 0.7rem 0; font-size: 0.8rem; color: #94A3B8; letter-spacing: 0.03em;">
            GENERATED & BUILT BY<br>
            <strong style="color: #3B82F6; font-size: 1rem;">M. Zain Khan</strong>
        </p>
        <div style="display: flex; justify-content: center; gap: 10px;">
            <a href="https://www.linkedin.com/in/m-zainkhan/" target="_blank" style="display: inline-flex; align-items: center; gap: 6px; background-color: #0077B5; color: white; padding: 6px 12px; border-radius: 8px; text-decoration: none; font-size: 0.82rem; font-weight: 600;">
                <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" fill="currentColor" viewBox="0 0 24 24">
                    <path d="M19 0h-14c-2.761 0-5 2.239-5 5v14c0 2.761 2.239 5 5 5h14c2.762 0 5-2.239 5-5v-14c0-2.761-2.238-5-5-5zm-11 19h-3v-11h3v11zm-1.5-12.268c-.966 0-1.75-.79-1.75-1.764s.784-1.764 1.75-1.764 1.75.79 1.75 1.764-.783 1.764-1.75 1.764zm13.5 12.268h-3v-5.604c0-3.368-4-3.113-4 0v5.604h-3v-11h3v1.765c1.396-2.586 7-2.777 7 2.476v6.759z"/>
                </svg>
                LinkedIn
            </a>
            <a href="https://github.com/Zain-Khan-AI" target="_blank" style="display: inline-flex; align-items: center; gap: 6px; background-color: #24292F; color: white; padding: 6px 12px; border-radius: 8px; text-decoration: none; font-size: 0.82rem; font-weight: 600; border: 1px solid rgba(255,255,255,0.15);">
                <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" fill="currentColor" viewBox="0 0 16 16">
                    <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.012 8.012 0 0 0 16 8c0-4.42-3.58-8-8-8z"/>
                </svg>
                GitHub
            </a>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("Powered by Python • Groq LPU • Streamlit")

if process_btn:
    if not uploaded_file:
        st.sidebar.error("⚠️ Please upload a PDF file first.")
    elif not api_key:
        st.sidebar.error("⚠️ Please enter your Groq API Key.")
    else:
        progress_bar = progress_slot.progress(5)
        status_slot.caption("📄 Extracting text from PDF... 5%")
        note_slot.info("⏳ This may take a while depending on document size and first-time model setup.")

        raw_text, num_pages = get_pdf_data(uploaded_file)
        progress_bar.progress(25)
        status_slot.caption(f"📑 Read {num_pages} pages... 25%")

        if not raw_text.strip():
            progress_slot.empty()
            status_slot.empty()
            note_slot.empty()
            st.sidebar.error("❌ No readable text found in this PDF.")
        else:
            chunks = get_text_chunks(raw_text)
            progress_bar.progress(40)
            status_slot.caption(f"✂️ Split into {len(chunks)} chunks... 40%")

            progress_bar.progress(55)
            status_slot.caption("🧠 Preparing embedding model... 55%")
            note_slot.info("⏳ This may take a while on first load while the embedding model initializes.")
            embedder = load_embedder()
            note_slot.empty()

            progress_bar.progress(70)
            status_slot.caption("⚙️ Generating embeddings... 70%")
            embeddings = encode_chunks_with_progress(
                chunks, embedder, progress_bar, status_slot, batch_size=32
            )

            progress_bar.progress(100)
            status_slot.caption("✅ Indexing complete... 100%")

            st.session_state.chunks = chunks
            st.session_state.embeddings = embeddings
            st.session_state.doc_stats = {
                "name": uploaded_file.name,
                "pages": num_pages,
                "chunks": len(chunks)
            }
            st.session_state.messages = [
                {
                    "role": "assistant",
                    "content": f"✅ **{uploaded_file.name}** has been indexed ({num_pages} pages, {len(chunks)} searchable sections). What would you like to know?",
                    "sources": []
                }
            ]
            st.rerun()

if st.session_state.chunks is not None:
    stats = st.session_state.doc_stats

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">📄 Active File</div>
            <div class="metric-value" style="font-size: 1.05rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">{stats['name']}</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">📑 Pages & Chunks</div>
            <div class="metric-value">{stats['pages']} Pages • {stats['chunks']} Chunks</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">🧠 Inference Engine</div>
            <div class="metric-value" style="font-size: 1.05rem;">{selected_model.split('/')[-1]}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if len(st.session_state.messages) == 1:
        st.markdown("**💡 Suggested Questions:**")
        q_col1, q_col2, q_col3 = st.columns(3)
        if q_col1.button("📝 Summarize this document"):
            st.session_state.quick_prompt = "Provide a comprehensive summary of this document."
        if q_col2.button("🎯 Extract key takeaways"):
            st.session_state.quick_prompt = "What are the most important key takeaways and conclusions?"
        if q_col3.button("📊 List main topics covered"):
            st.session_state.quick_prompt = "List all the main topics and sections covered in this document."

    for message in st.session_state.messages:
        avatar = "🧑" if message["role"] == "user" else "🤖"
        with st.chat_message(message["role"], avatar=avatar):
            st.markdown(message["content"])
            render_sources(message.get("sources"))

    user_input = st.chat_input("Ask a question about your document...")
    if st.session_state.quick_prompt:
        user_input = st.session_state.quick_prompt
        st.session_state.quick_prompt = None

    if user_input:
        if not api_key:
            st.error("⚠️ Groq API Key is missing.")
        else:
            st.session_state.messages.append({"role": "user", "content": user_input})
            with st.chat_message("user", avatar="🧑"):
                st.markdown(user_input)

            with st.chat_message("assistant", avatar="🤖"):
                with st.spinner("Analyzing document context..."):
                    try:
                        embedder = load_embedder()
                        relevant_items = find_relevant_chunks(
                            user_input,
                            st.session_state.chunks,
                            st.session_state.embeddings,
                            embedder
                        )
                        context = "\n\n".join([item[0] for item in relevant_items])
                        answer = ask_groq(context, user_input, api_key, selected_model)

                        st.markdown(answer)
                        render_sources(relevant_items)

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": relevant_items
                        })
                    except Exception as e:
                        st.error(f"An error occurred: {str(e)}")
else:
    st.markdown("""
    <div class="empty-state">
        <h3>📂 No Document Loaded Yet</h3>
        <p>Upload a PDF file from the left sidebar and click <b>🚀 Index Document</b> to activate your AI workspace.</p>
    </div>
    """, unsafe_allow_html=True)
