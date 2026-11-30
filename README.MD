# DocuMind AI — PDF Question & Answer App

DocuMind AI is a Python web app built with **Streamlit** and the **Groq API**. It lets you upload any PDF file and ask questions about its content. Instead of reading through long documents manually, you can get direct answers along with the exact text paragraphs used to generate them.

---

## Features

- **Chat with Any PDF:** Upload a PDF, index its text, and ask questions in simple language.
- **Fast Responses:** Uses Groq API (`openai/gpt-oss-120b` and `20b`) so answers appear in seconds.
- **Source Check:** Shows the exact PDF chunks and similarity scores under every answer so you can verify where the information came from.
- **Document Stats:** Displays total pages, text chunks, and the active AI model right after uploading.
- **Chat History & Quick Prompts:** Keeps your previous questions on screen and offers starter buttons for quick summaries.
- **Easy API Setup:** Enter your Groq API key directly in the sidebar without needing extra configuration files.

---

## How It Works

1. **Extract Text:** `PyPDF` reads the uploaded PDF and pulls out all the text page by page.
2. **Split into Chunks:** The text is broken into 1,000-character pieces with a 200-character overlap so sentences don't get cut off mid-thought.
3. **Create Embeddings:** `SentenceTransformers` (`all-MiniLM-L6-v2`) converts each text piece into number vectors.
4. **Find Matches:** When you ask a question, `NumPy` uses Cosine Similarity to find the top 3 closest matching paragraphs from the PDF.
5. **Generate Answer:** Those 3 paragraphs and your question are sent to the Groq API, which writes a clear answer based only on the document.

---

## Tech Stack

- **Python**
- **Streamlit** (UI & Dashboard)
- **Groq API** (LLM Responses)
- **SentenceTransformers** (Text Embeddings)
- **NumPy** (Cosine Similarity Search)
- **PyPDF** (PDF Text Extraction)

---

## How to Run on Your Computer

1. **Clone this repository:**
   ```bash
   git clone https://github.com/Zain-Khan-AI/DocuMind-AI---Intelligent-Document-Assistant
   cd your-repo-name
   ```

2. **Install the required packages:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Start the app:**
   ```bash
   streamlit run app.py
   ```

4. **Use the dashboard:**
   - Paste your **Groq API Key** in the left sidebar.
   - Upload a PDF file and click **Index Document**.
   - Type your question in the chat box at the bottom.

---

## Author

**M. Zain Khan**  
- LinkedIn: [://linkedin.com](https://www.://linkedin.com/)  
- GitHub: [://github.com](https://://github.com)
