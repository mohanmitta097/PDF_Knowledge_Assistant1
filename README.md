# PDF Knowledge Assistant (RAG)

A lightweight **Retrieval-Augmented Generation (RAG)** web application built for the **GiftAbled Foundation Final Exit Assessment (Section D – Option 1)**.

## Features
- Upload any text-based PDF document
- Extract text page-by-page while preserving page numbers as metadata
- Chunk text with overlap using LangChain (`RecursiveCharacterTextSplitter`)
- Generate semantic embeddings with Google Gemini (`models/text-embedding-004`)
- Index and search chunks locally using **FAISS**
- Answer user questions strictly from retrieved PDF content with page citations
- Refuse unsupported questions instead of hallucinating

## Folder Structure
```text
PDF_Knowledge_Assistant/
├── source_code/
│   └── app.py
├── Architecture_Diagram/
│   └── architecture.txt
├── Screenshots/
│   └── README.txt
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Quick Start (Local Execution)
1. **Create a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure your API key:**
   - Copy `.env.example` to `.env` and add your `GOOGLE_API_KEY`, **or**
   - Paste your Gemini API key directly into the Streamlit sidebar when running the app.
4. **Run the app:**
   ```bash
   streamlit run source_code/app.py
   ```

## Uploading to GitHub
```bash
git init
git add .
git commit -m "Initial commit: PDF Knowledge Assistant (RAG)"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

## Note on Security
Never commit your `.env` file or real API keys to GitHub. The included `.gitignore` excludes `.env` automatically.
