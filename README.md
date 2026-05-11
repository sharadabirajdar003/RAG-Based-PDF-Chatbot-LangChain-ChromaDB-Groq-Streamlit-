# Project 1 — RAG Chatbot

Chat with any PDF using LangChain + ChromaDB + Groq (free LLM API) + Streamlit.

## What it does
- Upload any PDF via the browser UI
- It chunks the PDF, embeds it locally (no extra API key), stores in ChromaDB
- You ask questions — it retrieves the 4 most relevant chunks and answers via Llama3 on Groq
- Shows which pages the answer came from

---

## How to run in VS Code

### Step 1 — Open the folder in VS Code
```
File → Open Folder → select project1_rag
```

### Step 2 — Open the terminal in VS Code
```
Terminal → New Terminal   (or Ctrl + ` )
```

### Step 3 — Create a virtual environment
```bash
python -m venv venv
```

### Step 4 — Activate the virtual environment
**Windows:**
```bash
venv\Scripts\activate
```
**Mac / Linux:**
```bash
source venv/bin/activate
```
You should see `(venv)` appear in the terminal prompt.

### Step 5 — Install dependencies
```bash
pip install -r requirements.txt
```
This takes 2–3 minutes the first time (downloads the embedding model).

### Step 6 — Get your free Groq API key
1. Go to https://console.groq.com
2. Sign up (free, no credit card)
3. Click "API Keys" → Create key → copy it

### Step 7 — Set your API key (optional but cleaner)
**Windows:**
```bash
set GROQ_API_KEY=your_key_here
```
**Mac / Linux:**
```bash
export GROQ_API_KEY=your_key_here
```
(If you skip this, the app will ask for it in the browser UI)

### Step 8 — Run the app
```bash
streamlit run app.py
```

Your browser will open automatically at http://localhost:8501

---

## Usage
1. Upload any PDF (resume, research paper, textbook chapter, etc.)
2. Wait ~10 seconds for indexing
3. Type your question and press Enter

## Folder structure
```
project1_rag/
├── app.py            ← main application
├── requirements.txt  ← all dependencies
└── README.md         ← this file
```
