---
title: Arabic Document Chatbot
emoji: 🇸🇦
colorFrom: green
colorTo: yellow
sdk: streamlit
sdk_version: 1.32.0
app_file: app.py
pinned: false
---

# 🇸🇦 Arabic Document Chatbot

A bilingual Retrieval-Augmented Generation (RAG) chatbot that lets you upload an Arabic PDF and chat with it in **Arabic or English**. Built to deeply understand RAG architecture — not just ship a demo, but to hit real engineering problems (corrupted Arabic text extraction, cross-lingual retrieval failures, OCR reliability) and document how each one was diagnosed and solved.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ Features

- 📄 **Upload an Arabic PDF** and chat with its contents
- 🌐 **Bilingual support** — ask in Arabic or English, answers stay grounded in the source document either way
- 🧠 **Conversation memory** — follow-up questions like *"what about that?"* work correctly, even with informal phrasing
- 🔍 **Source transparency** — every answer shows exactly which document chunks it came from
- 🛡️ **Grounded answers** — the model is explicitly instructed not to fill gaps with outside knowledge

---

## 🎬 Demo

**Live app:** [https://huggingface.co/spaces/Ashabk/arabic-rag-chatbot](https://huggingface.co/spaces/Ashabk/arabic-rag-chatbot)

| Arabic | English |
|---|---|
| `ما هي رؤية 2030؟` | `What is Vision 2030?` |
| Right-to-left, native Arabic answer | Clear English answer, same source grounding |

---

## 🏗️ How it works

```
 ┌─────────────┐
 │  Upload PDF │
 └──────┬──────┘
        ▼
 ┌─────────────────────┐
 │  OCR (Tesseract)     │  ← reads the PDF visually, page by page
 └──────┬───────────────┘
        ▼
 ┌─────────────────────┐
 │  Chunking            │  ← splits text into overlapping ~500-char pieces
 └──────┬───────────────┘
        ▼
 ┌─────────────────────┐
 │  AraBERT Embeddings  │  ← converts each chunk into a 768-dim vector
 └──────┬───────────────┘
        ▼
 ┌─────────────────────┐
 │  ChromaDB             │  ← stores vectors for fast similarity search
 └──────┬───────────────┘
        ▼
   User asks a question (Arabic or English)
        │
        ▼ (if English) ── translate query to Arabic first
        ▼
 ┌─────────────────────┐
 │  Vector Search        │  ← retrieves top-3 most relevant chunks
 └──────┬───────────────┘
        ▼
 ┌─────────────────────────────┐
 │  Llama 3.3 (via Groq)        │  ← generates the grounded answer,
 │  + recent chat history        │     aware of conversation context
 │  + rolling summary             │
 └──────┬───────────────────────┘
        ▼
   Answer + source chunks shown in chat UI
```

---

## 🧰 Tech Stack

| Layer | Technology |
|---|---|
| UI | [Streamlit](https://streamlit.io) (Docker deployment) |
| OCR | [Tesseract](https://github.com/tesseract-ocr/tesseract) + `pdf2image` |
| Embeddings | [`Arabic-Triplet-Matryoshka-V2`](https://huggingface.co/Omartificial-Intelligence-Space/Arabic-Triplet-Matryoshka-V2) (AraBERT, fine-tuned for semantic similarity) |
| Vector Store | [ChromaDB](https://www.trychroma.com/) |
| LLM | Llama 3.3 70B via [Groq](https://groq.com) |
| Chunking | LangChain `RecursiveCharacterTextSplitter` |
| Deployment | Hugging Face Spaces (Docker + Streamlit template) |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) — **install with the Arabic language pack selected**
- [Poppler](https://github.com/oschwartz10612/poppler-windows/releases) (Windows) or `poppler-utils` (Mac/Linux)
- A free [Groq API key](https://console.groq.com)

### Installation

```bash
git clone https://github.com/<your-username>/arabic-rag-chatbot.git
cd arabic-rag-chatbot

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
TESSERACT_PATH=C:\Program Files\Tesseract-OCR\tesseract.exe
POPPLER_PATH=C:\path\to\poppler\Library\bin
```

> 💡 On Mac/Linux, `TESSERACT_PATH` and `POPPLER_PATH` are usually just `tesseract` and the output of `brew --prefix poppler`/bin — check your install location. On Linux-based deployments (like this project's Hugging Face Space), these are installed system-wide via the `Dockerfile` and no path configuration is needed at all.

### Run it

```bash
streamlit run app.py
```

A sample document is included at `data/vision2030.pdf` for quick testing.

---

## 🔧 Engineering decisions & honest tradeoffs

This is the part of the README that actually matters. Building and deploying this surfaced several real problems — here's what they were and how each was diagnosed and resolved.

<details>
<summary><strong>Why OCR for every PDF, instead of fast text extraction?</strong></summary>

<br>

The first real-world PDF I tested (Saudi Vision 2030's official document) has Arabic text embedded with non-standard font encoding. Direct extraction via `pypdf`/`pdfplumber` produced **two different corruption patterns** depending on the extraction path — sometimes character-level noise, sometimes the text came out fully mirror-reversed (a classic bidirectional-text bug).

I built a heuristic detector to catch corrupted text and fall back to OCR only when needed. Testing proved the corruption was inconsistent enough that a single heuristic couldn't reliably catch every case. Rather than keep patching a fragile detector, I made the call to **always use OCR** — slower, but the only method proven reliable across every test.

</details>

<details>
<summary><strong>Why translate the question, not the documents?</strong></summary>

<br>

Early testing showed an English question like *"What is Saudi Arabia's plan for Aramco?"* sometimes failed to retrieve the correct chunks from the all-Arabic vector store — diagnosed by directly inspecting the top-10 search results and confirming the correct chunk simply wasn't ranking at all. This was a **language-mismatch problem in the embedding space**, not a relevance-ranking problem.

The fix: translate the English query into Arabic *before* embedding it, so the query and the documents share the same vector space. Verified working by re-running the exact same failing query after the fix.

</details>

<details>
<summary><strong>Why Groq/Llama instead of ALLaM (SDAIA's Arabic LLM)?</strong></summary>

<br>

I evaluated ALLaM specifically — it's purpose-built for Arabic by IBM and SDAIA, a natural fit for this project. At the time of building, it wasn't reliably served on HuggingFace's free Inference API. Rather than build a demo around an unreliable dependency that could fail live, I used Groq's Llama 3.3, which handles Arabic context competently and is fast and stable.

</details>

<details>
<summary><strong>Known limitation: Arabic-only OCR</strong></summary>

<br>

OCR is hardcoded to use Tesseract's Arabic language model (`lang='ara'`), since this project is specifically focused on Arabic document understanding. Uploading a non-Arabic PDF (e.g., an English document) will produce garbled OCR output, since Arabic character recognition is being forced onto a different script. This is a deliberate scope decision, not an oversight — the project is designed and tested specifically for Arabic-language PDFs.

</details>

<details>
<summary><strong>Known limitation: OCR isn't fully deterministic</strong></summary>

<br>

Running OCR on the same PDF twice can produce slightly different results, especially on dense or lower-quality pages — this is a general characteristic of OCR, not specific to this implementation. In testing, one run extracted a paragraph about the NEOM project; a later run on the same file did not. A production version would mitigate this with multi-pass OCR or confidence scoring.

</details>

<details>
<summary><strong>Known limitation: occasional context leakage</strong></summary>

<br>

During testing, the LLM occasionally supplemented answers with general knowledge not present in the retrieved chunks, despite explicit prompt instructions forbidding this. This is a known LLM behavior in RAG systems. The prompts include strong, repeated grounding instructions, but no prompt-only fix is 100% reliable — worth knowing if you're evaluating this kind of system.

</details>

<details>
<summary><strong>Why a hybrid memory system instead of full history or none?</strong></summary>

<br>

Sending the full conversation on every request scales poorly — token cost grows indefinitely. Sending none breaks natural follow-ups. The implemented solution keeps the **last 2 exchanges in full detail** and compresses everything older into a **rolling summary** (itself generated via an LLM call). Tested successfully with informal follow-ups, including a typo'd reference ("the aroma one") that correctly resolved to "Aramco" using conversation context.

</details>

<details>
<summary><strong>Known limitation: vector store doesn't persist across container restarts</strong></summary>

<br>

The deployed version runs in a Docker container on Hugging Face Spaces. ChromaDB stores its data on the container's local filesystem, which is wiped whenever the Space restarts or rebuilds. This means an uploaded document's vector store only persists for the lifetime of that container session — re-uploading after a restart is expected. A production version would use external persistent storage (e.g., a mounted volume or hosted vector database) to survive restarts.

</details>

<details>
<summary><strong>Deployment note: XSRF/CORS configuration for Hugging Face Spaces</strong></summary>

<br>

File uploads initially failed in the deployed Docker environment with a `403 Forbidden` error from Streamlit's upload endpoint. This was caused by Streamlit's default XSRF protection misreading request headers when running behind Hugging Face's reverse proxy. Fixed by explicitly disabling XSRF protection and CORS restrictions in the Streamlit launch command, since Hugging Face's own infrastructure already provides an outer security layer.

</details>

---

## 📁 Project Structure

```
.
├── app.py              # Streamlit UI, session state, chat orchestration
├── pdf_processor.py     # OCR-based extraction and text chunking
├── embeddings.py        # AraBERT embeddings + ChromaDB vector store
├── llm_handler.py        # Groq integration: generation, translation, summarization
├── Dockerfile            # Hugging Face Spaces deployment config (Tesseract, Poppler, Streamlit)
├── requirements.txt
├── data/
│   └── vision2030.pdf   # Sample Arabic document for testing
└── README.md
```

---

## 🔮 What I'd build next

- [ ] Multi-pass OCR with confidence scoring to reduce non-determinism
- [ ] Stricter grounding to further reduce context leakage
- [ ] Persistent vector storage that survives container restarts
- [ ] Multi-document support within a single session
- [ ] Automated tests for the retrieval and translation pipeline
- [ ] ALLaM integration once reliably available via Inference API

---

## 📝 License

MIT — feel free to use this as a reference for your own RAG projects.

---

*Built as a hands-on deep dive into RAG architecture, Arabic NLP, and the debugging that happens when you move from a clean example to a real, messy document — and then again when you move from "works on my machine" to a live deployment.*
