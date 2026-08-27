# RAG Pipeline Hands-On — Fully Local Version

## Project structure

```
rag-local-handson/
├── data/
│   └── arunai-aiml-syllabus.pdf   # sample PDF (see note below)
├── make_sample_pdf.py              # regenerates the sample PDF
├── step1_load_and_split.py          # Step 1: load + chunk
├── step2_embed_and_index.py          # Step 2: embed + FAISS index
├── step3_retrieve.py                  # Step 3: similarity search
├── step4_generate.py                   # Step 4: local LLM generation
├── step5_rag_answer.py                  # Step 5: reusable function
├── requirements.txt
└── README.md
```

> **Note on the sample PDF:** `data/arunai-aiml-syllabus.pdf` here is
> a small placeholder I generated so the steps run out of the box.
> Replace it with your real syllabus file (same filename, or update
> the path in `step1_load_and_split.py`) before presenting.

---

## 1. Install Ollama (the local LLM runtime)

Download and install from **https://ollama.com/download** for your
OS (macOS, Windows, or Linux). Then confirm it's installed:

```bash
ollama --version
```

Start the Ollama server (it also auto-starts as a background service
on macOS/Windows after install):

```bash
ollama serve
```

Leave that running in its own terminal tab.

## 2. Pull a local model

In a new terminal:

```bash
ollama pull llama3.1
```

This downloads the model once (a few GB) and caches it locally.
Smaller/faster alternatives if you're on limited hardware or want a
quicker workshop demo: `ollama pull phi3` or `ollama pull qwen2.5:7b`
— just update `LOCAL_MODEL` in `step4_generate.py` to match.

Quick sanity check:

```bash
ollama run llama3.1 "Say hello in one sentence."
```

## 3. Set up the Python environment

```bash
cd rag-local-handson
python3 -m venv rag-lab
source rag-lab/bin/activate        # Windows: rag-lab\Scripts\activate
pip install -r requirements.txt
```

No `OPENAI_API_KEY` needed anywhere in this version.

## 4. (Optional) Regenerate or replace the sample PDF

```bash
python make_sample_pdf.py
```

Or drop your real syllabus PDF into `data/arunai-aiml-syllabus.pdf`.

## 5. Run through the steps, in order

Each step file imports from the previous one, so run them in
sequence — this mirrors presenting the deck slide by slide:

```bash
python step1_load_and_split.py
python step2_embed_and_index.py
python step3_retrieve.py
python step4_generate.py
python step5_rag_answer.py
python step6_agentic_demo.py
```

Expected shape of the output at each step:

- **Step 1**: `N pages -> M chunks`
- **Step 2**: `Indexed <count> chunks`
- **Step 3** (`step3_retrieve.py`): prompts once for a syllabus
  question; press Enter to use the default. Since Step 4 imports
  Step 3, running `step4_generate.py` directly will prompt too.
- **Step 5** (`step5_rag_answer.py`): loops, asking repeatedly —
  type a question, see the answer, repeat. Enter a blank line or
  type `quit` to stop.
- **Step 6** (`step6_agentic_demo.py`): prompts once for the
  student's request; press Enter to use the recommended demo prompt
  above.


## Which book can actually download live?


**Recommended for the demo: "Think Data Structures: Algorithms and
Information Retrieval in Java" by Allen B. Downey** — released under
a Creative Commons license, hosted as a direct PDF by the author at
`greenteapress.com` (now in the approved-domains list in
`tools_agentic.py`). The sample syllabus (`make_sample_pdf.py`) now
mentions it as a free companion resource in Unit 1, so RAG retrieval
naturally surfaces it too.

Live, you can literally type the diagram's original example prompt —
**"Download Data Structure book"** — and the agent will find and
download this book successfully end to end.

