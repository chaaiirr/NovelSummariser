# Σummarizer

> *Every character. Every arc. In order.*

A structured literary summarisation system combining **integer linear programming** with **LLM rewriting**. Built for SUTD 02.137DH — Introduction to Digital Humanities.

---

## What it does

Most summaries fail — Wikipedia lists events, SparkNotes strips meaning, LLMs sound fluent but silently skip entire arcs. Σummarizer is different.

The pipeline:
1. **Segments** the text by chapter/letter headings into narrative stages
2. **Scores** every sentence using a hand-tuned (or auto-generated) marker file
3. **Optimises** selection using HiGHS ILP — exactly one sentence per stage, globally non-redundant
4. **Rewrites** the selected sentences into clean prose via a local LLM

The result: structured, chronologically accurate, and hallucination-proof summaries that guarantee coverage of every major arc and character.

---

## Project structure

```
summariser/
├── ServerCombined.jl          ← Julia backend (HTTP server + full pipeline)
├── Novels/
│   └── frankenstein_1818.txt  ← Frankenstein source text (1818 edition)
├── markers/
│   └── fstien.json            ← Hand-tuned marker file for Frankenstein
│                                 (14 rounds of refinement)
└── public/
    └── index.html             ← Frontend UI
```

---

## Requirements

- **Julia 1.9+** — https://julialang.org/downloads/
- **Ollama** running locally with `qwen2.5:3b` pulled — https://ollama.com
- Julia packages (auto-installed on first run): `HTTP`, `JSON3`, `JuMP`, `HiGHS`, `DataFrames`

---

## Setup & quick start

### 1. Pull the Ollama model (once)

```bash
ollama pull qwen2.5:3b
```

### 2. Start Ollama

```bash
ollama serve
```

Ollama must be running on `http://localhost:11434` before starting the Julia server.

### 3. Start the Julia server

```bash
cd summariser
julia ServerCombined.jl
```

First run will install Julia packages — this takes a few minutes.
Subsequent runs start in ~10 seconds.

You will see:
```
[ Info: Starting summariser server on http://localhost:8080
```

### 4. Open the UI

Visit **http://localhost:8080** in your browser.

---

## Using the UI

### Summarise Frankenstein (1818)

Select the **Frankenstein (1818)** card and click **Run pipeline**.

No file upload needed. The system uses the bundled `Novels/frankenstein_1818.txt` with the hand-tuned `markers/fstien.json` — just click run.

### Summarise your own text

1. Select **Upload your own text**
2. Drag and drop (or click to browse) a `.txt` file
   - Plain text, `.txt` only
   - Between 500 bytes and 5 MB
3. Click **Run pipeline**

For your own text, the pipeline first calls Ollama to auto-generate a marker file, then runs the full ILP summarisation. The auto-generated markers are saved to `markers/auto_generated_<timestamp>.json` — editing this file and re-running will improve results.

### Reading the output

Results show two tabs:

- **Generated** — the LLM-rewritten summary sentences, clean and readable
- **Extracted** — the raw sentences selected by the ILP, directly from the source text

---

## How it works

### Marker file

The marker file is the human interpretive layer. It encodes:
- Important characters and their significance weights
- Plot phrase groups (key events to look for)
- Suppression rules (subplots to de-prioritise)

The Frankenstein marker file (`fstien.json`) was developed through 14 rounds of hand-tuning. For new texts, Ollama generates an equivalent file automatically — though manual refinement improves precision significantly.

### ILP optimisation

The HiGHS solver selects exactly one sentence per narrative segment while:
- Maximising individual sentence quality scores
- Maximising coverage of key vocabulary and themes
- Penalising redundancy (no two selected sentences can be too similar in word overlap)

This global constraint is what separates the system from greedy approaches — it guarantees structural balance across the entire summary, not just within each segment.

### LLM rewriting

Ollama (`qwen2.5:3b`) rewrites each selected sentence into a clean declarative statement. The model is never asked to generate from scratch — it only refines what the ILP has already selected. This makes hallucination architecturally impossible.

---

## Configuration

### Change the port

```bash
PORT=9000 julia ServerCombined.jl
```

### Use a different Ollama model

Edit the two `model = "qwen2.5:3b"` lines in `ServerCombined.jl`:
- In `generate_markers_ollama()` — for marker generation
- In `generate_summary()` — for sentence rewriting

`qwen2.5:3b` is recommended. A larger model (e.g. a Claude or Gemini API) would produce noticeably better rewriting quality.

---

## Troubleshooting

**`frankenstein_1818.txt not found`**
Make sure `Novels/frankenstein_1818.txt` exists relative to `ServerCombined.jl`.

**`markers/fstien.json not found`**
The `markers/` folder must exist next to `ServerCombined.jl` and contain `fstien.json`.

**Ollama generation returns empty**
Check that `ollama serve` is running and the model is pulled: `ollama list`.

**Packages failing to install**
```bash
julia --project=. -e 'import Pkg; Pkg.instantiate()'
```

**CORS errors in browser console**
The server adds `Access-Control-Allow-Origin: *`. This should not occur when accessing via `localhost:8080`.

---

## References

- Moretti, F. (2013). *Distant Reading*. London: Verso.
- Rockwell, G. and Sinclair, S. (2016). *Hermeneutica*. Cambridge, MA: MIT Press.
- Drucker, J. (2011). 'Humanities Approaches to Graphical Display'. *Digital Humanities Quarterly*, 5(1).
- Shelley, M. (1818). *Frankenstein; or, The Modern Prometheus*. London: Lackington, Hughes, Harding, Mavor & Jones.

---

*Built with Julia · HiGHS · Ollama · SUTD 02.137DH*
# NovelSummariser
