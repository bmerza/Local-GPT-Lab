# Local GPT Lab — a small language model trainer from scratch

[![License: GPL v3](https://img.shields.io/badge/license-GPL--3.0-blue.svg)](LICENSE)

A compact, end-to-end **decoder-only GPT / small language model (SLM) trainer** written in plain PyTorch. It covers the whole loop: corpus preparation, a deterministic byte-level tokenizer, a leakage-safe train/validation split, training on Apple Silicon (MPS), CUDA or CPU, checkpoint/resume, validation, text generation, TensorBoard logging, and a local web console.

**No pretrained weights. No downloaded tokenizer. No external training framework.** Every parameter starts from random initialization, and the only vocabulary is the 256 possible UTF-8 bytes.

> Correctness first, performance second. This is an educational, inspectable baseline — not a production LLM.

---

## Table of contents

- [Why this project](#why-this-project)
- [Features](#features)
- [Architecture at a glance](#architecture-at-a-glance)
- [Repository layout](#repository-layout)
- [Quick start](#quick-start)
- [Data pipeline](#data-pipeline)
- [Model architecture](#model-architecture)
- [Training and evaluation](#training-and-evaluation)
- [Checkpointing and resume](#checkpointing-and-resume)
- [Local web console](#local-web-console)
- [HTTP API](#http-api)
- [Command-line reference](#command-line-reference)
- [Testing](#testing)
- [Design decisions](#design-decisions)
- [Limitations and non-goals](#limitations-and-non-goals)
- [License](#license)
- [Status](#status)

---

## Why this project

Most "train your own GPT" tutorials hide the important parts behind a tokenizer download, a pretrained checkpoint, or a heavyweight framework. This project takes the opposite approach:

- The tokenizer is the raw UTF-8 byte stream — fully deterministic, reproducible, and multilingual by construction.
- The model is a readable implementation of a pre-LN Transformer with an explicit causal mask.
- The data split happens **before** tokenization, at the document level, so no document can leak between train and validation.
- Every run produces a self-contained checkpoint with model weights, optimizer state, RNG state, and configuration.
- The web UI is a thin local control plane over the same CLI — it does not contain a second training implementation.

The result is a small codebase you can read end to end, run on a laptop, and use as a baseline for experiments with a real corpus.

---

## Features

- **From-scratch GPT** with token/position embeddings, pre-LayerNorm blocks, causal self-attention, GELU MLP, residual connections, and tied input/output embeddings.
- **Three model presets**:
  | Preset | Layers | Heads | Width | Context | Parameters |
  |---|---:|---:|---:|---:|---:|
  | `tiny` | 2 | 2 | 64 | 64 | ≈ 0.15M |
  | `small` | 4 | 4 | 128 | 256 | 858,880 |
  | `gpt50m` | 16 | 8 | 512 | 512 | 50,832,384 |
- **Deterministic UTF-8 byte tokenizer** with a 256-token vocabulary and a serializable metadata file.
- **Leakage-safe dataset preparation** from plain text or JSONL, with document-level splitting and SHA-256 verification.
- **Wikipedia ingestion** via the public REST API, plus conservative wiki-markup normalization.
- **Memory-mapped `uint16` token datasets** and random next-token batch sampling.
- **Training loop** with AdamW, periodic train/validation loss estimation, TensorBoard scalars, step timing, ETA, and automatic device selection (`mps` → `cuda` → `cpu`).
- **Atomic checkpoint save/load** including optimizer and Python/NumPy/PyTorch/MPS RNG state, so resume is reproducible.
- **Validation and sampling-based generation** with temperature and top-k.
- **Local web console** (stdlib HTTP server, no build step) with dataset setup, live training progress, test runner, checkpoint validation, and a generation playground.
- **Automated test suite** covering the forward pass, causal masking, overfitting, tokenizer round-trips, splitting, batching, checkpoint round-trips, resume, generation, and TensorBoard output.

---

## Architecture at a glance

```mermaid
flowchart LR
    subgraph Sources
        W[Wikipedia REST API]
        T[Plain text / JSONL]
    end

    W --> N[Normalize markup]
    T --> N
    N --> S[Split documents<br/>train / validation]
    S --> B[UTF-8 byte tokenizer]
    B --> D[(train.bin / val.bin<br/>uint16 + manifest.json)]

    D --> L[TokenDataset<br/>memmap + random batches]
    L --> M[GPT decoder<br/>causal Transformer]
    M --> TR[Training loop<br/>AdamW + eval + TensorBoard]
    TR --> C[(latest.pt<br/>weights + optimizer + RNG)]
    C --> V[Validation]
    C --> G[Generation]

    subgraph Control plane
        UI[Web UI<br/>127.0.0.1:8765]
        API[HTTP JSON API]
        CLI[gpt_project.cli]
        UI --> API
        API --> CLI
    end

    API -.spawns.-> TR
    API -.spawns.-> V
    API -.spawns.-> G
    CLI --> TR
    CLI --> V
    CLI --> G
```

The system has four layers:

1. **Data layer** (`gpt_project/data.py`, `gpt_project/tokenizer.py`) — turns documents into leak-free, memory-mappable token streams.
2. **Model layer** (`gpt_project/model.py`) — the decoder-only Transformer and its sampling routine.
3. **Run layer** (`gpt_project/train.py`, `gpt_project/checkpoint.py`) — optimization, evaluation, persistence, and resume.
4. **Interface layer** (`gpt_project/cli.py`, `web/server.py`, `web/index.html`, `web/app.js`) — a CLI plus a loopback-only web console that shells out to that CLI.

A single run flows like this:

```
raw text → documents → document-level split → byte tokens → memmap batches
        → GPT forward/backward → periodic eval → checkpoint → validation / generation
```

---

## Repository layout

```text
.
├── gpt_project/
│   ├── __init__.py
│   ├── model.py        # GPTConfig, causal attention, GPT, presets, generation
│   ├── tokenizer.py    # deterministic UTF-8 byte tokenizer
│   ├── data.py         # Wikipedia fetch, normalization, split, tokenization, batching
│   ├── checkpoint.py   # atomic save/load with optimizer + RNG state
│   ├── train.py        # device selection, training loop, loss estimation
│   └── cli.py          # argparse entry point for every operation
├── web/
│   ├── server.py       # loopback-only JSON API + static server + job runner
│   ├── index.html      # dashboard shell
│   ├── styles.css      # UI styles
│   └── app.js          # client logic (fetch, polling, file picker)
├── tests/
│   ├── test_model.py
│   ├── test_data.py
│   ├── test_checkpoint.py
│   └── test_training.py
├── data/
│   ├── raw/            # fetched corpora (generated, ignored by git)
│   └── processed/      # train.bin, val.bin, manifest.json (generated)
├── artifacts/          # checkpoints (generated, ignored by git)
├── runs/               # TensorBoard event files (generated, ignored by git)
├── ACCEPTANCE.md       # phase-by-phase acceptance report (Romanian)
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Quick start

### Requirements

- Python 3.10+
- PyTorch 2.1+ (MPS support requires a macOS build with Metal)
- Optional: Apple Silicon Mac for MPS, or an NVIDIA GPU for CUDA

### Install

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e '.[dev]'
```

Verify the environment:

```bash
python -m gpt_project.cli env-check
```

Example output:

```json
{
  "python": "3.11.10",
  "pytorch": "2.x",
  "platform": "macOS-...-arm64",
  "mps_available": true,
  "cuda_available": false,
  "device": "mps",
  "pretrained_assets": false
}
```

### Prepare a small corpus

```bash
python -m gpt_project.cli fetch-wikipedia-corpus \
  "Machine learning" \
  "Large language model" \
  "Transformer (deep learning architecture)" \
  --output data/raw/wikipedia-corpus.jsonl

python -m gpt_project.cli prepare-data \
  data/raw/wikipedia-corpus.jsonl \
  --output-dir data/processed \
  --validation-fraction 0.2
```

> At least two documents are required, because the split is document-level and leakage-safe.

### Train

```bash
python -m gpt_project.cli train \
  --data-dir data/processed \
  --output-dir artifacts/small-run \
  --size small \
  --steps 500 \
  --batch-size 8 \
  --learning-rate 0.0003 \
  --eval-interval 50 \
  --device auto \
  --log-dir runs/small-run
```

Watch TensorBoard:

```bash
tensorboard --logdir runs
```

### Resume

```bash
python -m gpt_project.cli train \
  --data-dir data/processed \
  --output-dir artifacts/small-run \
  --size small \
  --steps 500 \
  --resume artifacts/small-run/latest.pt \
  --log-dir runs/small-run
```

### Validate and generate

```bash
python -m gpt_project.cli validate \
  --checkpoint artifacts/small-run/latest.pt \
  --data-dir data/processed

python -m gpt_project.cli generate \
  --checkpoint artifacts/small-run/latest.pt \
  --prompt "Machine learning is" \
  --tokens 100 \
  --temperature 0.8 \
  --top-k 40
```

### Launch the web console

```bash
python web/server.py
# Local GPT Lab is running at http://127.0.0.1:8765
```

---

## Data pipeline

### Ingestion

`gpt_project/data.py` supports two sources:

- **Wikipedia REST** — `fetch-wikipedia` (one article) and `fetch-wikipedia-corpus` (many articles), saved as JSONL records with `title`, `text`, and `source`.
- **Local text/JSONL** — `.jsonl`/`.ndjson` files with a `text` field, or plain `.txt`, split into paragraphs.

Wikipedia markup is normalized conservatively with regexes: file/image links, piped links, external links, templates, emphasis markers, and heading markers are removed. No HTML parser or NLP dependency is required.

### Leakage-safe splitting

Documents are shuffled with a seeded RNG and split **as whole documents before tokenization**:

```python
n_val = min(len(docs) - 1, max(1, round(len(docs) * validation_fraction)))
```

The splitter then verifies that the SHA-256 hashes of train and validation documents are disjoint, and the manifest records those hashes. This prevents near-duplicate boilerplate from appearing on both sides.

### Tokenization and storage

`ByteTokenizer` maps each UTF-8 byte to an integer in `[0, 255]`:

```python
encode(text) -> list(text.encode("utf-8"))
decode(ids)  -> bytes(ids).decode("utf-8", errors="replace")
```

The processed directory contains:

| File | Purpose |
|---|---|
| `train.bin`, `val.bin` | concatenated `uint16` token streams |
| `train.jsonl`, `val.jsonl` | human-readable split documents |
| `tokenizer.json` | tokenizer metadata (`utf8-byte`, vocab 256) |
| `manifest.json` | document counts, token counts, seed, split hashes |

`TokenDataset` opens the `.bin` files with `numpy.memmap` and samples random windows:

- `x = tokens[i : i + block_size]`
- `y = tokens[i + 1 : i + block_size + 1]`

so `y` is always `x` shifted by one token — the standard next-token objective.

---

## Model architecture

`gpt_project/model.py` implements a pre-LayerNorm, decoder-only Transformer.

```text
input token ids  [B, T]
      │
      ├─ token embedding        (vocab 256 → d_model)
      └─ position embedding     (block_size → d_model)
      │  + dropout
      ▼
┌─────────────────────────────────────────────┐
│ Block × N                                   │
│                                             │
│  x = x + CausalSelfAttention(LayerNorm(x))  │
│  x = x + MLP(LayerNorm(x))                  │
└─────────────────────────────────────────────┘
      ▼
LayerNorm → lm_head (tied with token embedding) → logits [B, T, vocab]
```

### Causal self-attention

- A single `nn.Linear(d_model, 3 * d_model)` projects queries, keys, and values.
- Heads are reshaped to `[B, n_head, T, head_dim]`.
- Attention uses `torch.nn.functional.scaled_dot_product_attention` with a boolean lower-triangular mask, so token `t` can only attend to tokens `≤ t`.
- The attention mask is a non-persistent buffer, sized to `block_size`.
- Output projection and residual dropout complete the sub-layer.

### MLP and blocks

Each block applies pre-LN residual sub-layers:

- attention: `LayerNorm → causal attention → residual`
- feed-forward: `LayerNorm → Linear(4×d) → GELU → Linear(d) → dropout → residual`

### Embeddings and output

- Learned token and positional embeddings are added and dropped out.
- The final `LayerNorm` feeds a bias-free `lm_head`.
- `lm_head.weight` is tied to `token_embedding.weight`, reducing parameters and keeping input/output spaces consistent.
- Initialization is normal (`std=0.02`) for linear and embedding weights, zeros for biases.

### Loss and generation

- Training loss is token-level cross-entropy over flattened logits and targets.
- `generate()` runs autoregressively:
  - crops context to `block_size`,
  - divides logits by `temperature`,
  - optionally applies top-k masking,
  - samples with `torch.multinomial`,
  - restores the previous `train()`/`eval()` mode afterwards.

The model validates shapes (`idx` must be `[B, T]`, `T ≤ block_size`) and generation arguments (non-negative token count, positive temperature and top-k).

---

## Training and evaluation

`gpt_project/train.py` keeps the loop deliberately small and explicit.

### Device selection

```text
requested device ──► validate availability
auto             ──► MPS if available, else CUDA, else CPU
```

### Loop

For every step:

1. Sample a batch from the memory-mapped training tokens.
2. Forward pass, cross-entropy loss, `zero_grad`, backward, AdamW step.
3. On MPS, call `torch.mps.synchronize()` so reported step time reflects real device latency.
4. At the first step, every `eval_interval`, and the final step:
   - estimate train and validation loss over `eval_batches` batches in `eval()` mode,
   - write TensorBoard scalars,
   - save `latest.pt`,
   - print step, losses, elapsed time, mean step time, and ETA.

### TensorBoard scalars

| Tag | Meaning |
|---|---|
| `loss/train` | sampled training loss at evaluation |
| `loss/validation` | sampled validation loss at evaluation |
| `loss/train_step` | single-step training loss |
| `time/elapsed_seconds` | wall-clock elapsed |
| `time/seconds_per_step` | rolling mean step time |
| `time/step_seconds` | individual step time |

### Return value

`train()` returns a JSON-serializable summary: final step, train/validation loss, device, elapsed seconds, and steps per second. The CLI prints it.

> Loss values from a tiny corpus are smoke-test signals, not evidence of language quality. See [Limitations](#limitations-and-non-goals).

---

## Checkpointing and resume

`gpt_project/checkpoint.py` writes a single atomic payload:

```python
{
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "step": step,
    "config": model.config.__dict__,
    "python_rng": random.getstate(),
    "numpy_rng": np.random.get_state(),
    "torch_rng": torch.get_rng_state(),
    "mps_rng": torch.mps.get_rng_state(),   # when MPS is available
    "extra": {...},                          # size, device, user metadata
}
```

- Saves to `latest.pt.tmp` and uses `os.replace` for atomicity.
- Restores model config and constructs the model before loading weights.
- Restores all RNG streams by default, so a resumed run continues the same random sequence.
- `train(resume=...)` verifies that the checkpoint's architecture matches the requested preset and rejects mismatches.
- The MPS RNG state is normalized to a CPU `uint8` tensor on load, which avoids a known device-dtype mismatch.

---

## Local web console

`web/server.py` starts a `ThreadingHTTPServer` bound to `127.0.0.1` (loopback only). It serves the static dashboard from `web/` and exposes a JSON API.

**Design:** the server never imports the training code into the request thread. It validates inputs, builds a CLI command, and launches it as a subprocess in a background thread. Job state is kept in an in-memory registry with live stdout, parsed progress metrics, and exit status. The UI polls `/api/jobs/<id>`.

The dashboard provides:

- environment/device status,
- workspace file browser,
- dataset preparation and manifest summary,
- model preset information and parameter count,
- training configuration, live loss/step/ETA/progress,
- resume from checkpoint,
- grouped test execution,
- checkpoint validation,
- text-generation playground.

**Safety measures:**

- binds only to `127.0.0.1`,
- every path is resolved and confined inside the project workspace,
- numeric inputs are bounded (steps, batch size, learning rate, top-k, tokens, etc.),
- request bodies are capped at 1 MB,
- prompt text and local paths are not written to the server terminal log.

The UI copy is currently in Romanian; the code and documentation are in English.

---

## HTTP API

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/api/status` | Python/PyTorch/platform/device environment |
| `GET` | `/api/model-info?size=tiny\|small\|gpt50m` | preset config and parameter count |
| `GET` | `/api/files?path=...` | list workspace files filtered by supported types |
| `GET` | `/api/manifest` | processed dataset manifest |
| `GET` | `/api/jobs/<id>` | job status, log output, parsed progress |
| `POST` | `/api/prepare` | run dataset preparation |
| `POST` | `/api/train` | launch a training (or resume) job |
| `POST` | `/api/test` | run all tests or a named group |
| `POST` | `/api/validate` | estimate validation loss from a checkpoint |
| `POST` | `/api/generate` | sample text from a checkpoint |

All POST routes return `{ "ok": true, "job_id": "..." }` and are asynchronous; poll the job route for output and status (`queued`, `running`, `passed`, `failed`).

---

## Command-line reference

```bash
python -m gpt_project.cli <command> [options]
```

| Command | Description |
|---|---|
| `env-check` | print Python, PyTorch, platform, MPS/CUDA availability, selected device |
| `build-model --size {tiny,small,gpt50m}` | construct a preset and print parameter count + config |
| `fetch-wikipedia <title>` | fetch one article summary to JSONL |
| `fetch-wikipedia-corpus <titles...>` | fetch several summaries for a leakage-safe split |
| `prepare-data <input>` | normalize, split, tokenize, and write `.bin` files + manifest |
| `train` | train or resume, with configurable size, steps, batch, LR, eval, device, seed, logs |
| `validate` | estimate validation loss from a checkpoint |
| `generate` | sample text from a checkpoint with temperature/top-k |
| `test --group {all,model,data,training}` | run the pytest suite or a subset |

Run any command with `--help` for the full option list.

---

## Testing

```bash
pytest -q
# or, through the project CLI:
python -m gpt_project.cli test --group all
```

The suite covers:

| Test file | What it verifies |
|---|---|
| `tests/test_model.py` | forward shapes and finite loss; causal mask correctness and future-token invariance; tiny overfit; preset parameter counts |
| `tests/test_data.py` | UTF-8 round-trip; wiki normalization; disjoint document split; dataset preparation and next-token batching |
| `tests/test_checkpoint.py` | save/load round-trip; optimizer state restoration |
| `tests/test_training.py` | end-to-end train → resume → validate → generate → TensorBoard events |

The training test runs on CPU so it stays portable.

---

## Design decisions

- **Bytes over BPE.** A 256-token byte vocabulary removes tokenizer training, download, and vocabulary drift. The cost is longer sequences, which is acceptable for a baseline.
- **Split before tokenize.** Splitting documents first is the only cheap way to avoid cross-split leakage in small corpora.
- **Memmapped `uint16`.** Torch tensors are not needed for storage; `numpy.memmap` keeps memory flat and startup fast.
- **Tied embeddings.** Input and output embeddings share weights, cutting parameters and avoiding a second large matrix.
- **Explicit mask via SDPA.** `scaled_dot_product_attention` gives a fused, portable kernel while the boolean triangular mask keeps causality visible and testable.
- **Full-state checkpoints.** Optimizer and all RNG streams are saved so resume is reproducible, not just weight-compatible.
- **CLI as the single execution engine.** The web server spawns the same commands a human would run, so there is one implementation and one behavior.
- **Loopback-only control plane.** The dashboard is a local tool, not a multi-user service. Path confinement and input bounds are part of that boundary.
- **No pretrained assets.** The only downloaded data is the public corpus text the user explicitly requests.

---

## Limitations and non-goals

This is an intentionally small, correctness-oriented project. It is **not** a production LLM stack.

- **Byte-level tokenization is inefficient.** Sequences are longer than with BPE, so context and compute buy fewer words. Generated bytes can form invalid UTF-8; decoding uses replacement characters.
- **Small corpora are smoke tests.** Low loss on a handful of Wikipedia summaries does not imply useful language ability.
- **No distributed or mixed-precision training.** Single process, single device, AdamW in the default dtype.
- **No LR schedule, gradient clipping, or warmup.** The loop is deliberately minimal.
- **No sharded or incremental datasets.** The whole token stream is memory-mapped as one file.
- **MPS utilization is not reported.** PyTorch does not expose a portable GPU-utilization percentage; use Activity Monitor's GPU History on macOS.
- **Web jobs are in-memory and single-user.** Restarting the server forgets job history, and there is no authentication because it is loopback-only.
- **The UI is Romanian.** Backend, code, tests, and this README are English.
- **No pretrained baseline or benchmark harness.** Parameter counts are not performance claims.

See [`ACCEPTANCE.md`](ACCEPTANCE.md) for the phase-by-phase verification report and the exact environment used during development.

---

## License

This project is released under the **GNU General Public License v3.0** (`GPL-3.0-only`).

You are free to use, study, share, and modify the software. If you distribute modified versions, you must make the corresponding source code available under the same license. The software comes with **no warranty**, to the extent permitted by law.

The full license text is in [`LICENSE`](LICENSE). The canonical version is available at <https://www.gnu.org/licenses/gpl-3.0.html>.

> If you prefer to allow use under future GPL versions, change the identifier to `GPL-3.0-or-later` and use the standard "or any later version" notice.

---

## Status

The repository is a working baseline: the model, data pipeline, training/resume, validation, generation, TensorBoard logging, CLI, web console, and test suite all function on Apple Silicon (MPS) and CPU. The included acceptance report documents the tested phases and explicitly separates smoke-test coverage from claims about model quality.

If you extend the project, the highest-value next steps are a real corpus at scale, a subword tokenizer, a learning-rate schedule with warmup and gradient clipping, and held-out perplexity benchmarks against a byte-level baseline.
