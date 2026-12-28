---
name: k-openvino
description: >
  OpenVINO GenAI local LLM serving — Qwen3 IR models on Intel Arc iGPU via
  the `openvino` CLI (pull/ls/ps/search/serve) and a FastAPI OpenAI-compatible
  server (serve.py). Covers async-safe generation architecture, the full
  tool-calling protocol (tools= wiring + <think>/<tool_call> parsing), and
  dynamic capability discovery (litellm model-info format) for OpenCode's
  reasoning UI + context% display. Load before any OpenVINO model/server
  work, or when a custom OpenAI-compatible provider mishandles tool calls
  or reasoning in OpenCode.
license: private
metadata:
  author: KπX
  scope: ai-engine
---

# OpenVINO GenAI — Local LLM Serving

> Project: `$HOME/<workspace>/AI/openvino/` (uv package `k-openvino`, binary `openvino`). Server: FastAPI OpenAI-compatible, port `11437`, systemd user service `openvino.service`. Published to PyPI as [`k-openvino`](https://pypi.org/project/k-openvino/) (live, GitHub `<org>/openvino` and GitLab `<org>/ai/openvino`).
> See also **`k-ai`** (AI hub registry entry + cross-domain insight) · **`k-ollama`** (generic Ollama operations, comparison baseline) · **`k-opencode`** (custom provider config in `opencode.jsonc`).

---

## CLI (`openvino`)

```bash
openvino search <query>              # HuggingFace search, Arc-compatible + fits disk/RAM (strict by default, --all for everything)
openvino pull <hf-id>                # download + export to OpenVINO IR (derived export env, see below)
openvino ls                          # list local IR models (or live server models if reachable)
openvino ps                          # server status + loaded model
openvino run <model> -p "<prompt>"   # one-shot request, exactly like any other client
openvino cache                       # audit the HF download cache for case-duplicated entries
openvino server start --foreground   # what the systemd service runs
```

Models live in `~/.local/share/openvino/models/<name>/` (`openvino_model.xml`/`.bin` + tokenizer + `config.json`). Real download size is unreliable from `info.safetensors.total` (can undercount 2x+) — the CLI cross-checks real sibling file sizes via `files_metadata=True`, targeting the exact `transformers`-convention checkpoint (`model-000XX-of-000YY.safetensors` or `model.safetensors`), never a naive sum (some repos ship duplicate full-weight distributions in different formats).

## Build environment vs runtime: two environments, and that is the point

`serve.py` must stay free of the export toolchain, and the reason is measured, not stylistic. `optimum-intel` declares a **minimum and a maximum `transformers` version per architecture**, and the windows are mutually exclusive:

```
qwen3_vl        inherited from Qwen2VLOpenVINOConfig   MAX 5.0        (MIN 4.57)
gemma4_unified  Gemma4UnifiedTextOpenVINOConfig        MIN 5.10, MAX 5.10.99
```

No single environment exports both. The original failure: a `transformers>=5.10` override made Gemma exportable and killed every Qwen-VL export, with `ValueError: Maximum required is 5.0, got: 5.10.4` raised **after** the 4.26 GB download.

The rule, enforced by `export_env.py`:

- the runtime declares **no** export tool, and builds its prompts with **`openvino_genai.Tokenizer`** read from the IR directory (the IR already ships the tokenizer and the chat template);
- every export runs in a dedicated `uv run --isolated` environment whose `transformers` window is **derived at export time** from the bounds the export tool itself declares (`TasksManager._SUPPORTED_MODEL_TYPE[model_type]["openvino"][task].func` carries them, inheritance included);
- the window is handed to `uv`, which selects the version and caches the environment. No version matrix is hardcoded anywhere;
- `tests/test_export_env.py` fails the build if an export tool is ever declared as a runtime dependency again, if `override-dependencies` returns, or if `serve.py` imports the export module.

`pull` prints the whole resolution before downloading, and `--transformers/-T` forces a window on purpose.

Weight format is explicit for **every** pipeline kind, never inherited from the tool's own default: two text models pulled one day apart once landed in two different precisions (`qwen3-0.6b` bf16 uncompressed, `qwen3-1.7b` int8) purely because only multimodal models had a format decided.

## Token counting: the tensor trap under the 413 guard

`openvino_genai.Tokenizer.encode()` returns `TokenizedInputs` whose `input_ids` is an OpenVINO tensor. `numpy.asarray()` **on the tensor object** yields a 0-d object array of size 1, so a naive port reports "1 token" for every prompt and silently disables `413 context_length_exceeded` while looking healthy. The count must read **`input_ids.data`**. Equivalence verified against the previous `transformers` implementation on the same IR and string: 15 == 15.

Same principle for chat templates: `enable_thinking` is a **Qwen template variable**, passed through `extra_context`, and only sent to a template whose text actually references it. Deciding by reading the template, never by a list of model names, is what lets a new model work without a code change.

## Hugging Face cache is case-sensitive on the repo id

The Hub cache is keyed on the **exact repo id, case included**, so two spellings of one model produce two cache directories and download the same weights twice. Measured here: `models--google--gemma-4-12B-it` and `models--google--gemma-4-12b-it`, **23,951,747,323 bytes each**, about 24 GB of silent duplication.

`pull` canonicalises the id through the Hub API (`hub.canonical_repo_id`, memoised, offline-safe: an unresolvable id is returned unchanged so a pull never breaks) and uses that single id for the cache, the export command and the provenance. `openvino cache` audits existing damage; `--fix` moves duplicates to the trash through `trash-put` and refuses loudly if that tool is absent rather than deleting permanently.

## Server architecture (`serve.py`)

FastAPI + `openvino_genai.LLMPipeline`, OpenAI-compatible (`/v1/chat/completions`, `/v1/models`, `/v1/model/info`, `/v1/unload`, `/health`). Single systemd `--user` process, single asyncio event loop — **every blocking call inside an `async def` route must be offloaded via `asyncio.to_thread`** (model load, `apply_chat_template`, `pipe.generate`, tokenization) or it freezes ALL routes (including `/health`) for its duration. `_gen_lock` release lives in the generation THREAD's `finally`, never in the SSE generator's `finally` — a client disconnecting early (e.g. right after a `tool_calls` delta) must never leave the lock stuck. A global FastAPI exception handler returns OpenAI-style `{"error": {...}}` JSON on any unhandled exception — without it, OpenCode's AI SDK can't parse a plain-text 500 and the client silently hangs instead of showing red.

Full protocol design (tool-calling, reasoning, anti-loop fallback) → **`references/tool-calling-protocol.md`**.
Dynamic capability discovery for OpenCode (reasoning/thinking UI, context%) → **`references/model-discovery.md`**.
GPU backend benchmark vs Ollama/IPEX/Vulkan → **`references/benchmark.md`**.

## Config (`config.py`) — central constants, no hardcoding

| Constant | Role |
|----------|------|
| `max_context` | Hard ceiling for `context_length` (32768 — IR reliability drops above this on Arc iGPU) |
| `default_output_tokens` | Absolute cap for `max_output_tokens` (8192) — **never equal to `max_context`**: OpenCode's compaction reserves `max(output, buffer)` tokens of headroom; if output==context, usable budget is 0 and compaction fires almost instantly. Real providers (GPT-4o, Gemini, DeepSeek) use a flat absolute cap independent of context size, never a percentage/ratio of it |
| `default_enable_thinking` | Qwen3 chain-of-thought toggle (default `True`) — per-request `enable_thinking` overrides; Qwen3 (this checkpoint) does not fully respect `enable_thinking=False` — it can still self-emit a `<think>` block despite the empty pre-fill |

## Key insight — tool-calling capability is about wiring, not model size

A 0.6B model does perfect real tool-calling (verified live in OpenCode's interactive TUI: `exa_web_search_exa` executed correctly, real search results, coherent final answer) once `tools=` is actually passed to `apply_chat_template()`. Before that fix, even a hypothetical 20B+ model would have hallucinated tool calls identically — the model was never shown the tool schema at all, regardless of its size. **Never assume "model too small" when tool-calling fails on a custom OpenAI-compatible server — check the wiring first.** Same insight, cross-domain framing → **`k-ai`**.

## One-shot with context files (`run`)

Text files are concatenated into ONE system message, media files are attached in the order given and
numbered so the prompt can point at them by position:

```bash
openvino run gemma-4-12b-it -p "What is the codename?" -t /tmp/ctx.md          # text as system context
openvino run gemma-4-12b-it -p "Describe image 1." -m /tmp/photo.png           # media, numbered
openvino run gemma-4-12b-it -p "..." -t /tmp/ctx.md -m /tmp/photo.png --show-prompt
```

`max_tokens` and `temperature` are **omitted unless you pass them**, so the server's defaults and the
model's overrides decide: no hardcoded limit lives in the CLI. `-t/--text` and `-m/--media` are
separate options on purpose, which keeps the media numbering unambiguous (1-based over the `-m` list,
printed before the answer). A file whose extension is in neither family list, or whose family the
model cannot read, is **refused locally with the reason** before any round trip, and the CLI reads
the model's capabilities from the server so there is one source of truth. If the capabilities cannot
be read, the CLI does **not** guess and refuse: it sends and lets the server decide, because a false
local refusal would be as wrong as a silent drop.

## Never silent: refuse what we cannot deliver

Two rules, both born from measured failures, and they apply to every path (HTTP, CLI, streaming and
non-streaming).

**1. An unsupported modality is REFUSED with an explicit error, never stripped.** Measured before
this rule: a video part and an audio part were each discarded, the prompt carried only the text
(20 and 22 tokens), and the model answered that it had received nothing. A server that accepts a
modality and then drops it is worse than one that refuses it, because the caller gets an answer
computed without what it sent and has no way to know. The request now fails with
`400 unsupported_modality` naming the offending parts, their families, and the families the model
does support. The capability block is published in `/v1/models` and `/v1/model/info`
(`pipeline_kind`, `supported_media`, `text_extensions`, `media_extensions`) so a client can refuse
locally while still having one source of truth.

**2. A stalled generation is RELEASED and REPORTED, never waited on.** A worker alive but stuck in
the device call produces no token and no terminal message. The bridge used to spin on an empty queue
while holding `_gen_lock`: the server went mute (even a tiny control request expired instead of
answering 429) and every later request was starved or polluted the next measurement. The bridge now
declares a stall after `worker_stall_seconds` with no progress, answers an explicit `WorkerStalled`
error, releases the lock and recycles the worker. This is a progress watchdog, not a generation
timeout: every emitted token resets the clock, so a legitimately long generation is never cut.

## Sampling defaults: a library default is not a safe default

OpenVINO's `GenerationConfig` ships `top_p = 1.0` and `top_k = 2^64-1`, that is **no cut at all**.
With a non-zero temperature the engine then samples the entire vocabulary, and a Gemma-class model
falls into random multilingual noise until it hits the token limit: measured, one turn produced
2m20s of noise where the same request with `top_p = 0.95` / `top_k = 64` answers in 1.78 s. The
server's global defaults are therefore left at OpenVINO's unrestricted values and the cut lives in
the override file of the model that needs it, because the same defaults are harmless for the Qwens
(both answered coherently at temperature 0.7 with no cut at all).

## One owner for the model, and instrument the prompt

**One owner.** The worker subprocess is the only process holding a model: the streaming and the
non-streaming response are both driven by the same worker run, so the parent never builds a
pipeline. Measured before that change: peak 26.2G for a 10G model on a 30G machine, because the
parent and the worker each kept a copy; after, 12.5G steady with the parent at 0.4G. Compile once
per device with `CACHE_DIR`: the first load compiles and writes a 7.4G cache in 63s, later loads of
the same model take 23.2s instead of 42.1s, and the worker is still recycled on every cancelled
generation, so that saving recurs.

**Instrument the prompt, not just the answer.** The server logs the incoming request shape (model,
stream, `prompt_tokens`, `max_tokens`, images, tool count, tool-schema size, `enable_thinking`,
`top_p`, `top_k`), a per-stream summary (content and reasoning char counts, tool calls, finish
reason, timing) and a `metrics` block on both response shapes (real device, `prefill_ms`,
`total_ms`, `tokens_per_s`). Every wrong diagnosis in this project was killed by one instrumented
run, after hours of reading code had produced nothing.

## Measured envelope of a model, not just its config

For a local model the useful question is not "what is its context window" but "where does the output
stop being trustworthy". That boundary is far below the declared window and must be measured:
`gemma-4-12b-it` declares 262 144 tokens and stops being reliable above **3 045** in text alone. The
method matters as much as the number: a success criterion built on an echo (`Reply with exactly
TURN1`) measures token emission, while planting a needle in a document and asking for it back
measures comprehension. Numbers and the full method, zone by zone, are in
**`references/gemma-4-12b-it.md`**.

## Insights Discipline (mandatory)

- Read `references/insights.md` before non-trivial work in this skill domain.
- Update `references/insights.md` at the end of the task with durable lessons.

## References

- `references/tool-calling-protocol.md` — full tool-calling + reasoning protocol design (root cause, fix, `_StreamParser`, anti-loop fallback)
- `references/model-discovery.md` — bifrost vs litellm `modelsDiscovery` formats, `/v1/model/info` endpoint, why bifrost never mapped `reasoning`
- `references/benchmark.md` — OpenVINO vs IPEX-LLM vs Vulkan (Ollama) GPU inference speed comparison
- `references/insights.md` — durable lessons
- `references/gemma-4-12b-it.md`: gemma-4-12b-it measured envelope (current override config, P1/P2 zones with the content-checked method, the prefill-time relation, modality support, why it is one-shot and not agentic, its gotchas)

## Live GPU measurements (2026-12-27, Intel Arc iGPU)

Protocol: 96 tok, `temperature=0`, 3 runs per model, cold load forced via `/v1/unload` before each measurement. Full table and caveats in `references/benchmark.md`.

| Model (IR) | Cold load | Decode | Prefill | Max ctx |
|---|---|---|---|---|
| `qwen3-0.6b` (1.19 GB bf16) | 3.89 s | 24.34 tok/s | 59–112 ms | 32 768 |
| `qwen3-1.7b` (1.72 GB int8) | 4.24 s | 19.17 tok/s | 80–172 ms | 32 768 |
| `qwen3-4b` (2.26 GB int4) | 5.24 s | 15.06 tok/s | 102–264 ms | 32 768 |

Note: the older **81.50 tok/s** headline in `references/benchmark.md` does **not** apply to the `qwen3-0.6b` bf16 IR served here; use the measured 24.34 tok/s for this IR.


