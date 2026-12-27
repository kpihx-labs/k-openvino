# GPU Inference Backend Benchmark — Intel Arc iGPU

Comparison shared by KπX (original source document not located in this filesystem at time of writing — re-link if found) of three local LLM serving backends on the same Intel Arc iGPU hardware (this workstation, Intel Core Ultra 7 155H):

| Backend | Install | tok/s | Wall time | Load time |
|---------|---------|-------|-----------|-----------|
| IPEX-LLM (SYCL) — existing, port 11434 | already present | 30.73 | 13.72s | 3.02s |
| Vulkan (Ollama official) — new, port 11435 | `~/.local/ollama-vulkan/` | 13.57 | 27.47s | 5.19s |
| **OpenVINO GenAI (GPU)** — new, `/tmp/openvino-test/` | `uv venv + optimum-intel[openvino]` | **🏆 81.50** | **3.68s** | **2.33s** |

**OpenVINO wins decisively — 2.65x faster than IPEX-LLM, 6x faster than Vulkan.** Matches independent web research findings at the time ("OpenVINO increasingly recommended... outperforming Vulkan").

## Context

This benchmark predates/motivated the decision to build the sovereign `k_openvino` FastAPI server (see `k-openvino/SKILL.md`) instead of continuing to route local inference through Ollama (`k-ollama`) on this hardware. The performance advantage did NOT come at the cost of control or transparency — quite the opposite: building a custom OpenAI-compatible server on top of OpenVINO gave full visibility into the tool-calling/reasoning protocol (see `references/tool-calling-protocol.md`), which a black-box runtime (Ollama) never exposed, and which was the actual root cause of tool-calling failures previously misattributed to "model too small."

See also `k-ollama` (generic Ollama operations, comparison baseline) and `k-ubuntu` → `references/ollama-igpu.md` (Intel Arc iGPU tuning for Ollama specifically).

## Live GPU measurements (2026-12-27) — Qwen3 IR on the served server

Protocol: 96 generated tokens, `temperature=0`, 3 runs per model, **cold load** forced via `/v1/unload` before each run. Measurements on the live FastAPI OpenVINO GenAI server (Intel Core Ultra 7 155H / Arc MTL iGPU, port `11437`).

| Model (IR size / precision) | Cold load | Decode (3-run) | Prefill | Max ctx |
|---|---|---|---|---|
| `qwen3-0.6b` (1.19 GB bf16) | 3.89 s | **24.34 tok/s** | 59–112 ms | 32 768 |
| `qwen3-1.7b` (1.72 GB int8) | 4.24 s | **19.17 tok/s** | 80–172 ms | 32 768 |
| `qwen3-4b` (2.26 GB int4) | 5.24 s | **15.06 tok/s** | 102–264 ms | 32 768 |

**Important correction to the 81.50 tok/s headline above:** that older benchmark used a different IR/model setup and **does not apply to the `qwen3-0.6b` bf16 IR** served by `k-openvino` here; the applicable measured decode is 24.34 tok/s. Cold load, prefill and decode all scale with IR size/precision, and all three models cap at 32 768 tokens (`max_context` in `config.py`).
