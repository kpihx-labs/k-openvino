# gemma-4-12b-it: a one-shot VLM, with its measured envelope

**⚠️ WHEN EDITING THIS FILE, YOU MUST ALSO UPDATE `SKILL.md` (VERSION) AND ITS CHANGELOG.**

> Everything here is measured on `<linux-host>` (Intel Core Ultra 7 155H, Arc iGPU, 30 GiB RAM)
> with the server on port `11437` and the model on GPU. Nothing is quoted from a datasheet:
> every number comes from a logged request, and the method is stated each time so it can be
> reproduced or challenged.

---

## 1. What the model is

| Field | Value |
|-------|-------|
| Model | `google/gemma-4-12B-it`, exported to OpenVINO IR in INT4 by our own `openvino pull` path |
| Size on disk | 7.79 GB |
| Sub-models in the IR | `tokenizer`, `detokenizer`, `text_embeddings`, `vision_embeddings`, `language_model` |
| Pipeline | `openvino_genai.VLMPipeline` (layout detected structurally, never by name) |
| Device | GPU (Arc iGPU), `PERFORMANCE_HINT=LATENCY`, `NUM_STREAMS=1`, `CACHE_DIR` set |

The sub-model list is the whole story for modalities: **vision yes, audio no, video no.** There is
no audio encoder to call, so an audio part can never be honoured no matter how it is sent.

## 2. Current configuration

`~/.local/share/openvino/models/gemma-4-12b-it/server.overrides.json`

```jsonc
{
  "enable_thinking": false,       // Gemma's template pre-fills an empty thought channel
  "max_context": 3045,            // the measured reliable ceiling (see P1/P2 below)
  "default_output_tokens": 4096,  // clamped to context_length by discovery (so 3045 here)
  "top_p": 0.95,                  // REQUIRED: without a cut, temperature > 0 degenerates
  "top_k": 64
}
```

Two of those keys are not preferences, they are corrections of measured failures:

- **`top_p` / `top_k`.** OpenVINO's `GenerationConfig` defaults to `top_p = 1.0` and
  `top_k = 18446744073709551615` (2^64 minus 1, unlimited), that is **no cut at all**. As soon as a
  client sends a non-zero temperature the engine samples the entire 256K vocabulary, and Gemma
  slides into random multilingual tokens: measured, one single turn produced **2m20s of noise**
  (`vegetation素敵なමෙ sít मुखर्जी 沈 umanovce kipപ്പെടുന്നു ...`) and only stopped at the token
  limit. With the cut, the same request answers in **1.78 s**. The global defaults in `config.py`
  are deliberately left UNRESTRICTED (1.0 and 2^64-1); the cut belongs to the model that needs it.
- **`max_context`.** See the envelope below.

## 3. The measured envelope: P1 and P2

Method: a unique needle (`DELTA-7749`) is planted at the midpoint of a real document and the model
must return it. Success is an objective string match, so this measures **comprehension**, not the
ability to emit a token. An earlier measurement used `Reply with exactly TURN1`, which only proves
an echo; its numbers are discarded.

```
TEXT ONLY
   <= 3 045   P1  RELIABLE    needle retrieved from the middle of the document
   ~4 019     GREY           succeeded once, then hung at 4 045
   >= 5 019   P2  DEGRADED   never answers (5 019 and 7 019 both failed)

TEXT + IMAGE
   <= 2 046   P1  RELIABLE    needle retrieved
   ~4 020     GREY           three hangs
   >= 4 820   P2  DEGRADED
```

| Prompt tokens | Verdict | prefill | total |
|---|---|---|---|
| 1 045 | needle found | 5 850 ms | 6 436 ms |
| 2 045 | needle found | 12 247 ms | 12 956 ms |
| **3 045** | **needle found** | **20 838 ms** | **21 701 ms** |
| 4 045 | HANG | none | none |
| 2 046 + image | needle found | 13 867 ms | 14 594 ms |
| 4 020 / 4 820 + image | HANG | none | none |

**The image does not consume prompt tokens.** At equal prompt size, with and without an image the
difference is 1.3 s and both retrieve the needle, because an image becomes vision embeddings rather
than text tokens.

**P1 is 3 045 tokens, which is what `max_context` encodes.** Because the guard rejects a prompt at or
above the limit, the largest accepted prompt is 3 044 tokens, deliberately a hair inside the
measured reliable zone rather than on its edge.

## 4. Relation between prompt size and prefill time

**`prefill_ms = -1 562 + 7.320 x prompt_tokens`, R2 = 0.9948** over 10 measurements, that is
**136.6 prompt tokens per second**.

| tokens | predicted | measured | error |
|---|---|---|---|
| 1 045 | 6 088 ms | 5 850 ms | -3.9 % |
| 2 045 | 13 407 ms | 12 247 ms | -8.7 % |
| 3 045 | 20 727 ms | 20 838 ms | +0.5 % |
| 2 046 + image | 13 415 ms | 13 867 ms | +3.4 % |

Repeatability is excellent: three runs at 3 019 tokens gave 20 605 / 20 630 / 20 702 ms, under
0.5 % dispersion. Decode is a separate cost, measured at 13 to 50 tokens/s (so 32 output tokens
cost 0.6 to 2.5 s).

**Use this relation diagnostically.** A prefill far above the prediction means the machine was
contended; a prefill far BELOW it with no output means the model stopped immediately instead of
working, which is a different failure from the hang.

## 5. Why this is not an agentic model, measured

OpenCode's prompt for the Lite agent is **5 756 tokens** (measured, after the tool whitelist reduced
it from 7 939). The model dies between 4 045 and 5 019. **The gap cannot be closed by server
tuning**, and that is why gemma is a one-shot model here and `qwen3-1.7b` is the agent model
(2 519 tokens answered in 3.2 s).

## 6. What was tried that did NOT fix the collapse

- **`ACTIVATIONS_SCALE_FACTOR`.** Our export path patched this IR attribute from the exporter's
  `8.0` to `64.0` for gemma only (both Qwens still carry `8.0`). Setting it back to `8.0` **did not
  fix the collapse**: 5 019 and 7 019 still fail and the 2 519 prefill is unchanged (16 517 ms
  against 16 579 ms). The attribute is **not documented** by OpenVINO, and the post-export patch
  that raised it has no written justification anywhere we can find. Still-live hypotheses are the
  INT4 recipe itself, the KV-cache treatment in GenAI, or the model's own long-context behaviour in
  this export; the OpenVINO docs state plain INT4 gives 8.5 to 11.9 % average relative error against
  2.5 to 5.3 % with data-aware methods (AWQ, scale estimation, GPTQ), which is the obvious next
  experiment.
- **`KV_CACHE_PRECISION = f16`.** Tested, no effect.
- **`enable_thinking = true`.** Works too, but sometimes leaks the channel name into the answer;
  `false` is used because it answers directly.
- **`enable_thinking = false` blinds the vision path (measured 2026-09-17).** With `false` the
  template pre-fills an empty thought channel and the model answers "no image provided" to a
  request that carries a valid image tensor and a rendered `<|image|>` marker; the same request
  with `true` describes the image. Cause is model-side, not plumbing: prompt construction was
  proven byte-identical between the old (`transformers`) and new (`openvino_genai`) renderers.
  Consequence: the model override now sets `enable_thinking: true`, accepting the occasional
  channel-name leak (see gotchas) in exchange for a working vision path. Text answers stay exact
  (measured: `PONG` verbatim on a text-only prompt).

## 7. The collapse is a hang, not slowness

At 5 019 tokens the relation predicts a 35 s prefill, yet the request produced nothing for 200 s.
So the failure is not the clock. It also leaves the generation lock held: after a hang, even a tiny
control request expired instead of returning 429, so the server goes mute. The server-side stall
detector (`worker_stall_seconds`) exists precisely to break that state, and any measurement after a
hang must restart the service before it can be trusted.

## 8. How to use it

**CLI, one-shot with context files:**

```bash
# text files are concatenated into ONE system message, files headed by "### FILE: <path>"
openvino run gemma-4-12b-it -p "What is the codename? Reply with only the codename." -t /tmp/ctx.md

# media are attached in the order given and numbered, so the prompt can point at them
openvino run gemma-4-12b-it -p "Describe image 1 in one sentence." -m /tmp/photo.png

# inspect the assembled request without calling the model
openvino run gemma-4-12b-it -p "..." -t /tmp/ctx.md -m /tmp/photo.png --show-prompt
```

Media numbering is 1-based over the `-m/--media` list, and the CLI prints the mapping before
answering. `max_tokens` and `temperature` are **omitted by default** so the server's defaults and
the model's overrides decide: the CLI behaves exactly like any other client.

**HTTP, the same thing:**

```bash
curl -s http://<host>:11437/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma-4-12b-it","messages":[
        {"role":"system","content":"### FILE: /tmp/ctx.md\n\n...document..."},
        {"role":"user","content":[
          {"type":"text","text":"Describe image 1."},
          {"type":"image_url","image_url":{"url":"file:///tmp/photo.png"}}]}]}'
```

**Never send video or audio.** The server answers `400 unsupported_modality` naming the offending
parts and the families it does support, instead of stripping them silently.

## 9. Gotchas

| Symptom | Cause | Action |
|---|---|---|
| Random multilingual output | a non-zero temperature with no `top_p`/`top_k` cut | the model's overrides carry the cut; keep it |
| Answer starts with `thought` | Gemma's `enable_thinking=false` template pre-fills an empty thought channel and the model sometimes echoes the channel name | cosmetic; prompt-dependent, seen on some prompts and not others |
| No answer for minutes, then a mute server | the collapse above; the worker never returns from the device call | the stall detector now breaks it; restart before measuring again |
| `413 context_length_exceeded` | prompt at or above `max_context` (3 045) | shorten the prompt or raise the override deliberately |
| `400 unsupported_modality` | video or audio part | send text plus images only |
| `400 unloadable_image` | an image path or data URI could not be loaded | the request is refused on purpose: dropping the image would leave its `<\|image\|>` marker in the prompt and shift the binding of every image after it |
| `502 empty_completion` | the model closed its turn immediately, 0 tokens after a ~2s prefill | a model-side hiccup, retry; it is reported rather than returned as an empty success |
| `502` with `CL_OUT_OF_RESOURCES` or `clWaitForEvents -14` | the iGPU could not allocate the vision activations | see the memory section above; the resize is the first defence, free system RAM the second |

## 10. GPU memory on a shared-memory iGPU, and why images are downscaled

An Intel iGPU has no dedicated video memory: the vision encoder allocates from the
SYSTEM memory that is also running the desktop. That makes image size a hard
constraint, not a quality knob.

Measured on this machine, same model, same code:

| Image | Pixels | Outcome |
|---|---|---|
| test PNG 256x256 | 0.07 MP | always worked |
| screenshot 1576x952, one | 1.50 MP | **intermittent**: succeeded, then `CL_OUT_OF_RESOURCES`, then succeeded again |
| two such screenshots | 3.00 MP | **failed every time** with `clWaitForEvents, error code: -14` |

The same request alternating between success and failure is the signature of a
marginal resource, not of a deterministic bug. The system had 2.9 GB free with the
model resident at 14 GB, and the upstream reports describe the same linkage between
input size and this failure class (openvino issues 36151 and 36260, the latter also
noting a per-allocation limit around 4 GB on an iGPU).

**The policy, therefore:** `image_max_side` downscales every image before it reaches
the pipeline, 1024 by default and 640 for this model (its processor declares
`feature_size = 640`). A 1576x952 screenshot lands at 640x387, six times fewer
pixels, and one, two and three images then all pass. Images are never upscaled, and
every resize is logged with both dimensions so the trade is never invisible.

Two further levers, in order: free system RAM (the model holds 14 to 16 GB for as
long as it is warm, which is what starves the iGPU), and `kv_cache_precision: u8` to
shrink the KV cache. `GPU_ENABLE_LARGE_ALLOCATIONS` must NEVER be set on an INT4
VLM: issue 36151 reports that it is itself a trigger for exactly this `-14` error.

