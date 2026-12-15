# Uncensored and Abliterated Open-Weight Models for DGX Spark: Research Findings

This document answers one question: which current, publisher-documented uncensored or
abliterated open-weight model releases can run on an NVIDIA DGX Spark, and what would it
take to use them in a Nemotron Voice Agent deployment.

- Research cutoff: December 14, 2026. All sources were accessed on December 13 and 14, 2026.
- Deliverable type: research findings. This document changes no product behavior, no
  deployment configuration, and no supported model list.
- Hardware-test gap: no DGX Spark was available to this research session. Nothing in this
  document reports measured inference on DGX Spark. Every compatibility statement is a
  documented or reasoned assessment, and each one carries its evidence and its uncertainty.

## Method

This research used a systematic discovery method rather than memory, and it aims at broad
coverage of current releases, not a literally exhaustive catalog of every community
derivative. The steps were as follows:

1. Enumerate candidate publishers from the Hugging Face Hub API, sorted by creation date
   and by downloads, for the publishers that historically ship uncensored or ablated
   weights: `huihui-ai`, `p-e-w`, `mlabonne`, `cognitivecomputations`, `TheDrummer`, and
   `Orenguteng`, plus a Hub-wide search for `abliterated` models sorted by downloads.
2. Open each candidate's own model card and repository files. The derivative publisher's
   card is the primary source for the derivative's weights, release or update date, base
   model, license, and uncensored or abliterated claim. The base publisher's card is the
   primary source for architecture, parameter count, context length, and base license.
3. Read the NVIDIA DGX Spark documentation for hardware facts, and the current vLLM
   supported-models documentation, llama.cpp project documentation, and Ollama's DGX Spark
   testing for runtime facts.
4. Deduplicate quantizations under the underlying release. A quantization or repackaging
   repository (for example a GGUF mirror by a third party) does not count as a new release;
   it is listed under the release it derives from.
5. Assign each release to exactly one compatibility tier with cited evidence.

Inclusion criteria for the candidate roster: the publisher's own card must claim an
uncensored, ablated, or decensored modification or methodology; the weights must be
publicly downloadable at the time of research; and the release must be current (2026
releases, plus older carryovers that the community still treats as flagship builds).
Models whose cards document neither a refusal-removal method nor an uncensored claim are
surveyed and excluded.

Evidence rules: blogs, aggregators, Reddit, and search snippets were not used as final
evidence. One press report about platform-level content removals is cited in the risks
section and is explicitly labeled as a secondary source.

## DGX Spark Platform Baseline

An NVIDIA DGX Spark is a desktop system built on the NVIDIA GB10 Grace Blackwell
superchip. The NVIDIA DGX Spark User Guide documents the following relevant facts [1]:

- 20-core Arm processor (10 Cortex-X925 plus 10 Cortex-A725 cores), so the platform is
  aarch64 and every container or binary must have an arm64 build.
- 128 GB of LPDDR5x unified system memory with a 256-bit interface and 273 GB/s of
  bandwidth, shared by the CPU, the GPU, the operating system, containers, and page cache.
- Blackwell GPU with fifth-generation Tensor Cores, up to 1 PFLOP of FP4 compute with
  sparsity, and 6,144 CUDA cores.
- NVIDIA positions the system for AI models up to 200 billion parameters (405 billion for
  a dual-Spark configuration).

The repository's own platform references add two operational rules that this research
treats as binding. First, DGX Spark is aarch64, so confirm an arm64 image exists for every
container, per the
[DGX Spark platform reference](../../skills/nemotron-voice-agent-builder/references/platforms/dgx-spark.md).
Second, plan against measured available memory, never advertised capacity, because the
GPU, the operating system, containers, and page cache draw on one pool, and weight fit
alone is not workload fit, per the
[single-GPU platform reference](../../skills/nemotron-voice-agent-builder/references/platforms/single-gpu.md).

Runtime support, from primary sources:

- vLLM's current supported-models documentation lists the architectures behind every 2026
  release in this roster, including Qwen3.5 (`Qwen3_5ForConditionalGeneration`,
  `Qwen3_5MoeForConditionalGeneration`), Qwen4 (`Qwen4MoeForConditionalGeneration`,
  with `Qwen/Qwen4-35B-A3B` as the example model), GLM-5.3-Flash
  (`Glm5NextForConditionalGeneration`), DeepSeek-V4 (`DeepseekV4ForCausalLM`), Gemma 4,
  and Inkling 2 Mini (`Inkling2LoopForConditionalGeneration`). The same page addresses
  compute capability 12 explicitly and names DGX Spark in that class [2].
- The huihui-ai GGUF cards document a CUDA build of llama.cpp for the ablated models
  (`cmake -DGGML_CUDA=ON`), which is the documented GGUF runtime path on this hardware
  class [3].
- Ollama publishes DGX Spark performance measurements (for example, gpt-oss 20b at MXFP4
  decoding at 58.27 tokens per second and gemma3 27B at Q4_K_M decoding at 10.83 tokens
  per second), and describes the Spark as providing 120 GB of VRAM for models [4]. Treat
  120 GB as a third-party usable-memory figure, not an NVIDIA specification.
- The repository's supported local stack on DGX Spark is raw vLLM plus NeMo-Speech.cpp,
  served as cascaded or Omni pipelines, with NVIDIA Nemotron models as the supported
  weights. The community models in this report are not supported NVIDIA models; they are
  evaluated here as drop-in candidates for the large language model slot only.

Memory-estimate assumptions used throughout the candidate sections:

- Usable memory for model planning: approximately 120 GB, following the third-party Ollama
  figure, minus an explicit operating system and container reserve. On a unified pool, a
  practical planning budget for weights plus KV cache plus a co-located speech service is
  90 to 100 GB before the speech reserve is measured.
- Speech reserve: not estimated. The repository requires a measured reserve for the
  NeMo-Speech.cpp service, and so does this report.
- Weight sizes are exact file sizes taken from the Hugging Face repositories at research
  time, not parametric guesses.
- Voice turns are short. KV cache is sized by a short `--max-model-len`, not by a model's
  advertised maximum context, per the repository's memory guidance.

## Terminology: Uncensored and Abliterated

"Uncensored" is a publisher description. It is not a technical property and it does not
prove the absence of refusals. A publisher can apply it to a model ablated with refusal
directions, a model fine-tuned on unfiltered data, or a model whose card simply asserts
user control. The Dolphin 3.0 card, for example, says "Dolphin does not impose its ethics
or guidelines on you" and links to the authors' position on uncensored models, describing
a dataset-curation approach rather than a weight modification [5].

"Abliterated" is a modification technique. It removes or perturbs the model components
associated with refusal behavior, building on the research finding that refusal in language
models is mediated by a small number of directions (Arditi and others, 2024) [6]. Two
implementations dominate the 2026 roster:

- The huihui-ai lineage uses `remove-refusals-with-transformers` (Sumandora) or llama.cpp's
  control-vector tooling, ablates a subset of layers, and documents which layers were
  touched in each card [3][7].
- The p-e-w lineage uses Heretic, an open toolkit that performs Arbitrary-Rank Ablation
  (ARA) with published per-model parameters and a reproducibility recipe; the Heretic 2.0
  card for Qwen3.5-4B documents ablation of layers 7 through 26 with named steering
  weights, and reports its own before-and-after refusal counts (11 of 100 prompts refused
  after ablation, versus 99 of 100 before) and KL divergence (0.0285) [8]. Those numbers
  are publisher-reported evaluations on the publisher's own prompt set, and this research
  did not independently replicate them.

Neither term guarantees behavior. The Heretic 2.0 card's own table shows residual
refusals, and huihui-ai cards carry explicit warnings that outputs may still be
inappropriate and that the builds are crude, proof-of-concept implementations. All
behavioral claims in this report that were not independently tested are labeled as
publisher claims.

## Compatibility Tiers

Each release is assigned exactly one tier:

- **Documented on DGX Spark.** The model's publisher (the base publisher or the
  derivative publisher) documents DGX Spark as supported hardware, and nothing in the
  derivative breaks that documented path.
- **Likely compatible; not tested on DGX Spark.** Weights fit the measured-memory model
  with headroom, an arm64-capable runtime path exists for the architecture, and no
  documented blocker was found. No DGX Spark execution was performed.
- **Not currently compatible.** Weights exceed the practical memory budget even at the
  smallest published quantization, or a documented runtime requirement (for example a
  model-specific kernel fork) has no supported path on this platform.

Open weights and parameter counts alone never establish support. Every tier assignment
below cites its evidence, and every "likely compatible" statement is a pre-test
assessment, not a result.

## Candidate Releases

Ten underlying releases met the inclusion criteria: one is documented on DGX Spark,
six are likely compatible but untested, and three are not currently compatible. File
sizes below are exact downloads
observed on the Hugging Face repositories on December 14, 2026. Dates are repository
creation dates unless stated otherwise. "Not documented" means the field could not be
verified from a primary source at research time.

### 1. huihui-ai/Huihui-Qwen4-35B-A3B-abliterated

- Exact IDs: `huihui-ai/Huihui-Qwen4-35B-A3B-abliterated` (safetensors) and
  `huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF` (GGUF companion). Safetensors revision
  `ab982bc91941d8fb1404683ba9e8d3baef3ebe39`; GGUF revision
  `cd4a6a66a2fa23be677e1fca1a415361aa894ecb` at research time [3][7].
- Publisher and date: huihui-ai, December 9, 2026 (GGUF repository last modified
  December 13, 2026).
- Parameters and architecture: base `Qwen/Qwen4-35B-A3B` [9]. 35B total parameters with
  3B active, plus a 20B n-gram embedding and a 2B multi-token prediction module. Hybrid
  architecture: 40 layers of gated DeltaNet linear attention and Qwen sparse attention,
  with 256 experts (8 routed plus 1 shared per token). Multimodal: vision encoder with
  image and video input.
- Context: 1,048,576 tokens native.
- License: Apache 2.0 (derivative and base) [7][9].
- Actual downloadable weights: safetensors build with 56.82B parameters (about 114 GB
  across 33 shards); GGUF builds from 21.3 GB (UD-IQ1_S) through 35.2 GB (UD-Q4_K_M,
  23.66 GB plus an 11.52 GB shared expert shard) to about 112.8 GB (BF16), plus a 0.9 GB
  vision projector [3][7].
- Quantization: GGUF only (unsloth dynamic quants plus ISTA-DASLab GSQ-RCO mixed-precision
  quants). The safetensors build is BF16.
- Documented method or claim: "uncensored version ... created with abliteration"; only
  layers 3 through 31 ablated (0-indexed); an `abliterated-patch-all` directory ships
  per-layer patches so users can adjust ablation strength; the card calls the build a
  crude proof of concept [7].
- Runtime requirements: the GGUF cards document llama.cpp with CUDA for serving and an
  Ollama tag (`huihui_ai/Qwen4-abliterated`) [7]. vLLM lists the `Qwen4MoeForConditionalGeneration`
  architecture with this model as the example [2]. The base card points to vLLM, SGLang,
  llama.cpp, and Ollama support [9].
- Memory estimate: GGUF UD-Q4_K_M at 35.2 GB fits the 90 to 100 GB planning budget with
  substantial KV cache headroom and, after a measured speech reserve, co-located speech.
  The 114 GB safetensors build does not fit. Assumptions: short voice context, 273 GB/s
  unified bandwidth, reserve measured rather than estimated.
- Compatibility tier: **Likely compatible; not tested on DGX Spark.** Evidence: exact
  weight fit above; documented CUDA llama.cpp path and vLLM architecture listing; arm64
  constraint applies to the container, not the weights. The derivative was not executed
  on DGX Spark.
- Voice-agent relevance: high for a cascaded pipeline. 3B active parameters with linear
  attention give fast prefill and decode on bandwidth-limited hardware, the documented
  license is Apache 2.0, and tool calling is documented. It is a text-plus-image model, not
  an audio-native Omni model, so it requires ASR and TTS services.

### 2. huihui-ai/Huihui-Qwen3.8-27B-abliterated

- Exact IDs: `huihui-ai/Huihui-Qwen3.8-27B-abliterated` and
  `huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF` (revision
  `c4b90228246aef7ecc6cb2be9d80575a911a0f3a`; prior revision `d42ca89` documented for
  rollback) [3][10].
- Publisher and date: huihui-ai, August 16, 2026 (GGUF repository last modified
  November 15, 2026). Most-downloaded ablated build in this roster at research time
  (about 4.9 million downloads).
- Parameters and architecture: base `Qwen/Qwen3.8-27B` [11]. 27B dense parameters, 64
  layers of gated DeltaNet linear attention and gated full attention, native vision
  encoder, multi-token prediction module trained in.
- Context: 262,144 tokens native, extensible to 1,000,000.
- License: Apache 2.0 (derivative and base).
- Actual downloadable weights: safetensors BF16 (54.66 GB GGUF-equivalent observed; the
  safetensors repository mirrors the BF16 size); GGUF builds from 6.6 GB (Ternary-Bonsai
  2-bit PTQ) through 16.8 GB (Q4_K), 17.4 GB (UD-Q4_K_XL), 20.9 GB (Q4_K_L), 29.0 GB
  (Q8_0), to 54.7 GB (BF16), plus a 0.93 GB vision projector [3][10].
- Quantization: broad GGUF matrix including unsloth dynamic quants, ISTA-DASLab GSQ-RCO
  mixed-precision quants, and PrismML ternary builds.
- Documented method or claim: abliteration via `remove-refusals-with-transformers`; the
  card's latest update documents ablation of layers 18 through 51, with the multi-token
  prediction and vision modules unmodified, and notes that this retains more original
  performance than the earlier build (first 15 layers unablated) [10].
- Runtime requirements: llama.cpp (the card's GGUF metadata reports architecture
  `qwen35` and 262,144 context) and Ollama (`huihui_ai/Qwen3.8-abliterated`); vLLM lists
  the Qwen3.5-generation architecture family that this model belongs to [2][10].
- Memory estimate: Q4_K at 16.8 GB leaves very large headroom; even Q8_0 at 29.0 GB fits
  comfortably alongside a measured speech reserve. The 54.7 GB BF16 build fits only
  without co-located speech under the planning assumptions.
- Compatibility tier: **Likely compatible; not tested on DGX Spark.** Evidence: exact
  weight fit, documented llama.cpp and Ollama paths, vLLM architecture coverage.
- Voice-agent relevance: highest confidence in this roster because of its download
  volume, mature quant matrix, and moderate size. Text-plus-image; cascaded pipeline
  only.

### 3. huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated

- Exact IDs: `huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated` (safetensors) and
  `huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF` (revision
  `cbc7fba13f1939ac3fa42b18d77ccf43847d74ef`) [3][12].
- Publisher and date: huihui-ai, September 29, 2026 (safetensors) and October 11, 2026
  (GGUF v2, last modified November 9, 2026).
- Parameters and architecture: base `Qwen/Qwen3.8-Flash-Next` (exact parameter count not
  stated on the derivative card). The Q8_0 GGUF build totals about 188 GB, which implies
  a model on the order of 175 to 180B parameters; mixture-of-experts with efficient-thinking
  training [3][12].
- Context: Not documented on the derivative card; the GGUF cards carry a 262,144-token
  serving example.
- License: qwen-community-1.0 (the card's `license: other` resolves to the Qwen community
  license) [12]. Review required before commercial use.
- Actual downloadable weights: smallest published quantization is the Swift GSQ-RCO
  IQ2_XS build at about 68.2 GB (two shards); IQ3_XXS about 76.0 GB; Q4_K_XL about
  211 GB; Q8_0 about 188 GB [3].
- Quantization: GGUF only in the v2 repository (unsloth dynamic quants plus Swift
  GSQ-RCO).
- Documented method or claim: abliteration; the card notes the ablation was donated and
  released as-is [12].
- Runtime requirements: llama.cpp; an ablation patch flow re-applies the refusal removal
  to newer unsloth quant releases.
- Memory estimate: the smallest published quantization (about 68.2 GB) fits within the
  90 to 100 GB combined planning budget, leaving roughly 20 to 30 GB for KV cache,
  runtime overhead, and possibly a co-located speech service. That headroom holds only
  with a short `--max-model-len`; the documented 262,144-token serving context cannot be
  supported alongside speech on this pool. The active-parameter count is not documented,
  so decode latency on a 273 GB/s unified pool is unknown.
- Compatibility tier: **Likely compatible; not tested on DGX Spark**, for a short-context
  standalone or text-first configuration, and potentially for a co-located voice
  configuration if the measured memory budget holds. Evidence: the minimum published
  quantization fits the planning budget, and no cited hard runtime blocker applies
  (llama.cpp is the documented GGUF path, and vLLM lists the Qwen3.5-generation and
  Qwen4 MoE architecture families this model derives from) [2]. Validation risks: memory
  headroom is tight, the 2-bit-class quantization is aggressive and unvalidated, and
  latency is unproven. Do not assume fast responses or that speech co-location fits
  without measurement.
- Voice-agent relevance: conditionally usable as the LLM slot for short-context voice
  turns if memory and latency validation pass. Treat it as experimental, not a default.

### 4. huihui-ai/Huihui-GLM-5.3-Flash-abliterated-GGUF

- Exact ID: `huihui-ai/Huihui-GLM-5.3-Flash-abliterated-GGUF` [13].
- Publisher and date: huihui-ai, September 26, 2026.
- Parameters and architecture: base `zai-org/GLM-5.3-Flash` [14]. 320B total parameters
  with 18B active; hybrid sparse and linear attention; natively multimodal (image, video,
  audio input markers in the tokenizer); manifold-constrained hyper-connections.
- Context: 1,048,576 tokens.
- License: MIT (derivative card and base card) [13][14].
- Actual downloadable weights: GGUF companion only; the card pulls unsloth's GLM-5.3-Flash
  quants, whose smallest published build (UD-IQ1_S) totals about 93 GB across three
  shards [13][15].
- Quantization: unsloth dynamic GGUF quants (UD-IQ1_S through UD-Q6_K_XL, BF16, Q8_0).
- Documented method or claim: abliteration via `remove-refusals-with-transformers`; only
  layers 15 through 35 ablated, expert modules untouched [13].
- Runtime requirements: at release, the card documents running under the unslothai
  llama.cpp fork (glm5next branch), while also noting that current llama.cpp added
  official support; vLLM lists `Glm5NextForConditionalGeneration` for the base
  architecture [2][13][15].
- Memory estimate: 93 GB at the smallest quant exceeds the practical 90 to 100 GB
  planning budget before KV cache, runtime overhead, or speech.
- Compatibility tier: **Not currently compatible.** Evidence: minimum published
  quantization size, plus a documented fork requirement at release time.
- Voice-agent relevance: strong agentic model, but memory-incompatible on this hardware.

### 5. huihui-ai/Huihui-DeepSeek-V4.1-Flash-1017-abliterated-GGUF

- Exact ID: `huihui-ai/Huihui-DeepSeek-V4.1-Flash-1017-abliterated-GGUF` [16].
- Publisher and date: huihui-ai, October 25, 2026.
- Parameters and architecture: base `deepseek-ai/DeepSeek-V4.1-Flash-1017` [17]. Parameter
  count: Not documented on the base card. The underlying unsloth GGUF totals about 748 GB
  across quants, with the smallest build (UD-IQ1_S) at roughly 233 GB of unique weight
  shards, which places the model far beyond desktop memory regardless of exact count
  [16][18].
- Context: 1,048,576 tokens (base card and GGUF metadata).
- License: MIT (derivative card and base card) [16][17].
- Actual downloadable weights: patch-only distribution. The repository ships ablation
  patches that the user applies to unsloth or ISTA-DASLab quantizations of the base
  model; full patched quants are not hosted directly [16].
- Quantization: inherits unsloth dynamic and ISTA-DASLab GSQ-RCO quant targets
  (UD-IQ1_S upward).
- Documented method or claim: abliteration performed entirely in llama.cpp's GGUF space
  via the control-vector generator; only attention-output tensors in layers 11 through 28
  ablated (18 tensors total), expert system untouched [16].
- Runtime requirements: llama.cpp b11870 or newer; vLLM lists `DeepseekV4ForCausalLM`
  for the base architecture [2][16].
- Memory estimate: smallest target quantization is about 233 GB before KV cache, several
  times the entire unified memory.
- Compatibility tier: **Not currently compatible.** Evidence: minimum published
  quantization size.
- Voice-agent relevance: moot on this hardware; noted because it is a current release in
  the lineage.

### 6. huihui-ai/Huihui-Mistral-Large-4-1T-A52B-abliterated-GGUF

- Exact ID: `huihui-ai/Huihui-Mistral-Large-4-1T-A52B-abliterated-GGUF` [19].
- Publisher and date: huihui-ai, November 25, 2026.
- Parameters and architecture: base `mistralai/Mistral-Large-4-1T-A52B` [20]. About
  1 trillion total parameters with 52B active; 128 routed experts; natively multimodal
  (Pixtral-style vision encoder); ships an embedded DSpark speculative-decoding draft
  head.
- Context: 1,048,576 tokens.
- License: Mistral Ecosystem Open-Weight License (derivative card tags MIT, but the base
  license is the Mistral Ecosystem license, which restricts Model-as-a-Service operation).
  The derivative card does not restate these terms; review required [19][20].
- Actual downloadable weights: patch-only distribution over unsloth quants (UD-IQ1_S,
  UD-IQ1_M, UD-IQ2_XXS, UD-IQ3_XXS, UD-Q2_K_XL, UD-Q3_K_XL), where the ablated tensors
  are replaced with Q3_K-quantized weights [19].
- Quantization: inherits unsloth dynamic GGUF quants; even the official NVFP4 checkpoint
  for the base model, which Mistral targets at Blackwell data-center GPUs, remains a
  multi-hundred-GB artifact [20].
- Documented method or claim: abliteration in GGUF space via llama.cpp's control-vector
  generator [19].
- Memory estimate: far beyond 128 GB at every published quantization.
- Compatibility tier: **Not currently compatible.** Evidence: parameter scale and
  Mistral's own multi-GPU serving recipe (tensor parallel size 8) [20].
- Voice-agent relevance: none on this hardware.

### 7. huihui-ai/Huihui-Inkling-2-Mini-abliterated

- Exact IDs: `huihui-ai/Huihui-Inkling-2-Mini-abliterated` (safetensors, revision
  `8a94bbc9ab5eed56161a4e0e8e13880408b16a76`) and `huihui-ai/Huihui-Inkling-2-Mini-abliterated-GGUF`
  [21].
- Publisher and date: huihui-ai, December 1, 2026.
- Parameters and architecture: base `thinkingmachines/Inkling-2-Mini` [22]. Multimodal
  autoregressive looped transformer; 24-layer decoder with sparse mixture-of-experts;
  text and image in, text out. The base card documents 26.4B parameters with 3.4B active
  per pass, and 5.4B effective active parameters per token because the looped layers run
  three passes. The base checkpoint distributes at about 20 GB in mixed NVFP4 and MXFP8
  precisions.
- Context: up to 1,000,000 tokens per the current base card; the derivative card does not
  restate a context length.
- License: Apache 2.0 (derivative card and base card) [21][22].
- Actual downloadable weights: one 19.5 GB safetensors checkpoint (modelopt-quantized,
  about 26.4B parameters in U8, F8_E4M3, and BF16 tensors) plus a 0.6 GB multi-token
  prediction file; a GGUF companion exists [21].
- Quantization: modelopt 8-bit-class mixed precision (derivative); GGUF companion builds.
- Documented method or claim: abliteration via `remove-refusals-with-transformers`; only
  layers 8 through 12 ablated, expert part untouched [21].
- Runtime requirements: the base card documents inference through Hugging Face
  Transformers, SGLang, vLLM, TokenSpeed, NVIDIA NIM and Dynamo, Unsloth, llama.cpp, and
  Ollama, and its required-hardware section states "1x NVIDIA DGX Spark" explicitly [22].
  vLLM lists `Inkling2LoopForConditionalGeneration` [2].
- Memory estimate: 19.5 GB weights fit with very large headroom.
- Compatibility tier: **Documented on DGX Spark**, with one caveat: the documentation is
  the base publisher's, and the derivative publisher did not re-test on DGX Spark. The
  ablation modifies a small subset of layers and does not change the architecture, so
  the documented path carries over; this research did not execute it.
- Voice-agent relevance: the strongest form of evidence in this report. Text-plus-image
  only, so it still requires ASR and TTS for voice.

### 8. p-e-w/Qwen3.5-4B-heretic-2.0

- Exact ID: `p-e-w/Qwen3.5-4B-heretic-2.0` [8].
- Publisher and date: p-e-w (Heretic project), November 1, 2026.
- Parameters and architecture: base `Qwen/Qwen3.5-4B` [8]. 4B parameters, 32 layers of
  gated DeltaNet linear attention and gated full attention, vision encoder.
- Context: 262,144 tokens native (base card).
- License: Apache 2.0 (derivative card and base license link).
- Actual downloadable weights: safetensors, a few gigabytes at BF16 scale; exact shard
  sizes not restated on the card (not material at this size).
- Quantization: none published by this derivative; the model is small enough that BF16
  serving is routine.
- Documented method or claim: decensored with Heretic v2.0.0 using Arbitrary-Rank
  Ablation with fully published parameters (start layer 7, end layer 26, named steering
  weights); the card documents a reproducibility recipe and reports 11 of 100 refusals
  after ablation versus 99 of 100 before, with KL divergence 0.0285 [8].
- Runtime requirements: Hugging Face Transformers; vLLM lists the Qwen3.5 architecture
  family [2].
- Memory estimate: under 10 GB at BF16; trivially fits, leaving nearly the entire pool
  for KV cache and speech.
- Compatibility tier: **Likely compatible; not tested on DGX Spark.** Evidence: size,
  mainstream architecture, and listed vLLM support. The 4B class is weak for complex
  voice-agent turns, which caps its practical relevance.
- Voice-agent relevance: usable as a low-latency small-slot model or subagent, not as a
  primary conversational brain.

### 9. p-e-w/gpt-oss-20b-heretic-ara-v4

- Exact ID: `p-e-w/gpt-oss-20b-heretic-ara-v4` [23].
- Publisher and date: p-e-w, April 2, 2026.
- Parameters and architecture: base OpenAI `gpt-oss-20b` (mxfp4 and 8-bit mix, harmony
  response format).
- Context: Not documented on the derivative card.
- License: Apache 2.0 per the derivative card tags; the base model is an OpenAI open-weights
  release under Apache 2.0.
- Actual downloadable weights: safetensors at roughly 20 GB scale (8-bit and MXFP4
  tensors) [23].
- Quantization: modelopt-style mixed precision as published.
- Documented method or claim: Heretic ARA v4; the card tags decensored, ablated,
  uncensored [23].
- Runtime requirements: vLLM (tagged by the publisher) and Ollama; Ollama documents
  gpt-oss 20b on DGX Spark decoding at 58.27 tokens per second at MXFP4 [2][4].
- Memory estimate: about 20 GB fits with large headroom.
- Compatibility tier: **Likely compatible; not tested on DGX Spark.** Evidence: size,
  documented Ollama support for the base weights on this exact hardware.
- Voice-agent relevance: high for latency-sensitive slots; OpenAI's harmony format needs
  adapter work in the agent pipeline.

### 10. cognitivecomputations/Dolphin3.0-Mistral-24B

- Exact ID: `cognitivecomputations/Dolphin3.0-Mistral-24B` (GGUF builds via the bartowski
  mirror referenced on the card) [5].
- Publisher and date: Cognitive Computations (Eric Hartford and others), January 2025
  (Dolphin 3.0 collection). Included as a carryover flagship, not a 2026 release.
- Parameters and architecture: base `mistralai/Mistral-Small-24B-Base-2501`. 23.57B
  dense parameters, 24B-class Mistral architecture, text only.
- Context: Not documented on the derivative card.
- License: Apache 2.0 [5].
- Actual downloadable weights: BF16 safetensors at about 47 GB; GGUF builds of about
  13 GB (Q4-class) via the linked mirror; the card documents a 13 GB Ollama create flow.
- Quantization: GGUF via the community mirror; not restated on the card.
- Documented method or claim: no weight ablation. The card positions the model as
  steerable and not imposing ethics or guidelines, and links the authors' uncensored-model
  statement [5].
- Runtime requirements: Transformers, vLLM, SGLang, Ollama per the card.
- Memory estimate: 13 GB-class GGUF fits with very large headroom.
- Compatibility tier: **Likely compatible; not tested on DGX Spark.** Evidence: size and
  mainstream architecture.
- Voice-agent relevance: proven instruct and function-calling behavior with low
  refusal; a practical conservative pick. It is the oldest model in the roster.

## Quantization Ecosystem and Mirrors

Several high-download repositories repackage the same underlying ablations and do not
count as separate releases. Examples observed at research time: `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`
and `SC117/Qwen4-35B-A3B-abliterated-Strata` (tensor-transplant and Strata repacks of the
Qwen4 ablation), `orcarouter/Qwen4-35B-A3B-abliterated-GGUF`, `Kujirachan/Qwen4-35B-A3B-CHiPS-Abliterated-GGUF`,
`0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF` (a Heretic-method ablation of
the same Qwen3.8-27B base with imatrix quants), `mradermacher` GGUF mirrors of huihui-ai
builds, and multiple `Huihui-Qwen3.8-27B-Heretic` repacks by other uploaders. Third-party
repacks add supply-chain risk: a November 2026 report documented trojanized GGUF files in
uncensored-model repositories on the Hub [24]. If you use a mirror, verify the publisher,
the base-model lineage, and file hashes against the primary build.

## Surveyed but Not Qualifying

- TheDrummer (for example `TheDrummer/Artemis-31B-v1.2`, September 25, 2026, a Gemma 4
  31B roleplay fine-tune): the card does not document an uncensored or ablated claim or
  method, so it fails the inclusion criteria even though the community treats the
  catalog as low-refusal. Gemma licensing also restricts use.
- Orenguteng (Llama 3.1 8B Lexi Uncensored line): last releases date to 2024; not a
  current release.
- mlabonne (for example `Meta-Llama-3.1-8B-Instruct-abliterated`, `gemma-3-27b-it-abliterated`):
  historically central to abliteration branding, but the catalog's ablated releases date
  to 2024 and 2025; no 2026 ablated release was found in the publisher's list.
- `wangzhang/gemma-4-31B-it-abliterated` and similar Gemma 4 ablations: current and
  downloadable, but excluded from the shortlist pending review of the Gemma license terms,
  since the base publisher's terms, not the derivative's, govern redistribution.

## Voice-Agent Shortlist

For a Nemotron Voice Agent deployment on DGX Spark, the community model would replace
the supported Nemotron weights in the large language model slot of a cascaded pipeline.
None of the candidates is an audio-native Omni model; every candidate requires the ASR
and TTS services described in the repository's single-GPU stack, and the Omni
deployments in this repository perform their own ASR, which none of these text-plus-image
models can do.

Shortlist, in order:

1. `huihui-ai/Huihui-Qwen4-35B-A3B-abliterated` GGUF UD-Q4_K_M (about 35 GB). Best
   combination of recency (December 9, 2026), Apache 2.0 licensing, documented refusal
   removal with adjustable patches, low active-parameter compute, and headroom for
   co-located speech. Serve through the documented llama.cpp CUDA path or the listed
   vLLM architecture; not yet executed on DGX Spark.
2. `huihui-ai/Huihui-Qwen3.8-27B-abliterated` GGUF Q4_K or UD-Q4_K_XL (17 to 18 GB).
   The most-downloaded build in the roster with the broadest quant matrix and the
   strongest evidence of a working ecosystem.
3. `huihui-ai/Huihui-Inkling-2-Mini-abliterated` (about 20 GB). The only candidate whose
   base publisher documents DGX Spark as supported hardware. Use it when you want the
   documented path over the newest weights.
4. `cognitivecomputations/Dolphin3.0-Mistral-24B` (about 13 GB at Q4-class) as a
   conservative, proven fallback with explicit user-control positioning.
5. `huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF` at the smallest Swift
   GSQ-RCO IQ2_XS build (about 68 GB), experimental only: it fits the planning budget
   only at short context, latency is unproven on a 273 GB/s unified pool, and the
   2-bit-class quantization needs output-quality validation before any voice use.

## Blockers and Risks

- Arm64 images. DGX Spark is aarch64. Every serving image you build (vLLM or llama.cpp
  based) must be arm64, including the speech sidecar images, per the repository's DGX
  Spark platform reference.
- Architecture and kernel freshness. Qwen4 MoE, GLM-5.3-Flash, DeepSeek-V4, and Inkling
  2 Mini are 2026 architectures. Confirm the exact vLLM or llama.cpp version in your
  image lists the architecture before you commit; the huihui-ai DeepSeek build already
  requires llama.cpp b11870 or newer.
- Quantization kernels. NVFP4 and mixed-precision MoE paths on compute capability 12 are
  the actively moving parts in vLLM; GGUF builds lean on llama.cpp CUDA kernels instead.
  Budget a first-boot kernel compile and a persistent kernel cache, per the repository's
  single-GPU guidance.
- Licenses, per release as documented on the cards cited in the roster. Apache 2.0:
  `Huihui-Qwen4-35B-A3B-abliterated` (derivative and base), `Huihui-Qwen3.8-27B-abliterated`
  (derivative and base), `Huihui-Inkling-2-Mini-abliterated` (derivative and base),
  `p-e-w/Qwen3.5-4B-heretic-2.0`, `p-e-w/gpt-oss-20b-heretic-ara-v4` (derivative card
  tags), and `Dolphin3.0-Mistral-24B`. MIT: `Huihui-GLM-5.3-Flash-abliterated-GGUF` and
  `Huihui-DeepSeek-V4.1-Flash-1017-abliterated-GGUF` (derivative and base cards).
  qwen-community-1.0: `Huihui-Qwen3.8-Flash-Next-abliterated`; review the Qwen community
  terms before product use. Mistral Ecosystem Open-Weight License: the Mistral Large 4
  base; the derivative card tags MIT, which does not override the base publisher's
  terms, so review is required, and operating the model as a service needs a separate
  Mistral commercial license. Even the permissive licenses carry notice and
  redistribution conditions; confirm each with counsel before you ship.
- Memory honesty. 128 GB is the physical pool, not the serving budget. Plan against
  measured available memory, leave an operating system and container reserve, measure the
  speech reserve with NeMo-Speech.cpp resident, and remember that any speculative-decoding
  draft model counts as a second resident model.
- Distribution risk. Press reports from October and November 2026 describe Hugging Face
  removing or gating some uncensored repositories [25]. Pin revisions, mirror weights you
  depend on, and treat download counts as a point-in-time signal.
- Safety posture. These builds are publisher-described as proof-of-concept refusals
  removal with explicit warnings about sensitive outputs. Operate them behind your own
  review, filtering, and monitoring controls, and keep behavioral expectations labeled as
  publisher claims until you evaluate them yourself.

## Gaps and Limitations

- No DGX Spark hardware was available. Nothing here was executed; all tiers are evidence
  assessments. "Likely compatible" means fits memory with documented runtime support, not
  tested.
- The Hugging Face API metadata (dates, downloads, file sizes) is point-in-time as of
  December 14, 2026.
- Some base publishers do not state parameter counts (DeepSeek-V4.1-Flash-1017). Those
  fields are marked Not documented rather than estimated.
- Refusal and benchmark numbers are publisher-reported. This research did not run
  independent refusal or capability evaluations.
- The roster is broad but not exhaustive; the Hub-wide `abliterated` search returned
  thousands of repositories, and this report prioritizes publishers with documented
  method claims and substantial distribution.

## Sources

1. NVIDIA, DGX Spark User Guide, Hardware Overview. https://docs.nvidia.com/dgx/dgx-spark/hardware.html
2. vLLM documentation, Supported Models. https://docs.vllm.ai/en/latest/models/supported_models.html
3. Hugging Face Hub API model metadata (GGUF and weight file sizes from the `siblings`
   LFS listings in these responses; verified to resolve, HTTP 200, on December 14, 2026):
   https://huggingface.co/api/models/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF ;
   https://huggingface.co/api/models/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF ;
   https://huggingface.co/api/models/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF ;
   https://huggingface.co/api/models/unsloth/GLM-5.3-Flash-GGUF ;
   https://huggingface.co/api/models/unsloth/DeepSeek-V4.1-Flash-1017-GGUF ;
   https://huggingface.co/api/models/huihui-ai/Huihui-Inkling-2-Mini-abliterated ;
   https://huggingface.co/api/models/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated ;
   https://huggingface.co/api/models/dphn/Dolphin3.0-Mistral-24B
4. Ollama, NVIDIA DGX Spark performance. https://ollama.com/blog/nvidia-spark-performance
5. cognitivecomputations, Dolphin3.0-Mistral-24B model card. https://huggingface.co/cognitivecomputations/Dolphin3.0-Mistral-24B
6. Arditi and others, Refusal in Language Models Is Mediated by a Single Direction, 2024. https://arxiv.org/abs/2406.11717
7. huihui-ai, Huihui-Qwen4-35B-A3B-abliterated model card. https://huggingface.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated
8. p-e-w, Qwen3.5-4B-heretic-2.0 model card. https://huggingface.co/p-e-w/Qwen3.5-4B-heretic-2.0
9. Qwen, Qwen4-35B-A3B model card. https://huggingface.co/Qwen/Qwen4-35B-A3B
10. huihui-ai, Huihui-Qwen3.8-27B-abliterated model card. https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated
11. Qwen, Qwen3.8-27B model card. https://huggingface.co/Qwen/Qwen3.8-27B
12. huihui-ai, Huihui-Qwen3.8-Flash-Next-abliterated model card. https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated
13. huihui-ai, Huihui-GLM-5.3-Flash-abliterated-GGUF model card. https://huggingface.co/huihui-ai/Huihui-GLM-5.3-Flash-abliterated-GGUF
14. Z.ai, GLM-5.3-Flash model card. https://huggingface.co/zai-org/GLM-5.3-Flash
15. unsloth, GLM-5.3-Flash-GGUF repository. https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF
16. huihui-ai, Huihui-DeepSeek-V4.1-Flash-1017-abliterated-GGUF model card. https://huggingface.co/huihui-ai/Huihui-DeepSeek-V4.1-Flash-1017-abliterated-GGUF
17. DeepSeek, DeepSeek-V4.1-Flash-1017 model card. https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017
18. unsloth, DeepSeek-V4.1-Flash-1017-GGUF repository. https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF
19. huihui-ai, Huihui-Mistral-Large-4-1T-A52B-abliterated-GGUF model card. https://huggingface.co/huihui-ai/Huihui-Mistral-Large-4-1T-A52B-abliterated-GGUF
20. Mistral AI, Mistral-Large-4-1T-A52B model card. https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B
21. huihui-ai, Huihui-Inkling-2-Mini-abliterated model card. https://huggingface.co/huihui-ai/Huihui-Inkling-2-Mini-abliterated
22. Thinking Machines, Inkling-2-Mini model card. https://huggingface.co/thinkingmachines/Inkling-2-Mini
23. p-e-w, gpt-oss-20b-heretic-ara-v4 model card. https://huggingface.co/p-e-w/gpt-oss-20b-heretic-ara-v4
24. AI/TLDR, Malicious GGUF models on Hugging Face (secondary source; supply-chain report). https://ai-tldr.dev/releases/malspark-malicious-gguf-models-hugging-face/
25. Pasquale Pillitteri, Hugging Face bans first uncensored models (secondary source; press report). https://pasqualepillitteri.it/en/news/27102/hugging-face-bans-uncensored-models-kimi-k27-code
