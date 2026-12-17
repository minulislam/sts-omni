# Frontend/Backend Live Cascaded Example

The Pipecat server runs the same pipeline for the Bluebird Cafe UI bot and Live API sessions. It uses automatic speech recognition (ASR), a talker large language model (LLM), and text-to-speech (TTS). The talker replies, delegates, or waits. The backend does the delegated work. The frontend uses recent conversation to word backend replies and speaks when the caller is idle.

By default, the `cascade` frontend adapter runs ASR, a talker LLM, and TTS in Pipecat for both the Bluebird Cafe UI bot and Live API sessions. The `sts-omni` Compose recipe sets `STS_OMNI_CLIENT=true`, which switches Live API sessions to the experimental `minicpm` frontend adapter and the Kimi Code `harness` backend. You can also opt in to `minicpm` in `examples_registry.yaml`. The Bluebird Cafe UI bot always builds from `frontend.cascade` with its `llm` backend override. Both frontend adapters share the same delegation core. Refer to [Choose a Frontend Adapter](#choose-a-frontend-adapter).

![Frontend/Backend Live flow for the Bluebird Cafe example: ASR feeds the talker LLM, which speaks through TTS and delegates work through the request ledger to the backend LLM and the cafe tools](images/frontend-backend-live-flow.gif)

Open the repository UI to ask about the cafe menu, update a cart, or place an order. Each task card in the **Conversation** tab tracks one delegated request and shows the status of any jobs that request starts. If routing fails without assigning any jobs, the card's **Stage** field shows **Couldn't start**. The **Backend tools** section of the **Tools** tab lists the functions configured for the browser example. To connect your own app over WebRTC or WebSocket and supply its prompts and tools, follow the [Live Gateway guide](../../../../../docs/how-to/use-live-gateway.md).

Ask to place an order to start checkout. The café demo keeps orders in memory. The assistant interprets the spoken summary and caller's reply to check that the caller heard and approved the current items, options, quantities, and total. The café tool checks that a result from the current cart view or checkout preview finished playing before a later caller turn. A checkout preview supersedes earlier cart views, and cart changes invalidate prior playback evidence.

## Default Models

[`examples_registry.yaml`](../../../../../examples_registry.yaml) selects the models for each profile from [`services.yaml`](../../../../../services.yaml).

| Profile | ASR | Talker | Backend | TTS |
| --- | --- | --- | --- | --- |
| Cloud | Nemotron ASR Streaming English | Nemotron 3.5 Lightning 30B A3B | Nemotron 3.5 Super VL 120B A12B with reasoning | Magpie TTS Multilingual |
| Server | Nemotron ASR Streaming English NIM | Nemotron 3.5 Lightning 30B A3B NIM | Nemotron 3.5 Super VL 120B A12B NIM with reasoning | Magpie TTS Multilingual NIM |
| Single GPU | Nemotron Speech Streaming English 0.6B through NeMo-Speech.cpp | Nemotron 3.5 Lightning 30B A3B through vLLM | Nemotron 3.5 Lightning 30B A3B through vLLM with reasoning | Magpie TTS Multilingual through NeMo-Speech.cpp |

The talker uses the `llm` slot, and the backend uses `thinker-llm`. Each uses the first catalog entry available for the active recipe. The Server recipe can use Lightning for the backend when Super VL is unavailable. Restart the app to refresh the Live session catalog after changing models.

The ASR, talker, and TTS entries apply to the `cascade` frontend, including the repository UI bot. The `minicpm` frontend uses `frontend.minicpm.base_url` and `frontend.minicpm.model` instead of the ASR and talker slots. The `sts-omni` recipe pairs MiniCPM-o 4.5 with the Kimi Code `harness` backend instead of the catalog backend model.

## Running the Example

The Cloud recipe uses hosted services. The Server recipe requires a workstation with 3 GPUs. It uses GPU 0 for Lightning, ASR, and TTS, and GPUs 1 and 2 for Super VL. Single GPU supports workstations, DGX Spark, and Jetson Thor. For prerequisites, refer to [Getting Started](../../../../../docs/01-getting-started.md).

The `frontend-backend-live`, `frontend-backend-live/server`, and `frontend-backend-live/single-gpu` recipes serve the Bluebird Cafe UI bot with the `cascade` frontend. They do not deploy MiniCPM-o 4.5. To run MiniCPM-o 4.5, Kimi Code, and the `/sts-omni` voice coding client, follow [Run the STS Omni Voice Coding Recipe](#run-the-sts-omni-voice-coding-recipe).

Run these commands from the repository root for the cafe UI recipes.

1. Create `.env` only if it does not exist.

   ```bash
   test -f .env || cp .env.example .env
   ```

2. Set `NVIDIA_API_KEY` for Cloud or Server, or `HF_TOKEN` for Single-GPU.
3. [Log in to the NGC registry](../../../../../docs/01-getting-started.md#log-in-to-the-ngc-registry) for Server only.

4. Download the speech weights for Single-GPU only. Run the script as your user, not with `sudo`.

   ```bash
   bash scripts/download-nemo-speech-models.sh
   ```

5. Start one recipe. Replace `<recipe>` with `frontend-backend-live` for Cloud, `frontend-backend-live/server` for Server, or `frontend-backend-live/single-gpu` for Single-GPU.

   ```bash
   docker compose --profile <recipe> up -d
   ```

6. Open `https://localhost:7860/`. For connection issues, refer to [Browser Access](../../../../../docs/06-troubleshooting.md#browser-access).
7. Select **Connect**.
8. Allow microphone access if prompted.
9. Ask what teas the cafe has after the greeting. Expect a spoken reply and a delegated task in the **Conversation** tab.
10. Select **Disconnect** to end the session.
11. Stop the deployment with `docker compose --profile <recipe> down` using the same recipe.

For a [host-native run](../../../../../docs/01-getting-started.md#optional-local-development-without-docker), use `frontend-backend-live` as `pipecat.selection`. The browser procedure does not require `LIVE_API_TOKEN`; for an external client, follow [Use the Live Gateway](../../../../../docs/how-to/use-live-gateway.md).

### Run the STS Omni Voice Coding Recipe

The `sts-omni` Compose recipe runs four services: `minicpm-o-worker`, `minicpm-o-speech-worker`, `minicpm-o-gateway` (network alias `minicpm-o`, internal port `8006` only), and `sts-omni` (the Pipecat server with the `/sts-omni` browser client and the Kimi Code CLI). The two workers let the full-duplex transcription session and chat-mode speech session run concurrently; both load the model on the selected GPU, so actual unified-memory use must be benchmarked. This recipe is experimental and is not production-ready. The recipe builds and runs on an NVIDIA DGX Spark (GB10); measured results are in [Evaluation and Performance](../../../../../docs/04-evaluation-and-performance.md).

The GB10 worker image ([`Dockerfile.minicpm-o-gb10`](../../../../../docker/sidecars/Dockerfile.minicpm-o-gb10)) installs `torch` 2.10.0, `torchaudio` 2.10.0, and `torchcodec` 0.10.0 from the CUDA 13.0 (`cu130`) wheel index, plus `nvidia-npp` 13.3.0.6, and it sets `LD_LIBRARY_PATH=/usr/local/lib/python3.12/site-packages/nvidia/cu13/lib` so the bundled CUDA 13 libraries resolve on aarch64. The image also builds Decord 0.6.0 from the pinned `v0.6.0` source because no compatible ARM64 wheel exists; the build applies two FFmpeg 5 compatibility patches (`#include <libavcodec/bsf.h>` in `ffmpeg_common.h` and `const AVCodec *dec` in `video_reader.cc`) and compiles Decord without CUDA.

The following limitations remain on DGX Spark (GB10):

- A WebSocket session starts, but Kimi Code delegation fails with `Authentication required` because no Kimi provider is configured in this environment. Provision Kimi Code authentication before running coding tasks.
- The disconnected text-only `POST /v1/live/delegate` route returns HTTP 502 in this profile. Its default one-shot LLM adapter targets `nemotron-35-super-vl-vllm`, which the `sts-omni` recipe does not deploy.
- Turn-based non-streaming TTS fails with `has_audio=False` and a tensor-size mismatch; full-duplex realtime audio works.
- `minicpmo-utils` 1.0.5 requires `librosa` 0.9.0 while the app installs `librosa` 1.0.1; imports and current inference still work.
- PyTorch warns that GB10 compute capability 12.1 exceeds its listed 8.0-12.0 support range; CUDA inference works despite the warning.

You need an NVIDIA GPU host with Docker Compose 2.24.4 or newer, the NVIDIA Container Toolkit, and a local copy of the MiniCPM-o 4.5 model weights. The recipe requires `LIVE_API_TOKEN` and `MODEL_HOST_PATH`. It does not require `NVIDIA_API_KEY`, `HF_TOKEN`, or an NGC registry login. MiniCPM-o gateway and worker images build from the `OpenBMB/MiniCPM-o-Demo` source pinned at commit `47709a9210dfd71afa76c058e017fc8c4db5c8d2` in `deploy/minicpm-o/source/`, which Git ignores. The mounted [`deploy/minicpm-o/config.json`](../../../../../deploy/minicpm-o/config.json) disables official MiniCPM session recording.

Run these commands from the repository root.

1. Fetch and verify the pinned MiniCPM-o source. The script is idempotent and refuses to overwrite a mismatched or modified checkout.

   ```bash
   deploy/minicpm-o/prepare.sh
   ```

2. Export `LIVE_API_TOKEN` and the absolute host directory that holds your MiniCPM-o 4.5 weights. This profile reads shell environment variables, not `.env`. Optionally set `MINICPM_GPU_ID` to choose a GPU other than the default `0`.

   ```bash
   export LIVE_API_TOKEN='replace-with-a-long-random-token'
   export MODEL_HOST_PATH='/absolute/path/to/MiniCPM-o-4_5'
   ```

3. Build the app image and provision Kimi Code authentication into the `kimi-code-home` named volume. The container sets `KIMI_CODE_HOME=/data/kimi-code` so your login survives container restarts.

   ```bash
   docker compose --profile sts-omni build sts-omni
   docker compose --profile sts-omni run --rm --no-deps -it sts-omni kimi
   ```

   In the Kimi Code interface, enter `/login` to sign in with OAuth or a Kimi Platform API key, and then exit. You must provision this authentication yourself before the voice agent can run coding tasks.

4. Start the recipe.

   ```bash
   docker compose --profile sts-omni up --build
   ```

5. Open `https://localhost:7860/sts-omni`. Enter your `LIVE_API_TOKEN` and select **Connect voice**. The page exchanges the token for an HttpOnly session cookie and does not store the token.
6. Hold **Hold to talk** to speak, and release it to finish. Review or edit the transcript in the text box, and then select **Send instruction** (or press Ctrl+Enter or Cmd+Enter). Kimi Code receives only the text you send.
7. Select **Stop speaking** to stop reply playback without cancelling running agent tools. Select **Cancel task** to close the Live session. While voice is disconnected, **Send instruction** runs a text-only `POST /v1/live/delegate` request.
8. When Kimi Code requests permission for a tool call, review the approval card and select one of its offered options. Unanswered requests are denied after 120 s.
9. Stop the recipe with `docker compose --profile sts-omni down`. Add `-v` only if you also want to delete the saved `kimi-code-home` credentials.

## Configuration

Edit the `config` block of the `pipecat.examples.frontend-backend-live` entry in [`examples_registry.yaml`](../../../../../examples_registry.yaml), then restart the app. Omitted optional settings use the defaults in the corresponding settings model.

| Block | What It Controls |
| --- | --- |
| `frontend` | Frontend adapter for Live API sessions (`cascade` by default, or experimental `minicpm`) and its block. `STS_OMNI_CLIENT=true` selects `minicpm`. The UI bot always reads `frontend.cascade` for its talker model slot, [routing format](#talker-style), and [turn and speech settings](#turns-and-interruptions). Refer to [Choose a Frontend Adapter](#choose-a-frontend-adapter) and the [frontend settings](config_manager/schema.py). |
| `core` | Backend adapter, model slot, and delegation behavior. `llm` is the default; `STS_OMNI_CLIENT=true` selects `harness` with Kimi Code. Refer to [Choose a Backend Adapter](#choose-a-backend-adapter) and the [Core settings](delegation_core/config.py). |
| `ui_bot` | The cafe's channel and overrides for its backend prompt and tools. The shipped `ui_bot.core` selects `llm` for the UI. |

For credentials and backend endpoint APIs, refer to [Configure Services](../../../../../docs/how-to/configure-services.md#frontendbackend-live-backend-endpoints).

### Choose a Frontend Adapter

Set `config.frontend.adapter` to choose how Live API sessions handle caller audio and speech. The default is `cascade`. The `sts-omni` Compose service sets `STS_OMNI_CLIENT=true`, which overrides the Live selection to `minicpm`. The repository UI bot builds its pipeline from `config.frontend.cascade` regardless of this setting. Each adapter reads its own block under `config.frontend.<adapter>`, and omitted optional keys keep their defaults.

| Adapter | How It Runs the Frontend | Live Transport |
| --- | --- | --- |
| `cascade` (default) | Runs ASR, a talker LLM, and TTS in Pipecat. Uses the `frontend.cascade` block and serves the repository UI bot and ordinary Live sessions. | WebSocket and WebRTC |
| `minicpm` (`sts-omni` default, experimental) | Streams caller audio to a MiniCPM-o 4.5 Realtime endpoint. Uses the `frontend.minicpm` block. Selected by `STS_OMNI_CLIENT=true` or `frontend.adapter: minicpm`. | Primary WebSocket (`WS /v1/live/sessions`) only. WebRTC is not supported. |

The `frontend.minicpm` block accepts the following keys, validated by [`MiniCpmSettings`](adapter/minicpm.py).

| Key | Default | Purpose |
| --- | --- | --- |
| `base_url` | None (required) | HTTP or HTTPS base URL of the MiniCPM-o 4.5 Realtime server. The adapter derives `ws://` or `wss://` WebSocket URLs at `/v1/realtime?mode=audio` for caller audio and `/v1/realtime?mode=chat` for a separate chat session that speaks deterministic status summaries. |
| `model` | `MiniCPM-o-4.5-Realtime` | Model identifier sent to the MiniCPM-o endpoint. |
| `api_key_env` | `null` | Optional name of an environment variable that holds a bearer token for the endpoint. Export the variable in the server environment. Its name and value stay out of `GET /v1/live/info`. |
| `require_transcript_review` | `true` | Require the client to submit reviewed text with `response.item.create` and `response.create` before delegating. Set `false` to delegate complete valid proposals automatically. |
| `request_timeout_seconds` | `10.0` | Timeout in seconds for endpoint requests. |
| `max_transcript_chars` | `16000` | Maximum size in characters of an incomplete transcript buffer, from `128` to `64000`. Larger incomplete output is rejected. |

The shared factory also supplies `display_label` and `client_tool_timeout_seconds` from `core.delegation`. `MiniCpmSettings` accepts these fields for compatibility with the other frontend adapters; configure them under `core.delegation`, not `frontend.minicpm`.

The `minicpm` adapter treats streamed model output as untrusted transcript proposals. Only complete, valid JSON objects of exactly `{"type": "user_transcript", "text": "..."}` with non-empty text and no extra keys are accepted. Invalid, empty, or oversized proposals are rejected, and partial output is never delegated.

- **Review mode (`require_transcript_review: true`, default):** While a proposal is incomplete, the adapter emits display-only provisional `session.input_transcript.delta` events with `provisional: true`. When a complete valid proposal arrives, it emits `session.input_transcript.completed` with `text` and `proposal_id` and waits. It does not delegate until the client submits reviewed text with [`response.item.create` and `response.create`](../../../../../docs/how-to/use-live-gateway.md#continue-a-shared-response).
- **Automatic mode (`require_transcript_review: false`):** The adapter delegates each complete valid proposal as soon as it arrives, without waiting for browser review.

The registry's `frontend.minicpm` block points at the `sts-omni` Compose gateway. To opt in without the `sts-omni` recipe, set `frontend.adapter: minicpm` in [`examples_registry.yaml`](../../../../../examples_registry.yaml) and restart the app. If you run MiniCPM-o elsewhere, also update `base_url`.

```yaml
config:
  frontend:
    adapter: minicpm
    minicpm:
      base_url: http://minicpm-o:8006
      model: MiniCPM-o-4.5-Realtime
      api_key_env: null
      require_transcript_review: true
```

With `minicpm` selected, connect Live clients over `WS /v1/live/sessions`. Refer to [Use the Live Gateway](../../../../../docs/how-to/use-live-gateway.md#websocket). Settings under `frontend.cascade`, such as `talker_style` and `speech`, apply only to the `cascade` frontend.

Spoken replies use deterministic, server-authored text from [`adapter/summary.py`](adapter/summary.py), voiced through a separate MiniCPM-o chat session. The adapter speaks a fixed acknowledgement, coarse progress phrases such as editing files or working on tests, and completion, cancellation, or failure notices. It never speaks raw agent output, code, diffs, file paths, logs, or secrets. Full agent output stays in the client's text panel.

### Choose a Backend Adapter

For Live API sessions, set `config.core.backend.adapter` to one of the following values. The default is `llm`. The `sts-omni` Compose service (`STS_OMNI_CLIENT=true`) selects `harness`, whose registry block configures Kimi Code with `agent: acp`, `command: [kimi, acp]`, and `permission: browser`. To change the browser bot, set `config.ui_bot.core.backend.adapter`. Adapter settings under `core.backend` also apply to the browser bot unless you override them in `ui_bot.core.backend`.

| Adapter | How It Runs Work | Workers per Call |
| --- | --- | --- |
| `llm` (default) | Calls the backend model directly. Used by ordinary Live sessions and the UI bot. | 1 |
| `llm-agent` | Runs backend model workers. A conductor routes requests when more than one worker is enabled. | `core.backend.llm-agent.max_running` (3 by default) |
| `harness` (`sts-omni` default) | Runs workers and, for parallel work, a conductor through an Agent Client Protocol (ACP) agent such as Kimi Code or Hermes. | `core.backend.harness.max_running` (3 by default) |

With `permission: browser`, Kimi Code permission requests are sent to the authenticated browser through the [`BrowserPermissionBroker`](../../../../../src/nemotron_voice_agent/core/permission_broker.py). The server never auto-approves them, accepts only offered option IDs, and denies unanswered requests after 120 s. Set `permission: reject` to decline every permission request instead. Refer to [Browser Tool Permissions](../../../../../docs/how-to/use-live-gateway.md#browser-tool-permissions) and [Connect an Agent Harness](../../../../../docs/how-to/connect-an-agent-harness.md).

Set `core.delegation.result_format: speak_display` to separate spoken answers and optional screen details. The café bot enables it under `ui_bot.core.delegation` and groups screen details by request on the task card. For routing and interruption behavior, refer to the [Delegation Core](delegation_core/README.md).

Set `core.backend.llm-agent.conductor.strict_tool_arguments` to `true` if your Chat Completions endpoint supports strict function arguments and accepts the `submit_decision` schema. The default is `false`.

### Talker Style

Set `frontend.cascade.talker_style` by the model's service key, such as `nemotron-lightning`. The `json` default asks for a structured reply. For endpoints without JSON schema support, set `response_format: none` on the model's service entry. The experimental `tools` style requires an endpoint that streams tool calls with `tool_choice: "auto"`. In this mode, the frontend waits for the routing decision to complete before speaking. Refer to [Configure LLM](../../../../../docs/how-to/configure-llm.md#reasoning-parser--tool-calling-self-hosted).

### Turns and Interruptions

While the assistant speaks, the first recognized caller word starts a turn by default. Set `frontend.cascade.speech.interrupt_min_words` to require more words. Smart Turn checks pauses to decide when the caller has finished.

The Talker handles requests to stop speaking and delegates requests to stop, pause, or resume work. With per-sentence synthesis, the frontend keeps every sentence that finished playing before the interruption.

The Writer can present ready results while other work continues. The frontend tracks playback per result, so an interruption can leave unfinished results pending.

Set `TTS_STOP_FRAME_TIMEOUT_S` to adjust how long the TTS service waits for audio before closing an idle synthesis context. The default is 30 s, with a minimum of 5 s. This setting applies to the browser bot and Live API sessions.

The frontend can speak a progress update when the backend sends a new progress note. Set `frontend.cascade.delegation.progress_after_seconds` to change the initial delay of 8 seconds or to `null` to disable automatic progress updates.

### Prompts

[`prompts.yaml`](prompts.yaml) contains the `cafe` preset for the UI and the Live defaults under `agent_prompts`. To adapt the UI bot to another domain, update its talker prompt and greeting, `ui_bot.channel`, and the prompt and tools in `ui_bot.core.backend`. For Live prompt overrides, refer to [Frontend/Backend Live Prompt Catalog](../../../../../docs/how-to/configure-prompts.md#frontendbackend-live-prompt-catalog).

## Customization

| Path | Role |
| --- | --- |
| [`pipeline.py`](pipeline.py) and [`factory.py`](factory.py) | Entry points for the UI bot and Live sessions |
| [`frontend.py`](frontend.py) | Shared Pipecat pipeline builder for the cascade |
| [`adapter/registry.py`](adapter/registry.py) | Live frontend adapters (`minicpm` and `cascade`) |
| [`adapter/minicpm.py`](adapter/minicpm.py) and [`adapter/summary.py`](adapter/summary.py) | Direct MiniCPM-o realtime adapter and deterministic spoken summaries |
| [`delegation_core/`](delegation_core/README.md) | Work routing, tool authorization, and backend adapters |

For deployment and connection issues, refer to [Frontend/Backend Live Troubleshooting](../../../../../docs/06-troubleshooting.md#frontendbackend-live).
