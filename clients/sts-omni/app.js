const elements = Object.fromEntries(
  ["state", "token", "connect", "messages", "permissions", "transcript", "talk", "send", "stop", "cancel", "notice"].map((id) => [
    id,
    document.getElementById(id),
  ]),
);

let socket;
let model;
let sessionId;
let talking = false;
let audioContext;
let microphone;
let captureNode;
let playbackSources = new Set();
let nextPlayback = 0;
let assistantMessage;

function state(text) {
  elements.state.textContent = text;
}

function message(role, text) {
  const node = document.createElement("div");
  node.className = `message ${role}`;
  node.textContent = text;
  elements.messages.append(node);
  node.scrollIntoView({ block: "nearest" });
  return node;
}

function sendEvent(event) {
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(event));
}

async function authenticate() {
  const token = elements.token.value.trim();
  const headers = token ? { Authorization: `Bearer ${token}` } : {};
  const response = await fetch("/v1/live/browser-auth", { method: "POST", headers });
  if (!response.ok) throw new Error(`Gateway authentication failed (${response.status})`);
  const info = await fetch("/v1/live/info");
  if (!info.ok) throw new Error(`Gateway discovery failed (${info.status})`);
  const described = await info.json();
  model = described.backend_models?.[0];
  if (!model) throw new Error("The gateway did not advertise a coding-agent model");
}

async function startMicrophone() {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  audioContext = new AudioContext({ sampleRate: 24000 });
  microphone = audioContext.createMediaStreamSource(stream);
  captureNode = audioContext.createScriptProcessor(2048, 1, 1);
  const silence = audioContext.createGain();
  silence.gain.value = 0;
  microphone.connect(captureNode);
  captureNode.connect(silence);
  silence.connect(audioContext.destination);
  captureNode.onaudioprocess = (event) => {
    if (!talking || socket?.readyState !== WebSocket.OPEN) return;
    const input = event.inputBuffer.getChannelData(0);
    const pcm = new Int16Array(input.length);
    for (let index = 0; index < input.length; index += 1) {
      const sample = Math.max(-1, Math.min(1, input[index]));
      pcm[index] = sample < 0 ? sample * 32768 : sample * 32767;
    }
    sendEvent({ type: "session.input_audio.append", audio: base64(pcm.buffer) });
  };
}

function base64(buffer) {
  const bytes = new Uint8Array(buffer);
  let binary = "";
  for (let offset = 0; offset < bytes.length; offset += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + 0x8000));
  }
  return btoa(binary);
}

function bytes64(text) {
  const binary = atob(text);
  return Uint8Array.from(binary, (character) => character.charCodeAt(0));
}

function playAudio(encoded) {
  if (!audioContext) return;
  const bytes = bytes64(encoded);
  const pcm = new Int16Array(bytes.buffer, bytes.byteOffset, Math.floor(bytes.byteLength / 2));
  const buffer = audioContext.createBuffer(1, pcm.length, 24000);
  const output = buffer.getChannelData(0);
  for (let index = 0; index < pcm.length; index += 1) output[index] = pcm[index] / 32768;
  const source = audioContext.createBufferSource();
  source.buffer = buffer;
  source.connect(audioContext.destination);
  nextPlayback = Math.max(nextPlayback, audioContext.currentTime + 0.03);
  source.start(nextPlayback);
  nextPlayback += buffer.duration;
  playbackSources.add(source);
  source.onended = () => playbackSources.delete(source);
}

function stopPlayback(notifyServer = true) {
  talking = false;
  elements.talk.classList.remove("recording");
  elements.talk.textContent = "Hold to talk";
  for (const source of playbackSources) {
    try { source.stop(); } catch { /* The source already ended. */ }
  }
  playbackSources.clear();
  nextPlayback = 0;
  if (notifyServer) sendEvent({ type: "session.thinking.append", content: "" });
  if (sessionId) state("Listening");
}

function closeSession(reason) {
  sendEvent({ type: "session.close", reason });
  socket?.close();
  socket = undefined;
  sessionId = undefined;
  talking = false;
  microphone?.mediaStream.getTracks().forEach((track) => track.stop());
  captureNode?.disconnect();
  audioContext?.close();
  audioContext = undefined;
  elements.talk.disabled = true;
  elements.stop.disabled = true;
  elements.cancel.disabled = true;
  state("Disconnected");
}

function responseText(output) {
  return (output || [])
    .filter((item) => item.type === "message")
    .flatMap((item) => item.content || [])
    .map((part) => part.text || "")
    .join("\n")
    .trim();
}

function handleResponse(event) {
  if (event.type === "response.created") {
    assistantMessage = message("assistant", "");
    state("Working");
  } else if (event.type === "response.output_text.delta" && assistantMessage) {
    assistantMessage.textContent += event.delta || "";
    assistantMessage.scrollIntoView({ block: "nearest" });
  } else if (["response.completed", "response.failed", "response.incomplete", "response.cancelled"].includes(event.type)) {
    if (assistantMessage && !assistantMessage.textContent) {
      assistantMessage.textContent = responseText(event.response?.output) || `Agent event: ${event.type}`;
    }
    assistantMessage = undefined;
    state(sessionId ? "Listening" : "Disconnected");
  }
}

function handleEvent(event) {
  if (event.type === "session.started") {
    sessionId = event.session.id;
    state("Listening");
    elements.talk.disabled = false;
    elements.stop.disabled = false;
    elements.cancel.disabled = false;
  } else if (event.type === "session.input_transcript.delta" && event.provisional) {
    elements.transcript.value = event.delta || "";
    state("Transcribing");
  } else if (event.type === "session.input_transcript.completed") {
    elements.transcript.value = event.text;
    elements.transcript.focus();
    state("Review transcript");
  } else if (event.type === "session.output_transcript.delta") {
    if (!assistantMessage) assistantMessage = message("assistant", "");
    assistantMessage.textContent += event.delta || "";
  } else if (event.type === "session.output_audio.delta") {
    playAudio(event.delta);
  } else if (event.type === "response.event") {
    handleResponse(event.event);
  } else if (event.type === "session.closed") {
    closeSession("closed");
  } else if (event.type === "error") {
    message("error", event.error?.message || event.message || "Voice session error");
  }
}

async function connectVoice() {
  elements.connect.disabled = true;
  try {
    state("Authenticating");
    await authenticate();
    await startMicrophone();
    const scheme = location.protocol === "https:" ? "wss" : "ws";
    socket = new WebSocket(`${scheme}://${location.host}/v1/live/sessions`);
    socket.onopen = () => {
      state("Starting model");
      sendEvent({
        type: "session.start",
        session: {
          model: "live-1",
          audio: { format: { type: "audio/pcm", rate: 24000 } },
          delegation: { type: "responses", responses: { model } },
        },
      });
    };
    socket.onmessage = (event) => handleEvent(JSON.parse(event.data));
    socket.onerror = () => message("error", "The voice WebSocket failed. Text input remains available.");
    socket.onclose = () => {
      if (sessionId) closeSession("connection_lost");
    };
  } catch (error) {
    message("error", error.message);
    state("Disconnected");
  } finally {
    elements.connect.disabled = false;
  }
}

async function sendInstruction() {
  const text = elements.transcript.value.trim();
  if (!text) return;
  try {
    if (!model) await authenticate();
    message("user", text);
    elements.transcript.value = "";
    if (socket?.readyState === WebSocket.OPEN && sessionId) {
      sendEvent({
        type: "response.item.create",
        item: { type: "message", role: "user", content: [{ type: "input_text", text }] },
      });
      sendEvent({ type: "response.create" });
      state("Working");
    } else {
      state("Working text-only");
      const response = await fetch("/v1/live/delegate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model,
          input: [{ type: "message", role: "user", content: [{ type: "input_text", text }] }],
        }),
      });
      if (!response.ok) throw new Error(`Text-only agent request failed (${response.status})`);
      const result = await response.json();
      message("assistant", responseText(result.response.output) || "The agent returned no text.");
      state("Disconnected");
    }
  } catch (error) {
    message("error", error.message);
    state(sessionId ? "Listening" : "Disconnected");
  }
}

function setTalking(active) {
  if (!sessionId) return;
  if (active) stopPlayback();
  talking = active;
  elements.talk.classList.toggle("recording", active);
  elements.talk.textContent = active ? "Release to finish" : "Hold to talk";
  if (active) {
    state("Recording");
  } else {
    state("Transcribing");
  }
}

async function pollPermissions() {
  if (!model) return;
  try {
    const response = await fetch("/v1/live/permissions");
    if (!response.ok) return;
    const { requests } = await response.json();
    elements.permissions.replaceChildren();
    elements.permissions.hidden = requests.length === 0;
    for (const request of requests) {
      const card = document.createElement("article");
      card.className = "permission-card";
      const heading = document.createElement("h2");
      heading.textContent = "Agent approval required";
      const details = document.createElement("pre");
      details.textContent = JSON.stringify(request.tool_call, null, 2).slice(0, 8000);
      const actions = document.createElement("div");
      actions.className = "controls";
      for (const option of request.options) {
        const button = document.createElement("button");
        button.textContent = option.kind === "reject_once" || option.kind === "reject_always" ? `Reject (${option.kind})` : `Allow (${option.kind})`;
        if (button.textContent.startsWith("Reject")) button.className = "danger";
        button.addEventListener("click", async () => {
          button.disabled = true;
          const answer = await fetch(`/v1/live/permissions/${request.id}`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ option_id: option.option_id }),
          });
          if (!answer.ok) {
            message("error", `Permission answer failed (${answer.status})`);
            button.disabled = false;
          }
          await pollPermissions();
        });
        actions.append(button);
      }
      card.append(heading, details, actions);
      elements.permissions.append(card);
    }
  } catch {
    // A temporary polling failure leaves the previous approval cards untouched.
  }
}

elements.connect.addEventListener("click", connectVoice);
elements.send.addEventListener("click", sendInstruction);
elements.stop.addEventListener("click", () => stopPlayback());
elements.cancel.addEventListener("click", () => closeSession("user_cancel"));
elements.talk.addEventListener("pointerdown", (event) => {
  event.preventDefault();
  elements.talk.setPointerCapture(event.pointerId);
  setTalking(true);
});
for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) {
  elements.talk.addEventListener(name, () => setTalking(false));
}
elements.transcript.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") sendInstruction();
});

setInterval(pollPermissions, 1500);
