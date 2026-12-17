const invoke = window.__TAURI__?.core?.invoke;
const listen = window.__TAURI__?.event?.listen;
const getCurrentWindow = window.__TAURI__?.window?.getCurrentWindow;

if (invoke && localStorage.getItem("gliderun_hide_from_capture") === "true") {
  invoke("set_hide_from_capture", { hidden: true }).catch(() => {});
}

const form = document.getElementById("prompt-form");
const input = document.getElementById("prompt-input");
const runBtn = document.getElementById("run-btn");
const stopBtn = document.getElementById("stop-btn");
const micBtn = document.getElementById("mic-btn");
const collapseBtn = document.getElementById("collapse-btn");
const orbBtn = document.getElementById("orb-btn");
const settingsBtn = document.getElementById("settings-btn");
const statusText = document.getElementById("status-text");
const replyBar = document.getElementById("reply-bar");
const replyText = document.getElementById("reply-text");
const newChatBtn = document.getElementById("new-chat-btn");
const replyClose = document.getElementById("reply-close");
const sessionTurnsLabel = document.getElementById("session-turns");
const onboardingCard = document.getElementById("onboarding-card");
const onboardSettings = document.getElementById("onboard-settings");
const onboardTry = document.getElementById("onboard-try");
const onboardSkip = document.getElementById("onboard-skip");

function loadProviderState() {
  let rawProvider = (localStorage.getItem("gliderun.provider") || "demo").trim();
  let map = {};
  try {
    const parsed = JSON.parse(localStorage.getItem("gliderun.modelsByProvider") || "{}");
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      for (const [k, v] of Object.entries(parsed)) {
        if (typeof v === "string" && v.trim()) map[k] = v.trim();
      }
    }
  } catch {
    map = {};
  }

  let migrated = false;
  if (rawProvider.includes(":")) {
    const idx = rawProvider.indexOf(":");
    const pid = rawProvider.slice(0, idx).trim() || "demo";
    const pmodel = rawProvider.slice(idx + 1).trim();
    rawProvider = pid;
    if (pmodel && !map[pid]) map[pid] = pmodel;
    localStorage.setItem("gliderun.provider", rawProvider);
    migrated = true;
  }

  const legacyOverride = (localStorage.getItem("gliderun.modelOverride") || "").trim();
  if (legacyOverride) {
    if (!map[rawProvider]) map[rawProvider] = legacyOverride;
    localStorage.removeItem("gliderun.modelOverride");
    migrated = true;
  }

  if (migrated || !localStorage.getItem("gliderun.modelsByProvider")) {
    localStorage.setItem("gliderun.modelsByProvider", JSON.stringify(map));
  }

  return { providerId: rawProvider || "demo", modelsByProvider: map };
}

if (localStorage.getItem("gliderun.mode_migrated_v014") !== "1") {
  const savedMode = localStorage.getItem("gliderun.mode");
  if (!savedMode || savedMode === "dry_run") {
    localStorage.setItem("gliderun.mode", "confirm");
  }
  localStorage.setItem("gliderun.mode_migrated_v014", "1");
}

const initialProviderState = loadProviderState();
let activeProvider = initialProviderState.providerId;
let modelsByProvider = initialProviderState.modelsByProvider;
let activeModel = localStorage.getItem("gliderun.model") || "scripted";
let activeMode = localStorage.getItem("gliderun.mode") || "confirm";
let running = false;
let sessionTurns = 0;

const MODE_LABELS = {
  dry_run: "Preview",
  confirm: "Confirm",
  live: "Live",
};

const historyPanel = document.querySelector("details");
const steps = historyPanel.querySelector("ol");
const modeBadge = document.getElementById("mode");
const providerLabel = document.getElementById("provider");
let collapsed = false;
let micPending = false;
let activity = "";
let runMode;
let runProvider;

function effectiveProviderSpec() {
  const model = (modelsByProvider[activeProvider] || "").trim();
  return model ? `${activeProvider}:${model}` : activeProvider;
}

function updateSubtitle(extra = activity) {
  activity = extra;
  const mode = running ? runMode : activeMode;
  modeBadge.textContent = MODE_LABELS[mode] || mode;
  modeBadge.dataset.mode = mode;
  providerLabel.textContent = running ? runProvider : activeProvider;
  providerLabel.title = (modelsByProvider[activeProvider] || "").trim() || activeModel;
  if (sessionTurnsLabel) {
    if (sessionTurns > 0) {
      sessionTurnsLabel.textContent = sessionTurns === 1 ? "1 turn" : `${sessionTurns} turns`;
      sessionTurnsLabel.classList.remove("hidden");
    } else {
      sessionTurnsLabel.textContent = "";
      sessionTurnsLabel.classList.add("hidden");
    }
  }
  statusText.textContent = extra || (speechActive ? "Speech detected" : "Ready");
  form.classList.toggle("speech", speechActive && !running);
  form.classList.toggle("busy", running);
  micBtn.disabled = micPending;
  micBtn.setAttribute("aria-pressed", String(listeningEnabled));
  micBtn.title = micPending ? "Requesting microphone access" :
    listeningEnabled ? "Microphone on · Click to turn off" : "Microphone off · Click to turn on";
  orbBtn.title = "Expand Gliderun · " + statusText.textContent + " · " + modeBadge.textContent;
}

async function refreshSessionTurns() {
  if (!invoke) return;
  try {
    const count = await invoke("session_turn_count");
    sessionTurns = typeof count === "number" ? count : 0;
  } catch {
    // Ignore if unavailable.
  }
  updateSubtitle();
}

function showReply(text) {
  replyText.textContent = text;
  replyBar.classList.remove("hidden");
  replyBar.scrollTop = 0;
  if (collapsed && !running) setCollapsed(false);
  resizePill();
}

let activeReplyAudio = null;
let activeReplyAudioUrl = null;

let speakSeq = 0;

function stopSpeaking() {
  speakSeq += 1;
  window.speechSynthesis?.cancel();
  if (activeReplyAudio) {
    activeReplyAudio.onended = null;
    activeReplyAudio.onerror = null;
    activeReplyAudio.pause();
    activeReplyAudio = null;
  }
  if (activeReplyAudioUrl) {
    URL.revokeObjectURL(activeReplyAudioUrl);
    activeReplyAudioUrl = null;
  }
}

function speakWithBrowser(text, speed) {
  if (!window.speechSynthesis) return;
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.rate = speed;
  window.speechSynthesis.speak(utterance);
}

async function speak(text) {
  const enabled =
    localStorage.getItem("gliderun.speak") === "1" ||
    localStorage.getItem("gliderun.speak_replies") === "1";
  if (!enabled || !text) return;

  stopSpeaking();
  const seq = ++speakSeq;

  const rawSpeed = parseFloat(localStorage.getItem("gliderun.ttsSpeed") || "1.0");
  const speed = Number.isFinite(rawSpeed) ? Math.min(2.0, Math.max(0.5, rawSpeed)) : 1.0;
  const ttsEngine = (localStorage.getItem("gliderun.ttsEngine") || "system").trim();

  if (ttsEngine && ttsEngine !== "system" && invoke) {
    let cleanup = null;
    try {
      const voice = localStorage.getItem("gliderun.ttsVoice")?.trim() || null;
      const style = localStorage.getItem("gliderun.ttsStyle")?.trim() || null;
      const b64 = await invoke("speak_reply", {
        engineId: ttsEngine,
        text,
        voice,
        style,
        speed,
      });
      if (seq !== speakSeq) return;
      const bin = atob(b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      const blob = new Blob([bytes], { type: "audio/wav" });
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      audio.playbackRate = speed;
      activeReplyAudio = audio;
      activeReplyAudioUrl = url;
      cleanup = () => {
        audio.onended = null;
        audio.onerror = null;
        if (activeReplyAudio === audio) activeReplyAudio = null;
        if (activeReplyAudioUrl === url) activeReplyAudioUrl = null;
        URL.revokeObjectURL(url);
      };
      audio.onended = cleanup;
      audio.onerror = () => {
        cleanup();
        speakWithBrowser(text, speed);
      };
      await audio.play();
      return;
    } catch {
      cleanup?.();
      speakWithBrowser(text, speed);
      return;
    }
  }

  speakWithBrowser(text, speed);
}

function finishReply(text) {
  showReply(text);
  speak(text);
}

function setRunning(next) {
  if (next && !running) {
    activeRunId += 1;
    stopSpeaking();
    runMode = activeMode;
    runProvider = activeProvider;
    if (!speechActive) resetVadState();
    steps.replaceChildren();
    historyPanel.hidden = true;
    historyPanel.open = false;
    replyBar.classList.add("hidden");
  }
  running = next;
  runBtn.classList.toggle("hidden", next);
  stopBtn.classList.toggle("hidden", !next);
  if (newChatBtn) newChatBtn.disabled = next;
  if (!next) {
    hideConfirmBar();
    hideAskUserBar();
  }
  updateSubtitle(next ? "Working…" : "");
  resizePill();
}

const confirmBar = document.getElementById("confirm-bar");
const confirmText = document.getElementById("confirm-text");
const confirmAllow = document.getElementById("confirm-allow");
const confirmAllowAll = document.getElementById("confirm-allow-all");
const confirmDeny = document.getElementById("confirm-deny");
let pendingConfirmId = null;

function hideConfirmBar() {
  pendingConfirmId = null;
  confirmBar.classList.add("hidden");
  resizePill();
}

async function sendConfirmDecision(decision) {
  const id = pendingConfirmId;
  hideConfirmBar();
  if (!id) return;
  await invoke("respond_confirm", { id, decision });
}

confirmAllow.addEventListener("click", () => sendConfirmDecision("approve"));
confirmAllowAll.addEventListener("click", () => sendConfirmDecision("approve_all"));
confirmDeny.addEventListener("click", () => sendConfirmDecision("deny"));

const askUserBar = document.getElementById("ask-user-bar");
const askUserQuestion = document.getElementById("ask-user-question");
const askUserDiagnosis = document.getElementById("ask-user-diagnosis");
const askUserInput = document.getElementById("ask-user-input");
const askUserSend = document.getElementById("ask-user-send");
const askUserResume = document.getElementById("ask-user-resume");
const askUserCancel = document.getElementById("ask-user-cancel");
let pendingAskUserId = null;

function hideAskUserBar() {
  pendingAskUserId = null;
  askUserInput.value = "";
  askUserBar.classList.add("hidden");
  resizePill();
}

async function sendAskUserReply(kind, text = null) {
  const id = pendingAskUserId;
  hideAskUserBar();
  if (!id) return;
  await invoke("respond_ask_user", { id, kind, text });
}

askUserSend.addEventListener("click", () => sendAskUserReply("reply", askUserInput.value));
askUserResume.addEventListener("click", () => sendAskUserReply("resume", null));
askUserCancel.addEventListener("click", () => sendAskUserReply("cancel", null));
askUserInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    sendAskUserReply("reply", askUserInput.value);
  }
});

async function initProvider() {
  if (!invoke) return;
  try {
    const list = await invoke("providers");
    const saved = list.find((p) => p.id === activeProvider && p.available);
    const chosen = saved || list.find((p) => p.available);
    if (chosen) {
      activeProvider = chosen.id;
      activeModel = chosen.default_model;
      updateSubtitle();
    }
  } catch {
    updateSubtitle();
  }
}

if (listen) {
  listen("gliderun://confirm-request", (event) => {
    const req = event.payload;
    if (!req) return;
    if (document.body.classList.contains("compact")) {
      setCollapsed(false);
    }
    pendingConfirmId = req.id;
    confirmText.textContent = `${req.description} — ${req.safety?.reason || "Confirm action"}`;
    if (confirmAllowAll) {
      confirmAllowAll.hidden = req.safety?.risk === "confirm_strict";
    }
    confirmBar.classList.remove("hidden");
    resizePill();
  });

  listen("gliderun://ask-user", (event) => {
    const req = event.payload;
    if (!req) return;
    if (document.body.classList.contains("compact")) {
      setCollapsed(false);
    }
    pendingAskUserId = req.id;
    askUserQuestion.textContent = req.question || "Input required";
    if (req.diagnosis) {
      askUserDiagnosis.textContent = req.diagnosis;
      askUserDiagnosis.classList.remove("hidden");
    } else {
      askUserDiagnosis.textContent = "";
      askUserDiagnosis.classList.add("hidden");
    }
    askUserBar.classList.remove("hidden");
    askUserInput.focus();
    resizePill();
  });


  listen("gliderun://trace-event", (event) => {
    const ev = event.payload;
    if (!ev || !historyPanel || !steps) return;
    if (historyPanel.hidden) {
      historyPanel.hidden = false;
      resizePill();
    }
    if (ev.event === "action_planned") {
      const li = document.createElement("li");
      li.dataset.pending = "1";
      li.textContent = `T${ev.turn} · ${ev.dsl}`;
      steps.appendChild(li);
    } else if (ev.event === "guardian_checked") {
      const target = Array.from(steps.children)
        .reverse()
        .find((li) => li.dataset.pending === "1");
      if (target) {
        delete target.dataset.pending;
        const badge = ` [${ev.risk}]`;
        const summary = ev.target_summary ? ` (${ev.target_summary})` : "";
        target.textContent += `${badge}${summary}`;
      }
    } else if (ev.event === "action_executed") {
      const target = Array.from(steps.children)
        .reverse()
        .find((li) => !li.dataset.done);
      if (target) {
        target.dataset.done = "1";
        target.textContent += ` · ${ev.latency_ms}ms`;
      }
    } else if (ev.event === "supervisor_decision") {
      const li = document.createElement("li");
      li.textContent = `[${ev.level}] ${ev.kind}: ${ev.reason}`;
      steps.appendChild(li);
    } else if (ev.event === "user_decision") {
      const li = document.createElement("li");
      li.textContent = `[user:${ev.kind}] ${ev.decision}`;
      steps.appendChild(li);
    }
    if (historyPanel.open) resizePill();
  });

  listen("gliderun://run-event", (event) => {
    const ev = event.payload;
    if (!ev) return;
    if (ev.type === "turn_started") {
      updateSubtitle(`Turn ${ev.turn}…`);
    } else if (ev.type === "step_completed") {
      // Keep routine actions silent in the compact Pill UI.
    } else if (ev.type === "interrupted") {
      if (bargeInRunId !== activeRunId) {
        showReply(`Interrupted: ${ev.reason}`);
        setRunning(false);
      }
    } else if (ev.type === "finished" && ev.summary) {
      showReply(ev.summary);
    }
  });
  let liveReplyBuf = "";
  listen("gliderun://live-event", (event) => {
    const ev = event.payload;
    if (!ev) return;
    if (ev.type === "transcript" && typeof ev.text === "string") {
      liveReplyBuf = "";
      input.value = ev.text;
    } else if (ev.type === "reply_text" && typeof ev.text === "string") {
      liveReplyBuf += ev.text;
      showReply(liveReplyBuf);
    } else if (ev.type === "closed") {
      liveReplyBuf = "";
      liveSessionActive = false;
      disableListening();
      refreshSessionTurns();
      if (ev.reason) updateSubtitle(`Live closed: ${ev.reason}`);
    }
  });
  listen("gliderun://ui-state", (event) => {
    const st = event.payload;
    if (!st) return;
    const mode = st.state || "idle";
    if (typeof st.prompt === "string") input.value = st.prompt;
    if (typeof st.mic_on === "boolean" || mode === "listening") {
      const active = typeof st.mic_on === "boolean" ? st.mic_on : true;
      document.body.classList.toggle("listening", active);
      micBtn.setAttribute("aria-pressed", active ? "true" : "false");
      micBtn.title = active ? "Listening — click to disable voice input" : "Microphone off";
    }
    if (st.state) setRunning(mode === "running");
    if (st.subtitle) updateSubtitle(st.subtitle);
    else if (mode === "listening") updateSubtitle("Voice session");
    if (typeof st.collapsed === "boolean") {
      setCollapsed(st.collapsed);
    }
    if (st.reply) showReply(st.reply);
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const prompt = input.value.trim();
  if (!prompt || !invoke || running) return;
  if (onboardingCard) onboardingCard.classList.add("hidden");

  resetVadState();
  setRunning(true);
  const runId = activeRunId;
  try {
    const outcome = await invoke("run_prompt", {
      prompt,
      mode: activeMode,
      provider: effectiveProviderSpec(),
      useDemoBackend: activeProvider === "demo" && activeMode === "dry_run",
    });
    if (activeRunId !== runId || bargeInRunId === runId || pendingUtterance) return;
    if (outcome.done_summary) {
      finishReply(outcome.done_summary);
    } else if (outcome.steps?.length) {
      const last = outcome.steps[outcome.steps.length - 1];
      finishReply(runMode === "dry_run" ? "Preview only · " + last.description : last.description);
    }
  } catch (err) {
    if (activeRunId !== runId || bargeInRunId === runId || pendingUtterance) return;
    showReply(`Stopped: ${err}`);
  } finally {
    if (activeRunId === runId) {
      setRunning(false);
    }
    const next = pendingUtterance;
    pendingUtterance = null;
    if (next) {
      void flushUtterance(next.chunks, next.sampleRate);
    } else if (activeRunId === runId) {
      await refreshSessionTurns();
      input.focus();
    }
  }
});

stopBtn.addEventListener("click", async () => {
  if (!invoke) return;
  activeRunId += 1;
  pendingUtterance = null;
  setRunning(false);
  showReply("Stopped.");
  if (liveSessionActive) {
    liveSessionActive = false;
    invoke("stop_live_session").catch(() => {});
  }
  invoke("stop_run").catch(() => {});
});

settingsBtn.addEventListener("click", async () => {
  if (!invoke) return;
  await invoke("open_settings");
});

let audioCtx = null;
let micStream = null;
let micProcessor = null;
let pcmChunks = [];
let preRollChunks = [];
let preRollSamples = 0;
let onsetChunks = [];
let loudFrameCount = 0;
let livePcmBuf = [];
let livePcmSamples = 0;
let liveSessionActive = false;
let listeningEnabled = false;
let speechActive = false;
let silenceMs = 0;
let speechMs = 0;
let activeRunId = 0;
let bargeInRunId = 0;
let pendingUtterance = null;

const VAD_NOISE_FLOOR_MIN = 0.004;
const VAD_NOISE_FLOOR_MAX = 0.06;
const VAD_NOISE_FLOOR_INIT = 0.008;
const VAD_NOISE_ALPHA = 0.08;
const VAD_MIN_SPEECH_RMS = 0.014;
const VAD_NOISE_MULTIPLIER = 2.4;
const VAD_ONSET_FRAMES = 2;
const VAD_PRE_ROLL_MS = 300;
const VAD_SHORT_SPEECH_MAX_MS = 1200;
const VAD_SILENCE_SHORT_MS = 750;
const VAD_SILENCE_LONG_MS = 1150;
let noiseFloor = VAD_NOISE_FLOOR_INIT;

function pushPreRoll(samples, sampleRate) {
  const maxSamples = Math.round((sampleRate * VAD_PRE_ROLL_MS) / 1000);
  preRollChunks.push(samples);
  preRollSamples += samples.length;
  while (preRollChunks.length > 1 && preRollSamples - preRollChunks[0].length >= maxSamples) {
    preRollSamples -= preRollChunks.shift().length;
  }
  if (preRollSamples > maxSamples && preRollChunks.length > 0) {
    const excess = preRollSamples - maxSamples;
    if (excess < preRollChunks[0].length) {
      preRollChunks[0] = preRollChunks[0].subarray(excess);
      preRollSamples -= excess;
    }
  }
}

function resetVadState({ resetNoiseFloor = false } = {}) {
  speechActive = false;
  silenceMs = 0;
  speechMs = 0;
  loudFrameCount = 0;
  onsetChunks = [];
  pcmChunks = [];
  preRollChunks = [];
  preRollSamples = 0;
  if (resetNoiseFloor) {
    noiseFloor = VAD_NOISE_FLOOR_INIT;
  }
}

function encodeWav16k(chunks, sampleRate) {
  let total = 0;
  for (const c of chunks) total += c.length;
  const merged = new Float32Array(total);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.length;
  }
  const buffer = new ArrayBuffer(44 + merged.length * 2);
  const view = new DataView(buffer);
  const writeStr = (off, s) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + merged.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, merged.length * 2, true);
  let idx = 44;
  for (let i = 0; i < merged.length; i++) {
    const s = Math.max(-1, Math.min(1, merged[i]));
    view.setInt16(idx, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    idx += 2;
  }
  const bytes = new Uint8Array(buffer);
  let bin = "";
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin);
}

function encodePcm16B64(chunks, totalSamples) {
  const bytes = new Uint8Array(totalSamples * 2);
  const view = new DataView(bytes.buffer);
  let idx = 0;
  for (const chunk of chunks) {
    for (let i = 0; i < chunk.length; i++) {
      const s = Math.max(-1, Math.min(1, chunk[i]));
      view.setInt16(idx, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      idx += 2;
    }
  }
  let bin = "";
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin);
}

async function disableListening() {
  listeningEnabled = false;
  resetVadState({ resetNoiseFloor: true });
  pendingUtterance = null;
  livePcmBuf = [];
  livePcmSamples = 0;
  if (liveSessionActive && invoke) {
    liveSessionActive = false;
    invoke("stop_live_session").catch(() => {});
  }
  micProcessor?.disconnect();
  micStream?.getTracks().forEach(track => track.stop());
  const context = audioCtx;
  micProcessor = micStream = audioCtx = null;
  updateSubtitle();
  if (context) await context.close();
}

async function flushUtterance(chunks, sampleRate) {
  if (!invoke || !chunks.length) return;
  if (running) {
    if (pendingUtterance && pendingUtterance.sampleRate === sampleRate) {
      pendingUtterance.chunks.push(...chunks);
    } else {
      pendingUtterance = { chunks: [...chunks], sampleRate };
    }
    updateSubtitle("Coalescing speech…");
    return;
  }
  const wavBase64 = encodeWav16k(chunks, sampleRate);
  setRunning(true);
  const runId = activeRunId;
  updateSubtitle("Transcribing voice…");
  try {
    const outcome = await invoke("run_audio_bytes", {
      wavBase64,
      voiceEngine: localStorage.getItem("gliderun.engine") || null,
      modelDir: localStorage.getItem("gliderun.voiceModelDir")?.trim() || null,
      language: localStorage.getItem("gliderun.language") || null,
      mode: activeMode,
      provider: effectiveProviderSpec(),
      useDemoBackend: activeProvider === "demo" && activeMode === "dry_run",
    });
    if (activeRunId !== runId || bargeInRunId === runId || pendingUtterance) return;
    input.value = outcome.prompt || "";
    if (outcome.done_summary) {
      finishReply(outcome.done_summary);
    } else if (outcome.steps && outcome.steps.length > 0) {
      const last = outcome.steps[outcome.steps.length - 1];
      finishReply(
        runMode === "dry_run"
          ? "Preview only (not executed) · " + last.description
          : last.description
      );
    } else {
      finishReply(`Heard: "${outcome.prompt || ""}"`);
    }
  } catch (err) {
    if (activeRunId !== runId || bargeInRunId === runId || pendingUtterance) return;
    showReply(`Voice error: ${err}`);
  } finally {
    if (activeRunId === runId) {
      setRunning(false);
    }
    const next = pendingUtterance;
    pendingUtterance = null;
    if (next) {
      void flushUtterance(next.chunks, next.sampleRate);
    } else if (activeRunId === runId) {
      await refreshSessionTurns();
    }
  }
}

async function enableListening() {
  if (!invoke || micPending || listeningEnabled) return;
  micPending = true;
  updateSubtitle();
  try {
    const voiceMode = localStorage.getItem("gliderun.voiceMode") || "stt";
    const isLive = voiceMode !== "stt";
    if (isLive) {
      const addressingMode = localStorage.getItem("gliderun.addressingMode") || "always";
      const systemPrompt =
        addressingMode === "smart" || addressingMode === "wake_word"
          ? "Ignore side-conversations and background chatter; respond only when directly addressed."
          : null;
      await invoke("start_live_session", {
        provider: voiceMode,
        model: null,
        modelOverride: localStorage.getItem("gliderun.liveModelOverride")?.trim() || null,
        systemPrompt,
        speakReplies: localStorage.getItem("gliderun.speak_replies") === "1",
        sampleRateHz: 16000,
        mode: activeMode,
        useDemoBackend: false,
      });
      liveSessionActive = true;
    }

    micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioCtx = new AudioContext({ sampleRate: 16000 });
    const src = audioCtx.createMediaStreamSource(micStream);
    micProcessor = audioCtx.createScriptProcessor(1024, 1, 1);
    resetVadState({ resetNoiseFloor: true });
    pendingUtterance = null;
    livePcmBuf = [];
    livePcmSamples = 0;
    micStream.getAudioTracks()[0].onended = () => {
      disableListening();
      showReply("Microphone disconnected. Check your input device and try again.");
    };

    micProcessor.onaudioprocess = (ev) => {
      const ttsSpeaking =
        Boolean(window.speechSynthesis?.speaking) ||
        Boolean(activeReplyAudio && !activeReplyAudio.paused);
      if (!listeningEnabled || ttsSpeaking) return;
      const samples = new Float32Array(ev.inputBuffer.getChannelData(0));

      if (liveSessionActive) {
        if (running) return;
        livePcmBuf.push(samples);
        livePcmSamples += samples.length;
        if (livePcmSamples >= 3200) {
          const pcm16B64 = encodePcm16B64(livePcmBuf, livePcmSamples);
          livePcmBuf = [];
          livePcmSamples = 0;
          invoke("send_live_audio", { pcm16B64 }).catch(() => {});
        }
        return;
      }

      let sumSq = 0;
      for (let i = 0; i < samples.length; i++) sumSq += samples[i] * samples[i];
      const rms = Math.sqrt(sumSq / samples.length);
      const sampleRate = audioCtx?.sampleRate || 16000;
      const chunkMs = (samples.length / sampleRate) * 1000;
      const speechThreshold = Math.max(VAD_MIN_SPEECH_RMS, noiseFloor * VAD_NOISE_MULTIPLIER);

      if (!speechActive) {
        if (rms > speechThreshold) {
          loudFrameCount += 1;
          onsetChunks.push(samples);
          if (loudFrameCount >= VAD_ONSET_FRAMES) {
            speechActive = true;
            pcmChunks = [...preRollChunks, ...onsetChunks];
            preRollChunks = [];
            preRollSamples = 0;
            speechMs = onsetChunks.length * chunkMs;
            onsetChunks = [];
            loudFrameCount = 0;
            silenceMs = 0;
            if (running && bargeInRunId !== activeRunId) {
              bargeInRunId = activeRunId;
              invoke("stop_run").catch(() => {});
              updateSubtitle("Speech detected · cancelling…");
            } else {
              updateSubtitle();
            }
          }
        } else {
          if (onsetChunks.length > 0) {
            for (const c of onsetChunks) pushPreRoll(c, sampleRate);
            onsetChunks = [];
            loudFrameCount = 0;
          }
          noiseFloor = Math.min(
            VAD_NOISE_FLOOR_MAX,
            Math.max(VAD_NOISE_FLOOR_MIN, noiseFloor * (1 - VAD_NOISE_ALPHA) + rms * VAD_NOISE_ALPHA)
          );
          pushPreRoll(samples, sampleRate);
        }
        return;
      }

      pcmChunks.push(samples);
      if (rms > speechThreshold) {
        silenceMs = 0;
        speechMs += chunkMs;
      } else {
        silenceMs += chunkMs;
        const endSilenceMs =
          speechMs >= VAD_SHORT_SPEECH_MAX_MS ? VAD_SILENCE_LONG_MS : VAD_SILENCE_SHORT_MS;
        if (silenceMs >= endSilenceMs) {
          const toSend = pcmChunks;
          pcmChunks = [];
          speechActive = false;
          silenceMs = 0;
          speechMs = 0;
          loudFrameCount = 0;
          onsetChunks = [];
          flushUtterance(toSend, sampleRate);
        }
      }
    };

    src.connect(micProcessor);
    micProcessor.connect(audioCtx.destination);
    listeningEnabled = true;
  } catch (err) {
    await disableListening();
    showReply("Microphone off. Check microphone access in system settings and try again. " + (err?.message || String(err)));
  } finally {
    micPending = false;
    updateSubtitle();
  }
}

micBtn.addEventListener("click", async () => {
  if (!invoke) return;
  if (listeningEnabled) {
    await disableListening();
  } else {
    await enableListening();
  }
});

let lastSize = "";
function resizePill() {
  if (!invoke) return;
  const height = Math.ceil(document.querySelector("main").getBoundingClientRect().height) + 24;
  const width = collapsed ? 76 : 560;
  const key = width + "x" + height;
  if (key === lastSize) return;
  lastSize = key;
  invoke("resize_pill", { width, height }).catch(() => { lastSize = ""; });
}
new ResizeObserver(resizePill).observe(document.querySelector("main"));

function setCollapsed(next) {
  collapsed = next;
  document.body.classList.toggle("compact", collapsed);
  if (collapsed && onboardingCard) onboardingCard.classList.add("hidden");
  if (invoke) {
    invoke("set_pill_collapsed", { collapsed }).catch(() => {});
  }
  resizePill();
  (collapsed ? orbBtn : input).focus();
}

collapseBtn.addEventListener("click", () => setCollapsed(true));

let orbDragStart = null;
let orbDragged = false;

orbBtn.addEventListener("pointerdown", (event) => {
  if (event.button !== 0) return;
  orbDragStart = { x: event.screenX, y: event.screenY };
  orbDragged = false;
  orbBtn.setPointerCapture?.(event.pointerId);
});

orbBtn.addEventListener("pointermove", (event) => {
  if (!orbDragStart || orbDragged) return;
  const dx = event.screenX - orbDragStart.x;
  const dy = event.screenY - orbDragStart.y;
  if (Math.hypot(dx, dy) > 5) {
    orbDragged = true;
    orbDragStart = null;
    if (orbBtn.hasPointerCapture?.(event.pointerId)) {
      orbBtn.releasePointerCapture(event.pointerId);
    }
    getCurrentWindow?.()?.startDragging?.().catch(() => {});
  }
});

orbBtn.addEventListener("pointerup", (event) => {
  if (orbBtn.hasPointerCapture?.(event.pointerId)) {
    orbBtn.releasePointerCapture(event.pointerId);
  }
  if (orbDragStart && !orbDragged) {
    setCollapsed(false);
  }
  orbDragStart = null;
  orbDragged = false;
});

orbBtn.addEventListener("pointercancel", () => {
  orbDragStart = null;
  orbDragged = false;
});

orbBtn.addEventListener("lostpointercapture", () => {
  orbDragStart = null;
  orbDragged = false;
});

orbBtn.addEventListener("click", (event) => {
  if (event.detail === 0) setCollapsed(false);
});

if (newChatBtn) {
  newChatBtn.addEventListener("click", async () => {
    if (running) return;
    stopSpeaking();
    if (invoke) {
      try {
        await invoke("reset_session");
      } catch {
        // Ignore reset failure.
      }
    }
    sessionTurns = 0;
    replyBar.classList.add("hidden");
    steps.replaceChildren();
    historyPanel.hidden = true;
    historyPanel.open = false;
    input.value = "";
    updateSubtitle("");
    resizePill();
    input.focus();
  });
}

replyClose.addEventListener("click", () => {
  replyBar.classList.add("hidden");
  resizePill();
});

window.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  if (running && invoke) {
    activeRunId += 1;
    pendingUtterance = null;
    setRunning(false);
    showReply("Stopped.");
    if (liveSessionActive) {
      liveSessionActive = false;
      invoke("stop_live_session").catch(() => {});
    }
    invoke("stop_run").catch(() => {});
  } else if (listeningEnabled) {
    disableListening();
  }
});

window.addEventListener("storage", () => {
  const state = loadProviderState();
  activeProvider = state.providerId || activeProvider;
  modelsByProvider = state.modelsByProvider;
  activeModel = localStorage.getItem("gliderun.model") || activeModel;
  activeMode = localStorage.getItem("gliderun.mode") || activeMode;
  if (onboardingCard && localStorage.getItem("gliderun.onboarded") === "1") {
    onboardingCard.classList.add("hidden");
    resizePill();
  }
  updateSubtitle();
});

updateSubtitle();
initProvider();
refreshSessionTurns();
if (localStorage.getItem("gliderun.default_mic") !== "0") enableListening();
function markOnboarded() {
  localStorage.setItem("gliderun.onboarded", "1");
  if (onboardingCard) onboardingCard.classList.add("hidden");
  resizePill();
}

if (onboardSettings) {
  onboardSettings.addEventListener("click", () => {
    markOnboarded();
    if (invoke) invoke("open_settings").catch(() => {});
  });
}

if (onboardTry) {
  onboardTry.addEventListener("click", () => {
    markOnboarded();
    if (!invoke || running) return;
    input.value = "label Hello";
    const prevMode = activeMode;
    activeMode = "dry_run";
    form.dispatchEvent(new Event("submit", { cancelable: true }));
    activeMode = prevMode;
  });
}

if (onboardSkip) {
  onboardSkip.addEventListener("click", markOnboarded);
}

if (onboardingCard && localStorage.getItem("gliderun.onboarded") !== "1" && !collapsed) {
  onboardingCard.classList.remove("hidden");
  resizePill();
  if (invoke && sessionStorage.getItem("gliderun.setupOpened") !== "1") {
    sessionStorage.setItem("gliderun.setupOpened", "1");
    invoke("open_settings").catch(() => {});
  }
}
