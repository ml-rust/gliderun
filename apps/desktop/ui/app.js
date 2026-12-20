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
const activityNewChatBtn = document.getElementById("activity-new-chat-btn");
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
let conversationState = "idle"; // "idle" | "listening" | "transcribing"
let voiceOutputState = "silent"; // "silent" | "speaking" | "cooldown"
let engagementState = "standby"; // "standby" | "engaged" | "running" | "speaking" | "awaiting_reply"

function getAddressingMode() {
  return localStorage.getItem("gliderun.addressingMode") || "smart";
}
let executionState = "idle"; // "idle" | "running" | "awaiting_confirm" | "awaiting_ask_user"
let voiceCooldownTimer = null;
const COOLDOWN_PREROLL_MAX_SAMPLES = 7680; // 480 ms @ 16 kHz
let cooldownPreRollBuf = [];
let cooldownPreRollSamples = 0;

function clearCooldownPreRoll() {
  cooldownPreRollBuf = [];
  cooldownPreRollSamples = 0;
}

function appendCooldownPreRoll(chunk) {
  if (!chunk || chunk.length === 0) return;
  cooldownPreRollBuf.push(chunk);
  cooldownPreRollSamples += chunk.length;
  while (cooldownPreRollSamples > COOLDOWN_PREROLL_MAX_SAMPLES && cooldownPreRollBuf.length > 0) {
    const excess = cooldownPreRollSamples - COOLDOWN_PREROLL_MAX_SAMPLES;
    const head = cooldownPreRollBuf[0];
    if (head.length <= excess) {
      cooldownPreRollBuf.shift();
      cooldownPreRollSamples -= head.length;
    } else {
      cooldownPreRollBuf[0] = head.subarray(excess);
      cooldownPreRollSamples -= excess;
    }
  }
}
let uiRequestSeq = 0;
let activeRustRunId = 0;
let modalShownAtMs = 0;
let savedPromptBeforeAskUser = "";
const defaultPromptPlaceholder = input?.placeholder || "Ask GlideRun…";
let sessionTurns = 0;

const MODE_LABELS = {
  dry_run: "Preview",
  guide: "Guide",
  confirm: "Confirm",
  live: "Live",
};

let annotationsActive = false;

function syncHasMessages() {
  const hasUiMessages = Boolean(
    (activityList && activityList.children.length > 0) ||
      (replyBar && !replyBar.classList.contains("hidden"))
  );
  document.body.dataset.hasMessages = sessionTurns > 0 || hasUiMessages ? "1" : "0";
}

function setAnnotationsActive(active) {
  annotationsActive = Boolean(active);
  document.body.dataset.annotationsActive = annotationsActive ? "1" : "0";
  syncHasMessages();
}


const activityPanel = document.getElementById("activity-panel");
const activityList = document.getElementById("activity-list");
const activityExportBtn = document.getElementById("activity-export-btn");
const modeBadge = document.getElementById("mode");
const targetPill = document.getElementById("target-pill");
const providerLabel = document.getElementById("provider");
let collapsed = false;

const VALID_MODES = new Set(["dry_run", "confirm", "guide", "live"]);

function readJsonIdArray(key, fallbackScalarKey) {
  const raw = localStorage.getItem(key);
  if (raw) {
    try {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        return [...new Set(parsed.map((v) => String(v || "").trim()).filter(Boolean))];
      }
    } catch {
      // Fallback to scalar key below.
    }
  }
  const scalar = (localStorage.getItem(fallbackScalarKey) || "").trim();
  if (scalar && scalar !== "__all__") return [scalar];
  return [];
}

function getCaptureSelection() {
  const rawKind = localStorage.getItem("gliderun.captureKind");
  const monitorIdsRaw = readJsonIdArray("gliderun.monitorIds", "gliderun.monitorId");
  const windowIdsRaw = readJsonIdArray("gliderun.bgWindowIds", "gliderun.bgWindowId");

  let captureKind = "auto";
  if (rawKind === "all" || rawKind === "all_monitors") {
    captureKind = "all_monitors";
  } else if (rawKind === "monitor" || rawKind === "monitors") {
    captureKind = monitorIdsRaw.length >= 2 ? "monitors" : monitorIdsRaw.length === 1 ? "monitor" : "auto";
  } else if (rawKind === "window" || rawKind === "windows") {
    captureKind = windowIdsRaw.length > 0 ? "windows" : "auto";
  } else if (rawKind === "auto") {
    captureKind = "auto";
  } else if (windowIdsRaw.length > 0) {
    captureKind = "windows";
  }

  const allowFocusFallback = localStorage.getItem("gliderun.bgAllowFocusFallback") === "true";
  const storedLabel = (localStorage.getItem("gliderun.captureLabel") || "").trim();

  let monitorId = null;
  let monitorIds = [];
  let windowId = null;
  let windowIds = [];

  if (captureKind === "all_monitors") {
    monitorId = "__all__";
    monitorIds = monitorIdsRaw;
  } else if (captureKind === "monitor") {
    monitorIds = monitorIdsRaw.slice(0, 1);
    monitorId = monitorIds[0] || null;
  } else if (captureKind === "monitors") {
    monitorIds = monitorIdsRaw;
    monitorId = monitorIds.length === 1 ? monitorIds[0] : null;
  } else if (captureKind === "windows") {
    windowIds = windowIdsRaw;
    windowId = windowIds.length === 1 ? windowIds[0] : null;
  }

  let label = "Auto";
  if (captureKind === "all_monitors") {
    label = "All Displays";
  } else if (captureKind === "monitors") {
    label = `${monitorIds.length} Displays`;
  } else if (captureKind === "monitor") {
    label = storedLabel || "Display";
  } else if (captureKind === "windows") {
    label = windowIds.length >= 2 ? `${windowIds.length} Windows` : (storedLabel || "Window");
  }

  let labels = [];
  try {
    const parsed = JSON.parse(localStorage.getItem("gliderun.captureLabels") || "[]");
    if (Array.isArray(parsed)) labels = parsed.map((s) => String(s || "").trim()).filter(Boolean);
  } catch {}

  return { captureKind, monitorId, monitorIds, windowId, windowIds, allowFocusFallback, label, labels };
}

const KNOWN_APP_NAMES = {
  notepad: "Notepad",
  chrome: "Google Chrome",
  code: "VS Code",
  msedge: "Microsoft Edge",
  windowsterminal: "Windows Terminal",
  explorer: "File Explorer",
  firefox: "Firefox",
  slack: "Slack",
  discord: "Discord",
  spotify: "Spotify",
  teams: "Microsoft Teams",
  ms_teams: "Microsoft Teams",
  winword: "Word",
  excel: "Excel",
  powerpnt: "PowerPoint",
  outlook: "Outlook",
};

function friendlyAppName(raw) {
  const s = String(raw || "").trim();
  if (!s) return "";
  // Strip Windows/POSIX directory prefixes.
  let base = s.split(/[\\/]/).pop() || s;
  // Strip .exe / .app suffixes.
  base = base.replace(/\.(exe|app)$/i, "");
  // Clean bare MSIX package IDs (e.g. Microsoft.WindowsNotepad_11.2409_x64__8wekyb3d8bbwe).
  if (/^[A-Za-z0-9.-]+_[A-Za-z0-9.+-]+__[a-z0-9]+$/i.test(base)) {
    const pkg = base.split("_")[0];
    base = pkg.split(".").pop() || pkg;
  }
  const stem = base.toLowerCase();
  if (KNOWN_APP_NAMES[stem]) return KNOWN_APP_NAMES[stem];
  return base;
}

const DEFAULT_SCREEN_CAPTURE = {
  kind: "auto",
  monitorId: "auto",
  monitorIds: [],
  label: "Auto",
  labels: [],
  allDisplaysMode: "foveated",
};

let currentBootId = null;
let bootIdReady = null;

function readLastScreenCapture() {
  try {
    const raw = JSON.parse(localStorage.getItem("gliderun.lastScreenCapture") || "null");
    if (raw && typeof raw === "object" && raw.kind) {
      return {
        kind: String(raw.kind),
        monitorId: raw.monitorId || "auto",
        monitorIds: Array.isArray(raw.monitorIds) ? raw.monitorIds : [],
        label: String(raw.label || "Auto"),
        labels: Array.isArray(raw.labels) ? raw.labels : [],
        allDisplaysMode: raw.allDisplaysMode === "all" ? "all" : "foveated",
      };
    }
  } catch {}
  return { ...DEFAULT_SCREEN_CAPTURE };
}

function writeScreenCaptureToStorage(screen) {
  const s = screen || DEFAULT_SCREEN_CAPTURE;
  const kind = s.kind || "auto";
  localStorage.setItem("gliderun.captureKind", kind);
  localStorage.setItem("gliderun.captureLabel", s.label || "Auto");
  localStorage.setItem("gliderun.captureLabels", JSON.stringify(Array.isArray(s.labels) ? s.labels : []));
  if (kind === "all_monitors") {
    localStorage.setItem("gliderun.monitorId", "__all__");
    localStorage.setItem("gliderun.monitorIds", JSON.stringify(Array.isArray(s.monitorIds) ? s.monitorIds : []));
  } else if (kind === "monitor" || kind === "monitors") {
    const ids = Array.isArray(s.monitorIds) && s.monitorIds.length > 0
      ? s.monitorIds
      : (s.monitorId && s.monitorId !== "auto" && s.monitorId !== "__all__" ? [s.monitorId] : []);
    localStorage.setItem("gliderun.monitorId", ids.length === 1 ? ids[0] : (ids[0] || "auto"));
    localStorage.setItem("gliderun.monitorIds", JSON.stringify(ids));
  } else {
    localStorage.setItem("gliderun.monitorId", "auto");
    localStorage.setItem("gliderun.monitorIds", "[]");
  }
  localStorage.setItem("gliderun.allDisplaysMode", s.allDisplaysMode === "all" ? "all" : "foveated");
  localStorage.removeItem("gliderun.bgWindowId");
  localStorage.removeItem("gliderun.bgWindowIds");
  localStorage.removeItem("gliderun.bgWindowTitle");
  localStorage.removeItem("gliderun.captureBootId");
}

function applyAutoCaptureReset() {
  writeScreenCaptureToStorage(DEFAULT_SCREEN_CAPTURE);
  updateTargetPill();
}

function ensureBootId() {
  if (bootIdReady) return bootIdReady;
  bootIdReady = (async () => {
    if (!invoke) return null;
    try {
      currentBootId = await invoke("get_boot_id");
    } catch {
      return null;
    }
    const rawKind = localStorage.getItem("gliderun.captureKind");
    const isWindowPin = rawKind === "window" || rawKind === "windows";
    const storedBootId = localStorage.getItem("gliderun.captureBootId");
    if (isWindowPin && storedBootId !== currentBootId) {
      const restored = readLastScreenCapture();
      writeScreenCaptureToStorage(restored);
      try {
        await invoke("set_active_capture_scope", {
          captureKind: restored.kind,
          monitorId: restored.kind === "all_monitors" ? "__all__" : (restored.monitorId !== "auto" ? restored.monitorId : null),
          monitorIds: restored.monitorIds || [],
          targetWindowId: null,
          targetWindowIds: [],
          allowFocusFallback: false,
        });
      } catch {}
    }
    return currentBootId;
  })();
  return bootIdReady;
}

function updateTargetPill() {
  if (!targetPill) return;
  const { captureKind, label, labels } = getCaptureSelection();
  let text = label;
  let tooltip = `Target: ${label} — click to change`;
  if (captureKind === "windows") {
    if (labels.length >= 2) {
      const friendly = labels.map(friendlyAppName);
      text = `${friendly[0]} +${friendly.length - 1}`;
      tooltip = `Targets (${friendly.length}):\n${friendly.map((l) => "• " + l).join("\n")}\nClick to change`;
    } else {
      const single = friendlyAppName(labels[0] || label);
      text = single || "Window";
      tooltip = `Target: ${text} — click to change`;
    }
  } else if (captureKind === "monitors" && labels.length >= 2) {
    text = `${labels.length} Displays`;
    tooltip = `Targets (${labels.length}):\n${labels.map((l) => "• " + l).join("\n")}\nClick to change`;
  }
  const labelEl = targetPill.querySelector(".target-label");
  if (labelEl) {
    labelEl.textContent = text;
  } else {
    targetPill.textContent = text;
  }
  targetPill.title = tooltip;
  targetPill.classList.toggle("target-pinned", captureKind !== "auto");
}

modeBadge?.addEventListener("click", async (e) => {
  e.stopPropagation();
  if (!invoke) return;
  try {
    await invoke("show_mode_menu", { currentMode: activeMode });
  } catch {
    try {
      await invoke("open_settings_tab", { tab: "execution" });
    } catch {}
  }
});

targetPill?.addEventListener("click", async (e) => {
  e.stopPropagation();
  if (invoke) {
    try {
      await invoke("open_settings_tab", { tab: "capture" });
    } catch (err) {
      console.error("open_settings_tab failed:", err);
    }
  }
});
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
  document.body.dataset.running = running ? "1" : "0";
  syncHasMessages();
  providerLabel.textContent = running ? runProvider : activeProvider;
  providerLabel.title = (modelsByProvider[activeProvider] || "").trim() || activeModel;
  if (sessionTurnsLabel) {
    if (
      executionState === "idle" &&
      !speechActive &&
      voiceOutputState === "silent" &&
      !extra &&
      sessionTurns > 0
    ) {
      sessionTurnsLabel.textContent = sessionTurns === 1 ? "1 msg" : `${sessionTurns} msgs`;
      sessionTurnsLabel.title = "Click to start a new chat";
      sessionTurnsLabel.setAttribute("role", "button");
      sessionTurnsLabel.setAttribute("tabindex", "0");
      sessionTurnsLabel.classList.remove("hidden");
      statusText?.classList.add("has-turns");
    } else {
      sessionTurnsLabel.textContent = "";
      sessionTurnsLabel.removeAttribute("title");
      sessionTurnsLabel.classList.add("hidden");
      statusText?.classList.remove("has-turns");
    }
  }
  let defaultLabel = "Ready";
  let defaultTitle = "Ready";
  if (speechActive) {
    defaultLabel = "Speech detected";
    defaultTitle = "Speech detected";
  } else if (listeningEnabled) {
    if (engagementState === "speaking") {
      defaultLabel = "Speaking";
      defaultTitle = "Speaking";
    } else if (engagementState === "engaged") {
      defaultLabel = "Active";
      defaultTitle = "Active — listening for follow-up";
    } else if (getAddressingMode() === "wake_word") {
      defaultLabel = "Standby";
      defaultTitle = 'Say "Hey GlideRun" to wake';
    } else {
      defaultLabel = "Listening";
      defaultTitle = "Listening";
    }
  }
  statusText.textContent = extra || defaultLabel;
  statusText.title = extra || defaultTitle;
  form.classList.toggle("speech", speechActive && !running);
  form.classList.toggle("engaged", listeningEnabled && engagementState === "engaged" && !running && !speechActive);
  form.classList.toggle("busy", running);
  micBtn.disabled = micPending;
  micBtn.setAttribute("aria-pressed", String(listeningEnabled));
  micBtn.title = micPending ? "Requesting microphone access" :
    listeningEnabled ? "Microphone on · Click to turn off" : "Microphone off · Click to turn on";
  orbBtn.title = "Expand GlideRun · " + statusText.textContent + " · " + modeBadge.textContent;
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
  syncHasMessages();
}

function showReply(text) {
  replyText.textContent = text;
  replyBar.classList.remove("hidden");
  syncHasMessages();
  replyBar.scrollTop = 0;
  if (collapsed && !running) setCollapsed(false);
  resizePill();
}

let activeReplyAudio = null;
let activeReplyAudioUrl = null;

let speakSeq = 0;
let lastRunEndedAtMs = 0;
let lastTtsEndedAtMs = 0;
const recentSpokenReplies = [];

function recordSpokenReply(text) {
  const clean = String(text || "").trim();
  if (!clean) return;
  const now = Date.now();
  recentSpokenReplies.push({ text: clean, endedAtMs: now });
  while (recentSpokenReplies.length > 12 || (recentSpokenReplies.length && now - recentSpokenReplies[0].endedAtMs > 8000)) {
    recentSpokenReplies.shift();
  }
}

function normalizeEchoText(text) {
  return String(text || "")
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s]/gu, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function isProbableTtsEcho(transcript) {
  const now = Date.now();
  while (recentSpokenReplies.length && now - recentSpokenReplies[0].endedAtMs > 8000) {
    recentSpokenReplies.shift();
  }
  const norm = normalizeEchoText(transcript);
  if (!norm) return false;
  const tokens = norm.split(" ").filter(Boolean);
  if (tokens.length < 2) return false;
  const tokenSet = new Set(tokens);

  for (const entry of recentSpokenReplies) {
    if (now - entry.endedAtMs > 8000) continue;
    const refNorm = normalizeEchoText(entry.text);
    if (!refNorm) continue;
    if (norm.length >= 12 && tokens.length >= 3 && (refNorm.includes(norm) || norm.includes(refNorm))) {
      return true;
    }
    const refTokens = new Set(refNorm.split(" ").filter(Boolean));
    if (!refTokens.size) continue;
    let intersection = 0;
    for (const t of tokenSet) {
      if (refTokens.has(t)) intersection += 1;
    }
    const union = tokenSet.size + refTokens.size - intersection;
    if (union > 0 && intersection / union >= 0.6) {
      return true;
    }
  }
  return false;
}

let voiceOutputSeq = Date.now() * 1000;
let voiceOutputSyncChain = Promise.resolve();
let liveAudioSpeaking = false;
let lastDetectedLanguage = "";

function startVoiceCooldown() {
  const now = Date.now();
  lastTtsEndedAtMs = now;
  for (const entry of recentSpokenReplies) {
    entry.endedAtMs = now;
  }
  clearTimeout(voiceCooldownTimer);
  liveAudioSpeaking = false;
  voiceOutputState = "cooldown";
  syncVoiceOutputState("cooldown");
  voiceCooldownTimer = setTimeout(() => {
    voiceCooldownTimer = null;
    if (voiceOutputState === "cooldown") {
      voiceOutputState = "silent";
      updateSubtitle();
    }
  }, 350);
}

function stopSpeaking() {
  speakSeq += 1;
  browserSpeakSeq += 1;
  if (voiceCooldownTimer) {
    clearTimeout(voiceCooldownTimer);
    voiceCooldownTimer = null;
  }
  if (liveAudioWatchdog) {
    clearTimeout(liveAudioWatchdog);
    liveAudioWatchdog = null;
  }
  liveAudioSpeaking = false;
  voiceOutputState = "silent";
  syncVoiceOutputState("silent");
  window.speechSynthesis?.cancel();
  if (invoke) {
    invoke("cancel_tts_stream").catch(() => {});
  }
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
  if (livePlaybackCtx) {
    livePlaybackCtx.close().catch(() => {});
    livePlaybackCtx = null;
    liveNextPlayTime = 0;
  }
}

async function playLiveAudio(ev, fallbackText = "", { fromStream = false } = {}) {
  const enabled =
    localStorage.getItem("gliderun.speak") === "1" ||
    localStorage.getItem("gliderun.speak_replies") === "1";
  if (!enabled || !ev?.bytes) return false;

  const spokenText =
    typeof ev.text === "string" && ev.text.trim() ? ev.text : fallbackText;
  if (typeof spokenText === "string" && spokenText.trim()) {
    recordSpokenReply(spokenText);
  }
  clearCooldownPreRoll();
  voiceOutputState = "priming";
  resetVadState({ resetNoiseFloor: false });
  let startedSpeaking = false;
  try {
  let bytes;
  if (typeof ev.bytes === "string") {
    const bin = atob(ev.bytes);
    bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  } else if (Array.isArray(ev.bytes)) {
    bytes = new Uint8Array(ev.bytes);
  } else {
    return;
  }
  if (!bytes.length) return;

  const mime = String(ev.mime_type || "audio/pcm").toLowerCase();
  if (mime.startsWith("audio/pcm") || mime.startsWith("audio/l16")) {
    const rateMatch = mime.match(/rate=(\d+)/);
    const parsedRate = rateMatch ? parseInt(rateMatch[1], 10) : 24000;
    const sampleRate =
      Number.isFinite(parsedRate) && parsedRate >= 8000 && parsedRate <= 192000
        ? parsedRate
        : 24000;
    const sampleCount = Math.floor(bytes.byteLength / 2);
    if (!sampleCount) return;
    if (!livePlaybackCtx || livePlaybackCtx.state === "closed") {
      livePlaybackCtx = new AudioContext({ sampleRate });
      liveNextPlayTime = 0;
    }
    const ctx = livePlaybackCtx;
    if (ctx.state === "suspended") {
      await ctx.resume().catch(() => {});
    }
    if (livePlaybackCtx !== ctx || ctx.state === "closed") return;
    const view = new DataView(bytes.buffer, bytes.byteOffset, sampleCount * 2);
    const audioBuf = ctx.createBuffer(1, sampleCount, sampleRate);
    const chan = audioBuf.getChannelData(0);
    for (let i = 0; i < sampleCount; i++) {
      chan[i] = view.getInt16(i * 2, true) / 32768;
    }
    const src = ctx.createBufferSource();
    src.buffer = audioBuf;
    src.connect(ctx.destination);
    const startAt = Math.max(ctx.currentTime, liveNextPlayTime);
    liveNextPlayTime = startAt + audioBuf.duration;
    clearCooldownPreRoll();
    voiceOutputState = "speaking";
    if (!liveAudioSpeaking) {
      liveAudioSpeaking = true;
      syncVoiceOutputState("speaking", spokenText);
    }
    startedSpeaking = true;
    if (liveAudioWatchdog) {
      clearTimeout(liveAudioWatchdog);
      liveAudioWatchdog = null;
    }
    const watchdogMs = Math.max(200, (liveNextPlayTime - ctx.currentTime) * 1000 + 350);
    liveAudioWatchdog = setTimeout(() => {
      liveAudioWatchdog = null;
      if (voiceOutputState === "speaking") {
        startVoiceCooldown();
      }
    }, watchdogMs);
    src.onended = () => {
      if (livePlaybackCtx === ctx && ctx.currentTime >= liveNextPlayTime - 0.02) {
        if (liveAudioWatchdog) {
          clearTimeout(liveAudioWatchdog);
          liveAudioWatchdog = null;
        }
        startVoiceCooldown();
      }
    };
    src.start(startAt);
    return true;
  }

  stopSpeaking();
  clearCooldownPreRoll();
  voiceOutputState = "priming";
  resetVadState({ resetNoiseFloor: false });
  const blob = new Blob([bytes], { type: ev.mime_type || "audio/wav" });
  const url = URL.createObjectURL(blob);
  const audio = new Audio(url);
  activeReplyAudio = audio;
  activeReplyAudioUrl = url;
  const cleanup = () => {
    audio.onended = null;
    audio.onerror = null;
    if (activeReplyAudio === audio) activeReplyAudio = null;
    if (activeReplyAudioUrl === url) activeReplyAudioUrl = null;
    URL.revokeObjectURL(url);
  };
  clearCooldownPreRoll();
  voiceOutputState = "speaking";
  syncVoiceOutputState("speaking", spokenText);
  startedSpeaking = true;
  audio.onended = () => {
    cleanup();
    startVoiceCooldown();
  };
  audio.onerror = () => {
    cleanup();
    startVoiceCooldown();
  };
  try {
    await audio.play();
  } catch {
    cleanup();
    startVoiceCooldown();
  }
  return startedSpeaking;
  } finally {
    if (!fromStream && !startedSpeaking && voiceOutputState === "priming") {
      voiceOutputState = "silent";
      syncVoiceOutputState("silent");
    }
  }
}

let browserSpeakSeq = 0;

function speakWithBrowser(text, speed) {
  if (!window.speechSynthesis) {
    voiceOutputState = "silent";
    syncVoiceOutputState("silent");
    return;
  }
  const mySeq = ++browserSpeakSeq;
  recordSpokenReply(text);
  const normalizeLang = (raw) => String(raw || "").trim().replace(/_/g, "-").toLowerCase();
  const policy = localStorage.getItem("gliderun.responseLanguagePolicy") || "match_user";
  const primaryLang = normalizeLang(localStorage.getItem("gliderun.primaryLanguage") || "");
  const targetLang = (policy === "match_user" && lastDetectedLanguage)
    ? lastDetectedLanguage
    : primaryLang;
  const pickVoice = (voices, target) => {
    if (!target || !Array.isArray(voices) || voices.length === 0) return null;
    const exact = voices.find((v) => normalizeLang(v.lang) === target);
    if (exact) return exact;
    const base = target.split("-")[0];
    return (
      voices.find((v) => normalizeLang(v.lang).startsWith(`${target}-`)) ||
      voices.find((v) => normalizeLang(v.lang) === base) ||
      voices.find((v) => normalizeLang(v.lang).startsWith(`${base}-`)) ||
      null
    );
  };
  const queueUtterance = (voices) => {
    if (mySeq !== browserSpeakSeq) return;
    let started = false;
    try {
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.rate = speed;
      if (targetLang) {
        utterance.lang = targetLang;
        const match = pickVoice(voices, targetLang);
        if (match) utterance.voice = match;
      }
      clearCooldownPreRoll();
      voiceOutputState = "speaking";
      syncVoiceOutputState("speaking", text);
      started = true;
      const watchdog = setTimeout(() => {
        if (mySeq !== browserSpeakSeq) return;
        if (voiceOutputState === "speaking") startVoiceCooldown();
      }, Math.max(4000, text.length * 120));
      utterance.onend = () => {
        if (mySeq !== browserSpeakSeq) return;
        clearTimeout(watchdog);
        startVoiceCooldown();
      };
      utterance.onerror = () => {
        if (mySeq !== browserSpeakSeq) return;
        clearTimeout(watchdog);
        startVoiceCooldown();
      };
      window.speechSynthesis.speak(utterance);
    } finally {
      if (!started) {
        voiceOutputState = "silent";
        syncVoiceOutputState("silent");
      }
    }
  };
  window.speechSynthesis.cancel();
  const initialVoices = window.speechSynthesis.getVoices();
  if (!targetLang || initialVoices.length > 0) {
    queueUtterance(initialVoices);
    return;
  }
  let settled = false;
  const finish = () => {
    if (settled) return;
    settled = true;
    clearTimeout(timer);
    window.speechSynthesis.removeEventListener("voiceschanged", onVoicesChanged);
    queueUtterance(window.speechSynthesis.getVoices());
  };
  const onVoicesChanged = () => finish();
  const timer = setTimeout(finish, 250);
  window.speechSynthesis.addEventListener("voiceschanged", onVoicesChanged, { once: true });
}

function syncVoiceOutputState(state, text = null) {
  if (!invoke) return;
  voiceOutputSeq = Math.max(voiceOutputSeq + 1, Date.now() * 1000);
  const seq = voiceOutputSeq;
  voiceOutputSyncChain = voiceOutputSyncChain
    .then(() => invoke("set_voice_output_state", { state, text, seq }))
    .catch(() => {});
}

async function speak(text) {
  const enabled =
    localStorage.getItem("gliderun.speak") === "1" ||
    localStorage.getItem("gliderun.speak_replies") === "1";
  if (!enabled || !text) return;

  stopSpeaking();
  clearCooldownPreRoll();
  voiceOutputState = "priming";
  syncVoiceOutputState("speaking", text);
  resetVadState({ resetNoiseFloor: false });
  recordSpokenReply(text);
  const seq = ++speakSeq;
  let handedOff = false;

  const rawSpeed = parseFloat(localStorage.getItem("gliderun.ttsSpeed") || "1.0");
  const speed = Number.isFinite(rawSpeed) ? Math.min(2.0, Math.max(0.5, rawSpeed)) : 1.0;
  const ttsEngine = (localStorage.getItem("gliderun.ttsEngine") || "system").trim();
  const localNeuralEngine = () => {
    const modelEngine = (localStorage.getItem("gliderun.ttsModelEngine") || "").trim();
    if (modelEngine === "kokoro" || modelEngine === "vits" || modelEngine === "voxcpm2") {
      return modelEngine;
    }
    if (ttsEngine === "kokoro" || ttsEngine === "vits" || ttsEngine === "voxcpm2") {
      return ttsEngine;
    }
    return null;
  };

  if (ttsEngine && ttsEngine !== "system" && invoke) {
    const voice = localStorage.getItem("gliderun.ttsVoice")?.trim() || null;
    const style = localStorage.getItem("gliderun.ttsStyle")?.trim() || null;
    if (ttsEngine === "axp-tts" && typeof AudioContext !== "undefined" && typeof listen === "function") {
      let unlisten = null;
      let streamedAny = false;
      let ttsAudioChain = Promise.resolve();
      try {
        unlisten = await listen("gliderun://tts-chunk", (event) => {
          if (seq !== speakSeq) return;
          const payload = event && event.payload;
          if (!payload || !payload.pcm_base64) return;
          const rate = Number.isFinite(payload.sample_rate) ? payload.sample_rate : 24000;
          ttsAudioChain = ttsAudioChain
            .then(async () => {
              if (seq !== speakSeq) return;
              const played = await playLiveAudio({
                bytes: payload.pcm_base64,
                mime_type: `audio/pcm;rate=${rate}`,
                text,
              }, text, { fromStream: true });
              if (played) streamedAny = true;
            })
            .catch(() => {});
        });
        await invoke("speak_reply_stream", {
          text,
          voice,
          speed,
          ttsEngine: localNeuralEngine(),
        });
        if (unlisten) unlisten();
        await ttsAudioChain;
        if (seq !== speakSeq) return;
        if (streamedAny) {
          handedOff = true;
          return;
        }
      } catch {
        if (unlisten) unlisten();
        await ttsAudioChain;
        if (seq !== speakSeq) return;
      }
    }
    let cleanup = null;
    try {
      const res = await invoke("speak_reply", {
        engineId: ttsEngine,
        text,
        voice,
        style,
        speed,
        ttsEngine: localNeuralEngine(),
      });
      if (seq !== speakSeq) return;
      const b64 = typeof res === "string" ? res : (res && res.wav_base64) || "";
      const speedApplied = typeof res === "object" && res !== null
        ? Boolean(res.speed_applied)
        : (ttsEngine === "axp-tts");
      if (!b64) throw new Error("empty tts audio");
      const bin = atob(b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      const blob = new Blob([bytes], { type: "audio/wav" });
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      audio.playbackRate = speedApplied ? 1.0 : speed;
      activeReplyAudio = audio;
      activeReplyAudioUrl = url;
      cleanup = () => {
        audio.onended = null;
        audio.onerror = null;
        if (activeReplyAudio === audio) activeReplyAudio = null;
        if (activeReplyAudioUrl === url) activeReplyAudioUrl = null;
        URL.revokeObjectURL(url);
      };
      clearCooldownPreRoll();
      voiceOutputState = "speaking";
      syncVoiceOutputState("speaking", text);
      audio.onended = () => {
        cleanup();
        startVoiceCooldown();
      };
      audio.onerror = () => {
        cleanup();
        speakWithBrowser(text, speed);
      };
      handedOff = true;
      await audio.play();
      return;
    } catch {
      if (seq !== speakSeq) return;
      cleanup?.();
      handedOff = true;
      speakWithBrowser(text, speed);
      return;
    } finally {
      if (!handedOff && seq === speakSeq) {
        voiceOutputState = "silent";
        syncVoiceOutputState("silent");
      }
    }
  }

  handedOff = true;
  speakWithBrowser(text, speed);
}

function finishReply(text) {
  showReply(text);
  speak(text);
}

function isActivityEnabled() {
  return localStorage.getItem("gliderun_show_activity") === "true";
}

function syncActivityPanelVisibility() {
  if (!activityPanel) return;
  const enabled = isActivityEnabled();
  const hasItems = Boolean(activityList && activityList.children.length > 0);
  activityPanel.classList.toggle("hidden", !enabled || !hasItems);
  if (enabled && !hasItems && invoke) {
    invoke("get_conversation_history")
      .then((turns) => {
        if (!Array.isArray(turns) || activityList.children.length > 0) return;
        for (const t of turns) {
          if (t?.user_prompt) appendActivityMsg("user", t.user_prompt);
          if (t?.assistant_reply) appendActivityMsg("assistant", t.assistant_reply);
        }
      })
      .catch(() => {});
  }
  resizePill();
}

function appendActivityMsg(role, text) {
  if (!activityList || !text) return;
  while (activityList.children.length >= 200) {
    activityList.removeChild(activityList.firstChild);
  }
  const div = document.createElement("div");
  div.className = `chat-msg ${role}`;
  div.textContent = text;
  activityList.appendChild(div);
  activityList.scrollTop = activityList.scrollHeight;
  syncHasMessages();
  if (isActivityEnabled()) {
    activityPanel?.classList.remove("hidden");
    resizePill();
  }
}

window.addEventListener("storage", (e) => {
  if (e.key === "gliderun_show_activity") syncActivityPanelVisibility();
});

if (activityExportBtn) {
  activityExportBtn.addEventListener("click", async () => {
    if (!invoke) return;
    try {
      const res = await invoke("export_session_log", { format: "txt" });
      const exportedPath = res?.path ?? String(res);
      appendActivityMsg("meta", `Exported log: ${exportedPath}`);
    } catch (err) {
      appendActivityMsg("meta", `Export failed: ${window.formatUserError(err, "Could not export session log.")}`);
    }
  });
}

function setExecutionState(nextState, label = "", runOverride = null) {
  const wasActive = running;
  const isActive = nextState !== "idle";
  executionState = nextState;
  if (invoke) {
    const listenMode =
      nextState === "running"
        ? "stop_command_only"
        : nextState === "awaiting_confirm"
          ? "confirm_only"
          : nextState === "awaiting_ask_user"
            ? "ask_user_reply"
            : "full";
    invoke("set_voice_listen_mode", { mode: listenMode }).catch(() => {});
  }
  if (isActive && !wasActive) {
    activeRunId += 1;
    stopSpeaking();
    runMode = runOverride?.mode || activeMode;
    runProvider = runOverride?.provider || activeProvider;
    resetVadState({ resetNoiseFloor: false });
    replyBar.classList.add("hidden");
  } else if (!isActive && wasActive) {
    lastRunEndedAtMs = Date.now();
  }
  running = isActive;
  runBtn.classList.toggle("hidden", isActive);
  stopBtn.classList.toggle("hidden", !isActive);
  if (newChatBtn) newChatBtn.disabled = isActive;
  if (activityNewChatBtn) activityNewChatBtn.disabled = isActive;
  if (nextState !== "awaiting_confirm") hideConfirmBar();
  if (nextState !== "awaiting_ask_user") hideAskUserBar();
  updateSubtitle(label || (isActive ? "Working…" : ""));
  resizePill();
}

function setRunning(next) {
  setExecutionState(next ? "running" : "idle", next ? "Working…" : "");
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
  if (decision !== "deny") {
    setExecutionState("running", "Working…");
  }
  if (!id) return;
  await invoke("respond_confirm", { id, decision });
}

confirmAllow.addEventListener("click", () => sendConfirmDecision("approve"));
confirmAllowAll.addEventListener("click", () => sendConfirmDecision("approve_all"));
confirmDeny.addEventListener("click", () => sendConfirmDecision("deny"));

const askUserBar = document.getElementById("ask-user-bar");
const askUserQuestion = document.getElementById("ask-user-question");
const askUserDiagnosis = document.getElementById("ask-user-diagnosis");
const askUserResume = document.getElementById("ask-user-resume");
const askUserCancel = document.getElementById("ask-user-cancel");
let pendingAskUserId = null;

function hideAskUserBar() {
  pendingAskUserId = null;
  askUserBar.classList.add("hidden");
  if (input) {
    input.placeholder = defaultPromptPlaceholder;
    if (savedPromptBeforeAskUser && savedPromptBeforeAskUser !== activeSubmittedPrompt) {
      input.value = savedPromptBeforeAskUser;
    }
    savedPromptBeforeAskUser = "";
  }
  resizePill();
}

async function sendAskUserReply(kind, text = null) {
  const id = pendingAskUserId;
  if (kind === "reply" && text) {
    appendActivityMsg("user", text);
  }
  if (input) input.value = "";
  savedPromptBeforeAskUser = "";
  hideAskUserBar();
  if (executionState === "awaiting_ask_user") {
    setExecutionState("running", "Working…");
  }
  if (!id) return;
  await invoke("respond_ask_user", { id, kind, text });
}

askUserResume.addEventListener("click", () => sendAskUserReply("resume", null));
askUserCancel.addEventListener("click", () => sendAskUserReply("cancel", null));

async function initProvider() {
  if (!invoke) return;
  try {
    const list = await invoke("providers");
    const hasSavedProvider = localStorage.getItem("gliderun.provider") !== null;
    const saved = hasSavedProvider
      ? list.find((p) => p.id === activeProvider && p.available)
      : null;
    const chosen =
      saved ||
      list.find((p) => p.id !== "demo" && p.available) ||
      list.find((p) => p.available);
    if (chosen) {
      activeProvider = chosen.id;
      activeModel = chosen.default_model;
      if (!hasSavedProvider) {
        localStorage.setItem("gliderun.provider", chosen.id);
      }
      updateSubtitle();
    }
  } catch {
    updateSubtitle();
  }
}

if (listen) {
  listen("gliderun://trace-event", (event) => {
    const p = event?.payload;
    if (p?.event === "voice_event" && p.outcome === "detected_language" && typeof p.detail === "string") {
      const norm = p.detail.trim().replace(/_/g, "-").toLowerCase();
      if (norm) lastDetectedLanguage = norm;
    }
  });
  listen("gliderun://engagement-changed", (event) => {
    const next = event?.payload?.state;
    if (typeof next === "string" && next) {
      engagementState = next;
      updateSubtitle();
    }
  });
  listen("gliderun://voice-accepted", (event) => {
    const payload = event.payload;
    if (!payload || payload.request_id !== uiRequestSeq) return;
    if (input) input.value = payload.text || "";
    if (payload.text) appendActivityMsg("user", payload.text);
    setExecutionState("running", "Working…");
  });

  listen("gliderun://speculation-fired", (event) => {
    const payload = event.payload || {};
    const label =
      (typeof payload.label === "string" && payload.label.trim()) ||
      (typeof payload.consumed_prefix === "string" && payload.consumed_prefix.trim()) ||
      (typeof payload.action === "string" && payload.action.trim()) ||
      "Working ahead…";
    updateSubtitle(label);
  });

  listen("gliderun://worker-event", (event) => {
    const ev = event.payload;
    if (!ev) return;
    const type = ev.type || ev.event;
    if (type === "RunStarted" || type === "run_started") {
      activeRustRunId = ev.run_id ?? activeRustRunId;
      setExecutionState("running", "Working…");
      return;
    }
    if (ev.run_id != null && activeRustRunId && ev.run_id !== activeRustRunId) {
      return;
    }
    if (type === "StatusChanged" || type === "status_changed") {
      if ((executionState === "awaiting_confirm" || executionState === "awaiting_ask_user") && ev.phase === "working") {
        setExecutionState("running", ev.label || "Working…");
      } else {
        updateSubtitle(ev.label || "Working…");
      }
    } else if (type === "StepSummary" || type === "step_summary") {
      if (executionState === "awaiting_confirm" || executionState === "awaiting_ask_user") {
        setExecutionState("running", "Working…");
      }
    } else if (type === "ConfirmRequested" || type === "confirm_requested") {
      const req = ev.req || ev;
      if (document.body.classList.contains("compact")) setCollapsed(false);
      modalShownAtMs = Date.now();
      resetVadState();
      pendingConfirmId = req.id;
      confirmText.textContent = `${req.description} — ${req.safety?.reason || "Confirm action"}`;
      if (confirmAllowAll) {
        confirmAllowAll.hidden = req.safety?.risk === "confirm_strict";
      }
      if (onboardingCard) onboardingCard.classList.add("hidden");
      confirmBar.classList.remove("hidden");
      setExecutionState("awaiting_confirm", "Confirm action");
      appendActivityMsg("meta", `Confirm: ${req.description}`);
      resizePill();
    } else if (type === "AskUserRequested" || type === "ask_user_requested") {
      const req = ev.req || ev;
      if (document.body.classList.contains("compact")) setCollapsed(false);
      modalShownAtMs = Date.now();
      resetVadState();
      pendingAskUserId = req.id;
      askUserQuestion.textContent = req.question || "Input required";
      if (req.diagnosis) {
        askUserDiagnosis.textContent = req.diagnosis;
        askUserDiagnosis.classList.remove("hidden");
      } else {
        askUserDiagnosis.textContent = "";
        askUserDiagnosis.classList.add("hidden");
      }
      savedPromptBeforeAskUser = input?.value || "";
      if (input) {
        input.value = "";
        input.placeholder = "Reply to GlideRun...";
        input.focus();
      }
      if (onboardingCard) onboardingCard.classList.add("hidden");
      askUserBar.classList.remove("hidden");
      setExecutionState("awaiting_ask_user", "Waiting for reply");
      appendActivityMsg("assistant", req.question || "Input required");
      resizePill();
    } else if (type === "RunFinished" || type === "run_finished") {
      setExecutionState("idle");
      const summary = ev.outcome?.done_summary || ev.summary;
      const steps = Array.isArray(ev.outcome?.steps) ? ev.outcome.steps : [];
      let text = summary;
      if (!text && steps.length > 0) {
        const allPlanned = steps.every((s) => !s.executed);
        const verb = allPlanned ? "Planned" : "Completed";
        const lines = steps.map((s, i) => {
          const desc = s.description || s.output || s.action?.type || "action";
          return `${i + 1}. ${desc}`;
        });
        text = `${verb} ${steps.length} step${steps.length === 1 ? "" : "s"}:\n${lines.join("\n")}`;
      }
      if (text) {
        if (isActivityEnabled()) {
          appendActivityMsg("assistant", text);
          if (summary) speak(summary);
        } else {
          if (summary) finishReply(text);
          else showReply(text);
          appendActivityMsg("assistant", text);
        }
      }
      void refreshSessionTurns();
    } else if (type === "RunCancelled" || type === "run_cancelled") {
      const reason = String(ev.reason || "");
      if (reason === "ask_user_timeout") {
        cancelNoticeText = "Timed out waiting for reply";
      } else if (/takeover|user_takeover/i.test(reason)) {
        cancelNoticeText = "Paused — you took control";
      } else {
        cancelNoticeText = "";
      }
      setExecutionState("idle", cancelNoticeText);
      void refreshSessionTurns();
    } else if (type === "RunFailed" || type === "run_failed") {
      runFailedRenderedForId = activeRunId;
      setExecutionState("idle");
      if (ev.message && !/run cancelled|cancelled by user/i.test(ev.message)) {
        if (isActivityEnabled()) {
          appendActivityMsg("meta", `Error: ${ev.message}`);
        } else {
          showReply(ev.message);
          appendActivityMsg("meta", `Error: ${ev.message}`);
        }
      }
      void refreshSessionTurns();
    }
  });
  let liveReplyBuf = "";
  let lastLiveTranscript = "";
  let lastLiveReply = "";
  listen("gliderun://toggle-collapse", () => {
    setCollapsed(!collapsed);
  });

  listen("gliderun://menu-new-chat", () => {
    void startNewChat();
  });
  listen("gliderun://barge-in", () => {
    stopSpeaking();
    liveReplyBuf = "";
    liveActivityBubble = null;
  });
  listen("gliderun://live-event", (event) => {
    const ev = event.payload;
    if (!ev) return;
    if (ev.type === "transcript" && typeof ev.text === "string") {
      if (liveActivityBubble) {
        lastLiveReply = liveReplyBuf;
        liveActivityBubble = null;
      } else if (liveReplyBuf && liveReplyBuf !== lastLiveReply) {
        appendActivityMsg("assistant", liveReplyBuf);
        lastLiveReply = liveReplyBuf;
      }
      liveReplyBuf = "";
      input.value = ev.text;
      const trimmed = ev.text.trim();
      if (trimmed && trimmed !== lastLiveTranscript) {
        appendActivityMsg("user", trimmed);
        lastLiveTranscript = trimmed;
      }
      refreshSessionTurns();
    } else if (ev.type === "reply_text" && typeof ev.text === "string") {
      liveReplyBuf += ev.text;
      if (isActivityEnabled()) {
        if (!liveActivityBubble) {
          appendActivityMsg("assistant", liveReplyBuf);
          liveActivityBubble = activityList?.lastElementChild || null;
        } else {
          liveActivityBubble.textContent = liveReplyBuf;
          if (activityList) activityList.scrollTop = activityList.scrollHeight;
        }
      } else {
        showReply(liveReplyBuf);
      }
    } else if (ev.type === "reply_audio") {
      playLiveAudio(ev, liveReplyBuf || lastLiveReply);
    } else if (ev.type === "actions") {
      updateSubtitle("Running live action…");
    } else if (ev.type === "notice" && typeof ev.text === "string" && ev.text.trim()) {
      if (isActivityEnabled()) appendActivityMsg("meta", ev.text);
      else showReply(ev.text);
    } else if (ev.type === "closed") {
      if (liveActivityBubble) {
        lastLiveReply = liveReplyBuf;
        liveActivityBubble = null;
      } else if (liveReplyBuf && liveReplyBuf !== lastLiveReply) {
        appendActivityMsg("assistant", liveReplyBuf);
        lastLiveReply = liveReplyBuf;
      }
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
      if (typeof st.mic_on === "boolean") listeningEnabled = active;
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
  listen("gliderun://annotation", () => {
    setAnnotationsActive(true);
  });
  listen("gliderun://annotations-clear", () => {
    setAnnotationsActive(false);
  });
  listen("gliderun://session-updated", () => {
    void refreshSessionTurns();
  });
  listen("gliderun://capture-scope-reset", () => {
    applyAutoCaptureReset();
  });
  listen("gliderun://set-mode", (event) => {
    const next = typeof event?.payload === "string" ? event.payload : null;
    if (!next || !VALID_MODES.has(next)) return;
    if (localStorage.getItem("gliderun.mode") === next) return;
    localStorage.setItem("gliderun.mode", next);
    activeMode = next;
    updateSubtitle();
  });
}

let pendingInputSource = "typed";
let activeSubmittedPrompt = "";
let cancelNoticeText = "";

input?.addEventListener("input", () => {
  cancelNoticeText = "";
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const override = pendingRunOverride;
  pendingRunOverride = null;
  const prompt = input.value.trim();
  const inputSource = pendingInputSource;
  pendingInputSource = "typed";
  if (!prompt || !invoke) return;
  activeSubmittedPrompt = prompt;
  input.value = "";
  if (executionState === "awaiting_ask_user") {
    await sendAskUserReply("reply", prompt);
    return;
  }
  if (executionState !== "idle") return;
  cancelNoticeText = "";
  if (onboardingCard) onboardingCard.classList.add("hidden");

  const runModeValue = override?.mode || activeMode;
  const runProviderValue = override?.provider || effectiveProviderSpec();
  const useDemoBackend =
    override?.useDemoBackend ?? (activeProvider === "demo" && activeMode === "dry_run");

  resetVadState();
  appendActivityMsg("user", prompt);
  setExecutionState("running", "Working…", override);
  const runId = activeRunId;
  try {
    await ensureBootId();
    const captureSel = getCaptureSelection();
    const outcome = await invoke("run_prompt", {
      prompt,
      mode: runModeValue,
      provider: runProviderValue,
      useDemoBackend,
      inputSource,
      actionSpeed: null,
      monitorId: captureSel.monitorId,
      monitorIds: captureSel.monitorIds,
      windowId: captureSel.windowId,
      windowIds: captureSel.windowIds,
      allowFocusFallback: captureSel.allowFocusFallback,
    });
    if (activeRunId !== runId || bargeInRunId === runId || pendingUtterance) return;
  } catch (err) {
    if (activeRunId !== runId || bargeInRunId === runId || pendingUtterance) return;
    if (runFailedRenderedForId === runId) return;
    const rawMsg = String(err || "");
    if (!/run cancelled|cancelled by user/i.test(rawMsg)) {
      const msg = window.formatUserError(err, "The run stopped unexpectedly.");
      if (isActivityEnabled()) appendActivityMsg("meta", `Stopped: ${msg}`);
      else showReply(`Stopped: ${msg}`);
    }
  } finally {
    if (activeRunId === runId) {
      setExecutionState("idle", cancelNoticeText);
    }
    const next = pendingUtterance;
    pendingUtterance = null;
    if (typeof next === "string" && next.trim()) {
      pendingInputSource = "voice";
      if (input) input.value = next;
      form.dispatchEvent(new Event("submit", { cancelable: true }));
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
  if (isActivityEnabled()) appendActivityMsg("meta", "Stopped.");
  else showReply("Stopped.");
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
let voiceTimeoutInterval = null;
let livePcmBuf = [];
let livePcmSamples = 0;
let liveSessionActive = false;
let listeningEnabled = false;
let speechActive = false;
let activeRunId = 0;
let runFailedRenderedForId = 0;
let pendingRunOverride = null;
let livePlaybackCtx = null;
let liveNextPlayTime = 0;
let liveAudioWatchdog = null;
let liveActivityBubble = null;
let bargeInRunId = 0;
let pendingUtterance = null;
let sttInFlight = false;

const VAD_NOISE_FLOOR_MIN = 0.004;
const VAD_NOISE_FLOOR_MAX = 0.06;
const VAD_NOISE_FLOOR_INIT = 0.008;
const VAD_NOISE_ALPHA = 0.08;
const VAD_MIN_SPEECH_RMS = 0.014;
const VAD_NOISE_MULTIPLIER = 2.4;
let noiseFloor = VAD_NOISE_FLOOR_INIT;

function resetVadState({ resetNoiseFloor = false } = {}) {
  speechActive = false;
  if (resetNoiseFloor) {
    noiseFloor = VAD_NOISE_FLOOR_INIT;
  }
}

function resampleTo16k(samples, srcRate) {
  if (!srcRate || srcRate === 16000) return samples;
  const ratio = srcRate / 16000;
  const outLen = Math.max(1, Math.floor(samples.length / ratio));
  const resampled = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const srcIdx = i * ratio;
    const idx0 = Math.floor(srcIdx);
    const idx1 = Math.min(idx0 + 1, samples.length - 1);
    const frac = srcIdx - idx0;
    resampled[i] = samples[idx0] * (1 - frac) + samples[idx1] * frac;
  }
  return resampled;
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
  const CHUNK = 0x8000;
  for (let i = 0; i < bytes.length; i += CHUNK) {
    bin += String.fromCharCode(...bytes.subarray(i, i + CHUNK));
  }
  return btoa(bin);
}

const voicePcmQueue = [];
let voicePcmInFlight = false;
let listenSessionGen = 0;

async function disableListening() {
  listenSessionGen += 1;
  listeningEnabled = false;
  voicePcmQueue.length = 0;
  engagementState = "standby";
  document.body.classList.toggle("listening", listeningEnabled);
  conversationState = "idle";
  invoke?.("reset_voice_engagement").catch(() => {});
  resetVadState({ resetNoiseFloor: true });
  pendingUtterance = null;
  livePcmBuf = [];
  livePcmSamples = 0;
  clearCooldownPreRoll();
  if (liveSessionActive && invoke) {
    liveSessionActive = false;
    invoke("stop_live_session").catch(() => {});
  }
  if (voiceTimeoutInterval) {
    clearInterval(voiceTimeoutInterval);
    voiceTimeoutInterval = null;
  }
  if (micProcessor?.port) {
    micProcessor.port.onmessage = null;
  }
  micProcessor?.disconnect();
  micStream?.getTracks?.().forEach(track => track.stop());
  const context = audioCtx;
  micProcessor = micStream = audioCtx = null;
  updateSubtitle();
  if (context) await context.close();
}


const NEW_CHAT_COMMANDS = new Set([
  "new chat", "start a new chat", "start new chat", "reset chat",
  "clear chat", "new conversation", "start a new conversation",
  "reset session", "clear conversation", "start on your chat",
]);

function isNewChatCommand(norm) {
  return NEW_CHAT_COMMANDS.has(norm);
}

async function dispatchVoiceTranscript(transcribedText, { wakeWordAddressed = false } = {}) {
  if (!transcribedText) return;
  if (isProbableTtsEcho(transcribedText)) return;
  const norm = transcribedText
    .toLowerCase()
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[.,!?;:]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  const commandNorm = wakeWordAddressed
    ? norm.replace(/^(?:hey\s+gliderun|hi\s+gliderun|gliderun|hey\s+glide|glide|hey\s+computer|computer)\s+/, "").trim()
    : norm;

  if (executionState === "awaiting_ask_user") {
    if (["stop", "cancel", "abort", "never mind"].includes(commandNorm)) {
      pendingUtterance = null;
      await sendAskUserReply("cancel", null);
    } else if (["resume", "i fixed it", "continue"].includes(commandNorm)) {
      await sendAskUserReply("resume", null);
    } else {
      if (input) input.value = transcribedText;
      await sendAskUserReply("reply", transcribedText);
    }
    return;
  }

  if (executionState === "awaiting_confirm") {
    if (["yes", "allow", "approve", "go ahead", "ok"].includes(commandNorm)) {
      await sendConfirmDecision("approve");
    } else if (["allow all", "always allow"].includes(commandNorm) && confirmAllowAll && !confirmAllowAll.hidden) {
      await sendConfirmDecision("approve_all");
    } else if (["no", "cancel", "stop", "deny"].includes(commandNorm)) {
      await sendConfirmDecision("deny");
    }
    return;
  }

  if (executionState === "idle") {
    if (isNewChatCommand(commandNorm)) {
      if (sessionTurns === 0) return;
      invoke?.("record_voice_trace", {
        stage: "intent",
        outcome: "self_command",
        detail: "new_chat",
        latencyMs: null,
      }).catch(() => {});
      await startNewChat();
      return;
    }
    pendingInputSource = "voice";
    if (input) input.value = transcribedText;
    form.dispatchEvent(new Event("submit", { cancelable: true }));
  }
}

async function enableListening() {
  if (!invoke || micPending || listeningEnabled) return;
  const myGen = ++listenSessionGen;
  micPending = true;
  await ensureBootId();
  document.body.classList.toggle("listening", true);
  updateSubtitle();
  try {
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        channelCount: 1,
      },
    });

    const voiceMode = localStorage.getItem("gliderun.voiceMode") || "stt";
    const isLive = voiceMode !== "stt";
    if (isLive) {
      const addressingMode = getAddressingMode();
      const systemPrompt =
        addressingMode === "smart" || addressingMode === "wake_word"
          ? "Ignore side-conversations and background chatter; respond only when directly addressed."
          : null;
      const captureSel = getCaptureSelection();
      await invoke("start_live_session", {
        provider: voiceMode,
        model: null,
        modelOverride: localStorage.getItem("gliderun.liveModelOverride")?.trim() || null,
        systemPrompt,
        speakReplies: localStorage.getItem("gliderun.speak_replies") === "1",
        sampleRateHz: 16000,
        mode: activeMode,
        useDemoBackend: false,
        monitorId: captureSel.monitorId,
        monitorIds: captureSel.monitorIds,
        windowId: captureSel.windowId,
        windowIds: captureSel.windowIds,
        allowFocusFallback: captureSel.allowFocusFallback,
      });
      liveSessionActive = true;
    }
    audioCtx = new AudioContext({ sampleRate: 16000 });
    const src = audioCtx.createMediaStreamSource(micStream);
    clearCooldownPreRoll();
    resetVadState({ resetNoiseFloor: true });
    if (invoke) {
      invoke("prewarm_voice").catch(() => {});
    }
    pendingUtterance = null;
    livePcmBuf = [];
    livePcmSamples = 0;
    const track = micStream.getAudioTracks?.()[0];
    if (track) {
      track.onended = () => {
        disableListening();
        showReply("Microphone disconnected. Check your input device and try again.");
      };
    }

    let pcm16StreamBuf = [];
    function drainVoicePcmQueue() {
      if (myGen !== listenSessionGen || !listeningEnabled) return;
      if (voicePcmInFlight || voicePcmQueue.length === 0) return;
      voicePcmInFlight = true;
      const payload = voicePcmQueue.shift();
      invoke("push_voice_pcm", payload)
        .then((actions) => {
          if (myGen !== listenSessionGen || !listeningEnabled) return;
          if (Array.isArray(actions)) {
            for (const action of actions) handleVoiceTurnAction(action);
          }
        })
        .catch(() => {})
        .finally(() => {
          voicePcmInFlight = false;
          if (myGen === listenSessionGen && listeningEnabled) {
            drainVoicePcmQueue();
          }
        });
    }
    function enqueueVoicePcm(payload) {
      if (myGen !== listenSessionGen || !listeningEnabled) return;
      if (voicePcmQueue.length >= 3) {
        // Drop oldest stale intermediate frame so latency stays bounded
        voicePcmQueue.shift();
      }
      voicePcmQueue.push(payload);
      drainVoicePcmQueue();
    }
    let pcm16StreamSamples = 0;

    const isStrictStopCommand = (text) => {
      const norm = String(text || "")
        .trim()
        .toLowerCase()
        .replace(/[.,!?;:]+/g, " ")
        .replace(/\s+/g, " ")
        .trim();
      return (
        norm === "stop" ||
        norm === "cancel" ||
        norm === "stop now" ||
        norm === "gliderun stop" ||
        norm === "hey gliderun stop"
      );
    };

    const surfaceVoiceSttError = (err) => {
      const msg = String(err || "").trim();
      if (!msg) return;
      if (/run cancelled|cancelled by user|no speech|empty audio|silence/i.test(msg)) return;
      showReply(`Voice error: ${window.formatUserError(err, "Could not transcribe audio.")}`);
    };

    const handleVoiceTurnAction = (action) => {
      if (myGen !== listenSessionGen || !listeningEnabled) return;
      if (!action || action.kind === "none") return;
      const wavBase64 = action.wav_base64 || action.wavBase64;
      if (!wavBase64) return;
      if (action.kind === "check_stop" || (action.kind === "transcribe" && action.mode === "stop_command_only")) {
        invoke("transcribe_audio_bytes", {
          wavBase64,
          voiceEngine: localStorage.getItem("gliderun.engine") || null,
          modelDir: localStorage.getItem("gliderun.voiceModelDir")?.trim() || null,
          language: localStorage.getItem("gliderun.language") || null,
          listenMode: action.mode || "stop_command_only",
          skipVad: true,
        })
          .then((res) => {
            if (myGen !== listenSessionGen || !listeningEnabled) return;
            const text = typeof res === "string" ? res : res?.text;
            if (isStrictStopCommand(text)) {
              invoke("record_voice_trace", {
                stage: "voice_command",
                outcome: "stop_matched",
                detail: String(text || "").trim().toLowerCase(),
                latencyMs: null,
              }).catch(() => {});
              invoke("stop_run").catch(() => {});
            } else if (text && String(text).trim()) {
              invoke("record_voice_trace", {
                stage: "running_guard",
                outcome: "dropped",
                detail: "non_stop_during_run",
                latencyMs: null,
              }).catch(() => {});
            }
          })
          .catch((err) => {
            if (myGen !== listenSessionGen || !listeningEnabled) return;
            const msg = String(err || "");
            if (/local whisper model is not installed|no available voice engine/i.test(msg)) return;
            surfaceVoiceSttError(err);
          });
        return;
      }
      if (action.kind === "transcribe") {
        if (sttInFlight) return;
        sttInFlight = true;
        conversationState = "transcribing";
        const effectiveListenMode = action.mode || "full";
        invoke("transcribe_audio_bytes", {
          wavBase64,
          voiceEngine: localStorage.getItem("gliderun.engine") || null,
          modelDir: localStorage.getItem("gliderun.voiceModelDir")?.trim() || null,
          language: localStorage.getItem("gliderun.language") || null,
          listenMode: effectiveListenMode,
          addressingMode: effectiveListenMode === "full" ? getAddressingMode() : null,
          skipVad: true,
        })
          .then(async (res) => {
            if (myGen !== listenSessionGen || !listeningEnabled) return;
            const text = typeof res === "string" ? res : res?.text;
            const wakeWordAddressed = Boolean(res?.wake_word_addressed);
            const cleaned = String(text || "").trim();
            if (!cleaned) return;
            await dispatchVoiceTranscript(cleaned, { wakeWordAddressed });
          })
          .catch((err) => {
            if (myGen !== listenSessionGen || !listeningEnabled) return;
            surfaceVoiceSttError(err);
          })
          .finally(() => {
            sttInFlight = false;
            conversationState = listeningEnabled ? "listening" : "idle";
            updateSubtitle();
          });
      }
    };

    if (voiceTimeoutInterval) clearInterval(voiceTimeoutInterval);
    voiceTimeoutInterval = setInterval(() => {
      if (myGen !== listenSessionGen || !listeningEnabled || !invoke || liveSessionActive) return;
      invoke("poll_voice_turn_timeout")
        .then((action) => {
          if (myGen !== listenSessionGen || !listeningEnabled) return;
          if (action) handleVoiceTurnAction(action);
        })
        .catch(() => {});
    }, 200);

    const handleAudioFrame = (samples, srcRate) => {
      if (!listeningEnabled) return;

      if (liveSessionActive) {
        const liveSamples = srcRate !== 16000 ? resampleTo16k(samples, srcRate) : samples;
        livePcmBuf.push(liveSamples);
        livePcmSamples += liveSamples.length;
        if (livePcmSamples >= 640) {
          const pcm16B64 = encodePcm16B64(livePcmBuf, livePcmSamples);
          livePcmBuf = [];
          livePcmSamples = 0;
          invoke("send_live_audio", { pcm16B64 }).catch(() => {});
        }
        return;
      }

      const activeTtsPlayback =
        Boolean(window.speechSynthesis?.speaking) ||
        Boolean(activeReplyAudio && !activeReplyAudio.paused);
      if (voiceOutputState === "cooldown" && !activeTtsPlayback) {
        const resampled = srcRate !== 16000 ? resampleTo16k(samples, srcRate) : samples;
        appendCooldownPreRoll(resampled);
        return;
      }
      if (voiceOutputState !== "silent" || activeTtsPlayback) return;

      const resampled = srcRate !== 16000 ? resampleTo16k(samples, srcRate) : samples;
      const voicePayloadBase = {
        smartTurnEnabled: localStorage.getItem("gliderun.smartTurnEnabled") !== "false",
        mode: localStorage.getItem("gliderun.mode") || activeMode || null,
        voiceEngine: localStorage.getItem("gliderun.engine") || null,
        modelDir: localStorage.getItem("gliderun.voiceModelDir")?.trim() || null,
        language: localStorage.getItem("gliderun.language") || null,
        addressingMode: getAddressingMode(),
        windowId: getCaptureSelection().windowId,
        windowIds: getCaptureSelection().windowIds,
        monitorId: getCaptureSelection().monitorId,
        monitorIds: getCaptureSelection().monitorIds,
        captureKind: getCaptureSelection().captureKind,
      };
      if (cooldownPreRollSamples > 0) {
        const chunks = [...cooldownPreRollBuf, ...pcm16StreamBuf, resampled];
        const totalSamples = cooldownPreRollSamples + pcm16StreamSamples + resampled.length;
        clearCooldownPreRoll();
        pcm16StreamBuf = [];
        pcm16StreamSamples = 0;
        enqueueVoicePcm({
          pcm16Base64: encodePcm16B64(chunks, totalSamples),
          ...voicePayloadBase,
        });
      } else {
        pcm16StreamBuf.push(resampled);
        pcm16StreamSamples += resampled.length;
        if (pcm16StreamSamples >= 640) {
          const pcm16Base64 = encodePcm16B64(pcm16StreamBuf, pcm16StreamSamples);
          pcm16StreamBuf = [];
          pcm16StreamSamples = 0;
          enqueueVoicePcm({
            pcm16Base64,
            ...voicePayloadBase,
          });
        }
      }

      // Lightweight visual waveform feedback only — Rust VoiceCapturePipeline owns VAD, Smart Turn v3 & STT dispatch.
      let sumSq = 0;
      for (let i = 0; i < samples.length; i++) {
        sumSq += samples[i] * samples[i];
      }
      const rms = Math.sqrt(sumSq / samples.length);
      const speechThreshold = Math.max(VAD_MIN_SPEECH_RMS, noiseFloor * VAD_NOISE_MULTIPLIER);
      const nowSpeech = rms > speechThreshold;
      if (!nowSpeech) {
        noiseFloor = Math.min(
          VAD_NOISE_FLOOR_MAX,
          Math.max(VAD_NOISE_FLOOR_MIN, noiseFloor * (1 - VAD_NOISE_ALPHA) + rms * VAD_NOISE_ALPHA)
        );
      }
      if (nowSpeech !== speechActive) {
        speechActive = nowSpeech;
        updateSubtitle();
      }
    };

    let workletReady = false;
    if (audioCtx.audioWorklet && typeof AudioWorkletNode === "function") {
      try {
        await audioCtx.audioWorklet.addModule("pcm-worklet.js");
        const workletNode = new AudioWorkletNode(audioCtx, "gliderun-pcm-worklet", {
          numberOfInputs: 1,
          numberOfOutputs: 1,
          outputChannelCount: [1],
        });
        workletNode.port.onmessage = (ev) => {
          if (!listeningEnabled) return;
          const data = ev.data;
          if (!data || !data.samples) return;
          handleAudioFrame(data.samples, data.sampleRate || audioCtx?.sampleRate || 16000);
        };
        micProcessor = workletNode;
        workletReady = true;
      } catch {
        workletReady = false;
      }
    }
    if (!workletReady) {
      const scriptNode = audioCtx.createScriptProcessor(512, 1, 1);
      scriptNode.onaudioprocess = (ev) => {
        if (!listeningEnabled) return;
        const samples = new Float32Array(ev.inputBuffer.getChannelData(0));
        handleAudioFrame(samples, audioCtx?.sampleRate || 16000);
      };
      micProcessor = scriptNode;
    }

    src.connect(micProcessor);
    micProcessor.connect(audioCtx.destination);
    listeningEnabled = true;
    conversationState = "listening";
  } catch (err) {
    await disableListening();
    if (!onboardingCard || onboardingCard.classList.contains("hidden")) {
      showReply(window.formatUserError(err, "Microphone off. Check microphone access in system settings and try again."));
    }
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
  const mainEl = document.querySelector("main");
  const height = collapsed
    ? 96
    : Math.min(680, Math.ceil(Math.max(mainEl.scrollHeight, mainEl.getBoundingClientRect().height)) + 26);
  const width = collapsed ? 96 : 600;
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
  if (!collapsed) input.focus();
}

collapseBtn.addEventListener("click", () => setCollapsed(true));

let orbDragStart = null;
let orbDragged = false;
let suppressOrbClick = false;

function startOrbPointerTracking(event) {
  if (event.button !== 0) return;
  if (!document.body.classList.contains("compact")) return;
  orbDragStart = { x: event.screenX, y: event.screenY };
  orbDragged = false;
  suppressOrbClick = false;
}

const compactMainEl = document.querySelector("main");
orbBtn.addEventListener("pointerdown", startOrbPointerTracking);
compactMainEl?.addEventListener("pointerdown", (event) => {
  if (event.target === orbBtn || orbBtn.contains(event.target)) return;
  startOrbPointerTracking(event);
});
orbBtn.addEventListener("dragstart", (event) => event.preventDefault());
compactMainEl?.addEventListener("dragstart", (event) => {
  if (document.body.classList.contains("compact")) event.preventDefault();
});

window.addEventListener("pointermove", (event) => {
  if (!orbDragStart || orbDragged) return;
  const dx = event.screenX - orbDragStart.x;
  const dy = event.screenY - orbDragStart.y;
  if (Math.hypot(dx, dy) > 5) {
    orbDragged = true;
    suppressOrbClick = true;
    orbDragStart = null;
    getCurrentWindow?.()?.startDragging?.().catch(() => {});
  }
});

window.addEventListener("pointerup", () => {
  if (orbDragStart && !orbDragged) {
    setCollapsed(false);
  }
  orbDragStart = null;
  orbDragged = false;
});

window.addEventListener("pointercancel", () => {
  orbDragStart = null;
  orbDragged = false;
});

orbBtn.addEventListener("click", (event) => {
  if (suppressOrbClick) {
    suppressOrbClick = false;
    event.preventDefault();
    return;
  }
  if (event.detail === 0) setCollapsed(false);
});

async function startNewChat() {
  if (running) return;
  cancelNoticeText = "";
  stopSpeaking();
  if (invoke) {
    try {
      await invoke("reset_session");
    } catch {
      // Ignore reset failure.
    }
  }
  sessionTurns = 0;
  liveActivityBubble = null;
  setAnnotationsActive(false);
  replyBar.classList.add("hidden");
  if (activityList) activityList.replaceChildren();
  syncActivityPanelVisibility();
  syncHasMessages();
  input.value = "";
  updateSubtitle("");
  resizePill();
  if (!document.body.classList.contains("compact")) {
    input.focus();
  }
}

if (newChatBtn) newChatBtn.addEventListener("click", startNewChat);
if (activityNewChatBtn) activityNewChatBtn.addEventListener("click", startNewChat);
if (sessionTurnsLabel) {
  sessionTurnsLabel.addEventListener("click", () => {
    if (executionState === "idle" && sessionTurns > 0) void startNewChat();
  });
  sessionTurnsLabel.addEventListener("keydown", (event) => {
    if ((event.key === "Enter" || event.key === " ") && executionState === "idle" && sessionTurns > 0) {
      event.preventDefault();
      void startNewChat();
    }
  });
}

replyClose.addEventListener("click", () => {
  replyBar.classList.add("hidden");
  syncHasMessages();
  resizePill();
});

window.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  if (annotationsActive && invoke) {
    setAnnotationsActive(false);
    invoke("clear_annotations").catch(() => {});
  }
  if (running && invoke) {
    activeRunId += 1;
    pendingUtterance = null;
    setRunning(false);
    if (isActivityEnabled()) appendActivityMsg("meta", "Stopped.");
    else showReply("Stopped.");
    if (liveSessionActive) {
      liveSessionActive = false;
      invoke("stop_live_session").catch(() => {});
    }
    invoke("stop_run").catch(() => {});
  } else if (listeningEnabled) {
    disableListening();
  }
});

const CAPTURE_STORAGE_KEYS = new Set([
  "gliderun.captureKind",
  "gliderun.captureLabel",
  "gliderun.captureLabels",
  "gliderun.monitorId",
  "gliderun.monitorIds",
  "gliderun.bgWindowId",
  "gliderun.bgWindowIds",
  "gliderun.bgAllowFocusFallback",
  "gliderun.allDisplaysMode",
  "gliderun.captureBootId",
  "gliderun.lastScreenCapture",
]);

let focusPruneTimer = null;
window.addEventListener("focus", () => {
  if (!invoke) return;
  clearTimeout(focusPruneTimer);
  focusPruneTimer = setTimeout(async () => {
    await ensureBootId();
    const sel = getCaptureSelection();
    if (sel.captureKind !== "windows" || sel.windowIds.length === 0) return;
    try {
      const liveWindows = await invoke("list_windows");
      if (!Array.isArray(liveWindows) || liveWindows.length === 0) return;
      const liveIds = new Set(
        liveWindows.map((w) => String(w?.window_id || "").trim().toLowerCase()).filter(Boolean)
      );
      const anyAlive = sel.windowIds.some((id) => liveIds.has(String(id).trim().toLowerCase()));
      if (!anyAlive) {
        applyAutoCaptureReset();
        await invoke("set_active_capture_scope", {
          captureKind: "auto",
          monitorId: null,
          monitorIds: [],
          targetWindowId: null,
          targetWindowIds: [],
          allowFocusFallback: false,
        }).catch(() => {});
      }
    } catch {}
  }, 250);
});

window.addEventListener("storage", (e) => {
  const key = e ? e.key : null;
  if (key === null || CAPTURE_STORAGE_KEYS.has(key)) {
    updateTargetPill();
  }
  if (key !== null && (CAPTURE_STORAGE_KEYS.has(key) || key === "gliderun_settings_tab")) {
    return;
  }
  if (key === null || key === "gliderun.mode") {
    activeMode = localStorage.getItem("gliderun.mode") || activeMode;
    if (invoke && VALID_MODES.has(activeMode)) {
      invoke("sync_tray_mode", { mode: activeMode }).catch(() => {});
    }
  }
  if (key === null || key === "gliderun.hudCaptions") {
    if (invoke) {
      invoke("set_hud_captions_enabled", { enabled: localStorage.getItem("gliderun.hudCaptions") !== "0" }).catch(() => {});
    }
  }
  const state = loadProviderState();
  activeProvider = state.providerId || activeProvider;
  modelsByProvider = state.modelsByProvider;
  activeModel = localStorage.getItem("gliderun.model") || activeModel;
  if (onboardingCard && localStorage.getItem("gliderun.onboarded") === "1") {
    onboardingCard.classList.add("hidden");
    resizePill();
  }
  updateSubtitle();
});

updateSubtitle();
initProvider();
refreshSessionTurns();
syncActivityPanelVisibility();
if (invoke) {
  invoke("set_hud_captions_enabled", { enabled: localStorage.getItem("gliderun.hudCaptions") !== "0" }).catch(() => {});
  if (VALID_MODES.has(activeMode)) {
    invoke("sync_tray_mode", { mode: activeMode }).catch(() => {});
  }
}
ensureBootId().then(() => {
  updateTargetPill();
  if (localStorage.getItem("gliderun.default_mic") === "1") enableListening();
});
function markOnboarded() {
  localStorage.setItem("gliderun.onboarded", "1");
  if (onboardingCard) onboardingCard.classList.add("hidden");
  resizePill();
}

if (onboardSettings) {
  onboardSettings.addEventListener("click", () => {
    markOnboarded();
    localStorage.setItem("gliderun_settings_tab", "connection");
    if (invoke) invoke("open_settings").catch(() => {});
  });
}

if (onboardTry) {
  onboardTry.addEventListener("click", () => {
    markOnboarded();
    if (!invoke || running) return;
    input.value = "label Hello";
    pendingRunOverride = { provider: "demo", mode: "confirm", useDemoBackend: true };
    form.dispatchEvent(new Event("submit", { cancelable: true }));
  });
}

if (onboardSkip) {
  onboardSkip.addEventListener("click", markOnboarded);
}

if (onboardingCard && localStorage.getItem("gliderun.onboarded") !== "1" && !collapsed) {
  onboardingCard.classList.remove("hidden");
  resizePill();
}
