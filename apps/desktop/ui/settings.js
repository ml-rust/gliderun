const invoke = window.__TAURI__?.core?.invoke;
const listen = window.__TAURI__?.event?.listen;
const byId = id => document.getElementById(id);
const get = key => localStorage.getItem("gliderun." + key);
const save = (key, value) => localStorage.setItem("gliderun." + key, value);
const provider = byId("provider-select");
const engine = byId("engine");
const refresh = byId("refresh");
let installingOcr = false;
let installingWhisper = false;
let installingVad = false;
let lastProviders = [];
let logsClearAllTimer = null;

function show(page, focusNav = false) {
  resetClearAllConfirm();
  const current = document.querySelector("[aria-current]");
  if (current) current.removeAttribute("aria-current");
  const navBtn = document.querySelector('nav [data-page="' + page + '"]');
  if (navBtn) navBtn.setAttribute("aria-current", "page");
  for (const panel of document.querySelectorAll("section")) panel.hidden = panel.id !== page;
  document.querySelector("main").scrollTop = 0;
  if (page === "capture") {
    void refreshCaptureTargets({ force: true });
    startCapturePolling();
  } else {
    stopCapturePolling();
  }
  if (page === "logs") void refreshLogsList();
  if (focusNav && navBtn) {
    navBtn.focus();
  } else if (!focusNav) {
    const heading = document.querySelector(`#${page} h1`);
    if (heading) {
      heading.tabIndex = -1;
      heading.focus();
    }
  }
}

for (const button of document.querySelectorAll("[data-page]")) {
  button.onclick = () => show(button.dataset.page, Boolean(button.closest("main")));
}

if (localStorage.getItem("gliderun.mode_migrated_v014") !== "1") {
  const savedMode = localStorage.getItem("gliderun.mode");
  if (!savedMode || savedMode === "dry_run") {
    localStorage.setItem("gliderun.mode", "confirm");
  }
  localStorage.setItem("gliderun.mode_migrated_v014", "1");
}

const whisperModelSelect = byId("whisper-model-select");
if (whisperModelSelect) {
  whisperModelSelect.value = get("whisperModel") || "base.en-q6";
  if (whisperModelSelect.selectedIndex < 0) whisperModelSelect.value = "base.en-q6";
  whisperModelSelect.onchange = () => save("whisperModel", whisperModelSelect.value);
}

let installingSmartTurn = false;

async function runInstallSmartTurn() {
  const btn = byId("install-smart-turn-btn");
  const statusEl = byId("smart-turn-status");
  if (installingSmartTurn || !invoke) return;
  installingSmartTurn = true;
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Downloading…";
  }
  if (statusEl) statusEl.textContent = "Downloading…";
  try {
    await invoke("install_smart_turn", {});
    installingSmartTurn = false;
    save("smartTurnEnabled", "true");
    await load();
  } catch (err) {
    installingSmartTurn = false;
    if (btn) {
      btn.disabled = false;
      btn.className = "open-settings-btn";
      btn.textContent = "Install Smart Turn v3";
    }
    if (statusEl) statusEl.textContent = window.formatUserError(err, "Could not install Smart Turn.");
  }
}

if (byId("install-smart-turn-btn")) {
  byId("install-smart-turn-btn").onclick = runInstallSmartTurn;
}

let installingTts = false;

async function refreshTtsVoices() {
  const engineEl = byId("tts-engine");
  const voiceEl = byId("tts-voice");
  const listEl = byId("tts-voice-list");
  if (!listEl) return;
  const engineId = engineEl ? engineEl.value : "system";
  if (!invoke || !engineId || engineId === "system") {
    listEl.replaceChildren();
    if (voiceEl) voiceEl.placeholder = "System default voice";
    return;
  }
  try {
    const voices = await invoke("tts_voices", { engineId });
    listEl.replaceChildren();
    if (Array.isArray(voices) && voices.length) {
      for (const v of voices) {
        const opt = document.createElement("option");
        opt.value = v.id;
        opt.textContent = v.display_name || v.id;
        listEl.append(opt);
      }
      if (voiceEl) {
        const sample = voices.slice(0, 4).map(v => v.id).join(", ");
        voiceEl.placeholder = sample + (voices.length > 4 ? "..." : "");
      }
    } else if (voiceEl) {
      voiceEl.placeholder = "Charon, Fenrir, Kore, Puck...";
    }
  } catch {
    listEl.replaceChildren();
  }
}

async function runInstallTts() {
  const btn = byId("tts-install-btn");
  const statusEl = byId("tts-status-text");
  const modelSelect = byId("tts-model-select");
  if (installingTts || !invoke) return;
  const model = modelSelect ? modelSelect.value : "kokoro-82m";
  installingTts = true;
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Downloading…";
  }
  if (statusEl) statusEl.textContent = "Downloading…";
  try {
    const status = await invoke("install_tts_models", { model });
    installingTts = false;
    updateTtsStatusUi(status);
    await load();
    await refreshTtsVoices();
  } catch (err) {
    installingTts = false;
    if (btn) {
      btn.disabled = false;
      btn.className = "open-settings-btn";
      btn.textContent = "Install Local TTS";
    }
    if (statusEl) statusEl.textContent = window.formatUserError(err, "Could not install Local TTS.");
  }
}

function updateTtsStatusUi(status) {
  const btn = byId("tts-install-btn");
  const statusEl = byId("tts-status-text");
  if (!statusEl && !btn) return;
  if (installingTts) {
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Downloading…";
    }
    return;
  }
  if (status && status.installed) {
    if (statusEl) {
      statusEl.textContent = status.detail || "Ready";
      statusEl.classList.toggle("warn", false);
    }
    if (btn) {
      btn.disabled = false;
      btn.className = "secondary-btn";
      btn.textContent = "Reinstall";
    }
  } else {
    if (statusEl) {
      statusEl.textContent = (status && status.detail) || "Missing";
      statusEl.classList.toggle("warn", true);
    }
    if (btn) {
      btn.disabled = false;
      btn.className = "open-settings-btn";
      btn.textContent = "Install Local TTS";
    }
  }
}

async function refreshTtsStatus() {
  if (!invoke) return;
  try {
    const status = await invoke("tts_status", {});
    updateTtsStatusUi(status);
  } catch {
    updateTtsStatusUi(null);
  }
}

if (byId("tts-install-btn")) {
  byId("tts-install-btn").onclick = runInstallTts;
}

async function runInstallVad(btn, statusEl) {
  if (installingVad || !invoke) return;
  installingVad = true;
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Downloading…";
  }
  if (statusEl) statusEl.textContent = "Downloading Silero VAD (1.2 MB)…";
  try {
    const path = await invoke("install_vad_model", {});
    installingVad = false;
    if (statusEl) statusEl.textContent = "Installed: " + path;
    await load();
  } catch (err) {
    installingVad = false;
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Install Silero VAD";
    }
    if (statusEl) statusEl.textContent = window.formatUserError(err, "Could not install Silero VAD.");
  }
}

async function runInstallWhisper(btn, statusEl) {
  if (installingWhisper || !invoke) return;
  const model = whisperModelSelect?.value || "base.en-q6";
  installingWhisper = true;
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Downloading…";
  }
  if (statusEl) statusEl.textContent = `Downloading ${model}…`;
  try {
    const dir = await invoke("install_whisper_models", { model });
    installingWhisper = false;
    if (statusEl) statusEl.textContent = "Installed: " + dir;
    await load();
  } catch (err) {
    installingWhisper = false;
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Install Local Whisper";
    }
    if (statusEl) statusEl.textContent = window.formatUserError(err, "Could not install Local Whisper.");
  }
}

for (const radio of document.querySelectorAll("input[type=radio]")) {
  const key = radio.name;
  radio.checked = radio.value === (get(key) || (key === "theme" ? "system" : "confirm"));
  function render() {
    if (key === "theme") syncTheme();
    else byId("current-mode").textContent = radio.parentElement.querySelector("b").textContent;
  }
  if (radio.checked) render();
  radio.onchange = () => {
    save(key, radio.value);
    render();
    if (key === "mode" && invoke) {
      invoke("sync_tray_mode", { mode: radio.value }).catch(() => {});
    }
  };
}

for (const id of ["default-mic", "speak-replies"]) {
  const box = byId(id);
  const key = id.replaceAll("-", "_");
  box.checked = get(key) === "1";
  box.onchange = () => save(key, box.checked ? "1" : "0");
}
if (!window.speechSynthesis && !invoke) {
  byId("speak-replies").disabled = true;
  byId("speak-replies").parentElement.querySelector("b").textContent = "Spoken replies unavailable on this device";
}

const hudCaptionsToggle = byId("hud-captions-toggle");
if (hudCaptionsToggle) {
  hudCaptionsToggle.checked = get("hudCaptions") !== "0";
  hudCaptionsToggle.onchange = () => {
    save("hudCaptions", hudCaptionsToggle.checked ? "1" : "0");
    if (invoke) invoke("set_hud_captions_enabled", { enabled: hudCaptionsToggle.checked }).catch(() => {});
  };
}

const showActivityPill = byId("show-activity-pill");
if (showActivityPill) {
  showActivityPill.checked = localStorage.getItem("gliderun_show_activity") === "true";
  showActivityPill.onchange = () => {
    localStorage.setItem("gliderun_show_activity", showActivityPill.checked ? "true" : "false");
  };
}

let loadedRuntimeConfig = null;
const system1EnabledEl = byId("system1-enabled");
const system1ActThresholdEl = byId("system1-act-threshold");
const system1MarginThresholdEl = byId("system1-margin-threshold");
const cdpEnabledEl = byId("cdp-enabled");
const cdpPortEl = byId("cdp-port");
const cdpMaxNodesEl = byId("cdp-max-nodes");
const privacyMaskSecureEl = byId("privacy-mask-secure");
const privacyFailClosedEl = byId("privacy-fail-closed");
const speculationPrefetchEl = byId("speculation-prefetch");
const speculationMidUtteranceEl = byId("speculation-mid-utterance");
const saveRuntimeConfigBtn = byId("save-runtime-config");
const runtimeConfigStatusEl = byId("runtime-config-status");

function applyRuntimeConfigToUi(cfg) {
  if (!cfg) return;
  loadedRuntimeConfig = cfg;
  if (cfg.execution?.speed) {
    if (actionSpeedEl) actionSpeedEl.value = cfg.execution.speed;
    save("actionSpeed", cfg.execution.speed);
  }
  if (cfg.system1) {
    if (system1EnabledEl) system1EnabledEl.checked = Boolean(cfg.system1.enabled);
    if (system1ActThresholdEl && cfg.system1.act_threshold != null) {
      system1ActThresholdEl.value = String(cfg.system1.act_threshold);
    }
    if (system1MarginThresholdEl && cfg.system1.margin_threshold != null) {
      system1MarginThresholdEl.value = String(cfg.system1.margin_threshold);
    }
  }
  if (cfg.cdp) {
    if (cdpEnabledEl) cdpEnabledEl.checked = Boolean(cfg.cdp.enabled);
    if (cdpPortEl && cfg.cdp.port != null) cdpPortEl.value = String(cfg.cdp.port);
    if (cdpMaxNodesEl && cfg.cdp.max_nodes != null) cdpMaxNodesEl.value = String(cfg.cdp.max_nodes);
  }
  if (cfg.privacy) {
    if (privacyMaskSecureEl) privacyMaskSecureEl.checked = Boolean(cfg.privacy.mask_secure_fields);
    if (privacyFailClosedEl) privacyFailClosedEl.checked = Boolean(cfg.privacy.fail_closed_remote_frames);
  }
  if (cfg.speculation) {
    if (speculationPrefetchEl) speculationPrefetchEl.checked = Boolean(cfg.speculation.prefetch_on_speech_onset);
    if (speculationMidUtteranceEl) speculationMidUtteranceEl.checked = Boolean(cfg.speculation.mid_utterance_enabled);
  }
}

async function saveRuntimeConfig() {
  if (!invoke || !loadedRuntimeConfig) return;
  const parseFiniteNumber = (el, fallback) => {
    if (!el) return fallback;
    const raw = String(el.value ?? "").trim();
    if (raw === "") return fallback;
    const n = Number(raw);
    return Number.isFinite(n) ? n : fallback;
  };
  const config = {
    ...loadedRuntimeConfig,
    system1: {
      ...loadedRuntimeConfig.system1,
      enabled: system1EnabledEl ? system1EnabledEl.checked : loadedRuntimeConfig.system1?.enabled,
      act_threshold: parseFiniteNumber(system1ActThresholdEl, loadedRuntimeConfig.system1?.act_threshold),
      margin_threshold: parseFiniteNumber(system1MarginThresholdEl, loadedRuntimeConfig.system1?.margin_threshold),
    },
    execution: {
      ...loadedRuntimeConfig.execution,
      speed: actionSpeedEl ? actionSpeedEl.value : loadedRuntimeConfig.execution?.speed,
    },
    cdp: {
      ...loadedRuntimeConfig.cdp,
      enabled: cdpEnabledEl ? cdpEnabledEl.checked : loadedRuntimeConfig.cdp?.enabled,
      port: parseFiniteNumber(cdpPortEl, loadedRuntimeConfig.cdp?.port),
      max_nodes: parseFiniteNumber(cdpMaxNodesEl, loadedRuntimeConfig.cdp?.max_nodes),
    },
    privacy: {
      ...loadedRuntimeConfig.privacy,
      mask_secure_fields: privacyMaskSecureEl ? privacyMaskSecureEl.checked : loadedRuntimeConfig.privacy?.mask_secure_fields,
      fail_closed_remote_frames: privacyFailClosedEl ? privacyFailClosedEl.checked : loadedRuntimeConfig.privacy?.fail_closed_remote_frames,
    },
    speculation: {
      ...loadedRuntimeConfig.speculation,
      prefetch_on_speech_onset: speculationPrefetchEl ? speculationPrefetchEl.checked : loadedRuntimeConfig.speculation?.prefetch_on_speech_onset,
      mid_utterance_enabled: speculationMidUtteranceEl ? speculationMidUtteranceEl.checked : loadedRuntimeConfig.speculation?.mid_utterance_enabled,
    },
  };
  if (saveRuntimeConfigBtn) saveRuntimeConfigBtn.disabled = true;
  if (runtimeConfigStatusEl) runtimeConfigStatusEl.textContent = "Saving…";
  try {
    const saved = await invoke("save_runtime_config", { config });
    applyRuntimeConfigToUi(saved || config);
    if (runtimeConfigStatusEl) runtimeConfigStatusEl.textContent = "Saved";
  } catch (err) {
    if (runtimeConfigStatusEl) runtimeConfigStatusEl.textContent = window.formatUserError(err, "Could not save runtime config.");
  } finally {
    if (saveRuntimeConfigBtn) saveRuntimeConfigBtn.disabled = false;
  }
}

const actionSpeedEl = byId("action-speed");
if (actionSpeedEl) {
  actionSpeedEl.value = get("actionSpeed") || "balanced";
  actionSpeedEl.onchange = () => {
    save("actionSpeed", actionSpeedEl.value);
    if (invoke && loadedRuntimeConfig) saveRuntimeConfig();
  };
}

if (invoke) {
  invoke("get_runtime_config").then(applyRuntimeConfigToUi).catch((err) => {
    if (runtimeConfigStatusEl) runtimeConfigStatusEl.textContent = window.formatUserError(err, "Could not load runtime config.");
  });
}
if (privacyMaskSecureEl) {
  privacyMaskSecureEl.onchange = () => {
    if (invoke && loadedRuntimeConfig) saveRuntimeConfig();
  };
}
if (privacyFailClosedEl) {
  privacyFailClosedEl.onchange = () => {
    if (invoke && loadedRuntimeConfig) saveRuntimeConfig();
  };
}
if (saveRuntimeConfigBtn) {
  saveRuntimeConfigBtn.onclick = saveRuntimeConfig;
}

const captureSectionEl = byId("capture");
const capturePreviewImgEl = byId("capture-preview-img");
const capturePreviewPlaceholderEl = byId("capture-preview-placeholder");
const captureActiveLabelEl = byId("capture-active-label");
const captureRefreshBtn = byId("capture-refresh-btn");
const captureMonitorsGridEl = byId("capture-monitors-grid");
const captureWindowsGridEl = byId("capture-windows-grid");
const captureWindowSearchEl = byId("capture-window-search");
const bgAllowFocusFallbackEl = byId("bg-allow-focus-fallback");

if (bgAllowFocusFallbackEl) {
  bgAllowFocusFallbackEl.checked = get("bgAllowFocusFallback") === "true";
  bgAllowFocusFallbackEl.onchange = () => {
    save("bgAllowFocusFallback", bgAllowFocusFallbackEl.checked ? "true" : "false");
  };
}

let captureMonitors = [];
let captureWindows = [];
let lastCaptureSignature = "";
let capturePollTimer = null;
let captureThumbObserver = null;
let capturePreviewSeq = 0;
const captureThumbCache = new Map();
const captureThumbInFlight = new Map();
const captureThumbGen = new Map();
let capturePrevWindowKeys = new Map();

function readCaptureState() {
  const rawKind = get("captureKind");
  const legacyWinId = get("bgWindowId") || "";
  const kind = rawKind === "all" || rawKind === "monitor" || rawKind === "window" || rawKind === "auto"
    ? rawKind
    : (legacyWinId ? "window" : "auto");
  const monitorId = kind === "monitor" ? (get("monitorId") || "") : "";
  const bgWindowId = kind === "window" ? legacyWinId : "";
  const defaultLabel = kind === "all" ? "All Displays" : (kind === "auto" ? "Auto" : (monitorId || bgWindowId || "Auto"));
  const label = get("captureLabel") || defaultLabel;
  return { kind, monitorId, bgWindowId, label };
}

function captureTargetKey(kind, id) {
  return `${kind}:${id == null ? "" : String(id)}`;
}

function captureActiveId(state) {
  if (state.kind === "monitor") return state.monitorId || null;
  if (state.kind === "window") return state.bgWindowId || null;
  return null;
}

function isCaptureTabActive() {
  return Boolean(captureSectionEl && !captureSectionEl.hidden);
}

function canPollCapture() {
  return isCaptureTabActive() && document.visibilityState === "visible" && document.hasFocus();
}

function stopCapturePolling() {
  if (capturePollTimer !== null) {
    clearInterval(capturePollTimer);
    capturePollTimer = null;
  }
  disconnectThumbObserver();
}

function startCapturePolling() {
  stopCapturePolling();
  if (!invoke || !canPollCapture()) return;
  capturePollTimer = setInterval(() => {
    if (!canPollCapture()) {
      stopCapturePolling();
      return;
    }
    void refreshCaptureTargets({ force: false });
  }, 2500);
}

function windowRowKey(w) {
  return `${w.window_id ?? ""}|${w.title ?? ""}|${w.width ?? 0}|${w.height ?? 0}|${Boolean(w.has_bounds)}`;
}

function buildCaptureSignature(monitors, windows) {
  const mSig = monitors
    .map((m) => `${m.id ?? ""}|${m.name ?? ""}|${m.width ?? 0}|${m.height ?? 0}|${Boolean(m.is_primary)}`)
    .join("\n");
  const wSig = windows.map(windowRowKey).join("\n");
  return `${mSig}--${wSig}`;
}

function applyPreviewResult(imgEl, placeholderEl, res, fallbackText = "Preview unavailable") {
  if (!imgEl || !placeholderEl) return;
  if (res && typeof res.data_url === "string" && res.data_url.length > 0) {
    imgEl.src = res.data_url;
    imgEl.hidden = false;
    placeholderEl.hidden = true;
  } else {
    imgEl.removeAttribute("src");
    imgEl.hidden = true;
    placeholderEl.hidden = false;
    placeholderEl.textContent = (res && res.hidden_reason) ? String(res.hidden_reason) : fallbackText;
  }
}

async function fetchCapturePreview(kind, id, { force = false } = {}) {
  if (!invoke) return null;
  const key = captureTargetKey(kind, id);
  if (!force && captureThumbCache.has(key)) {
    return captureThumbCache.get(key);
  }
  if (!force && captureThumbInFlight.has(key)) {
    return captureThumbInFlight.get(key);
  }
  const gen = (captureThumbGen.get(key) || 0) + 1;
  captureThumbGen.set(key, gen);
  const req = invoke("capture_target_preview", {
    kind,
    id: id == null || id === "" ? null : String(id),
  })
    .then((res) => {
      if (captureThumbGen.get(key) === gen) {
        captureThumbCache.set(key, res || null);
      }
      return res || null;
    })
    .catch(() => null)
    .finally(() => {
      if (captureThumbGen.get(key) === gen) {
        captureThumbInFlight.delete(key);
      }
    });
  captureThumbInFlight.set(key, req);
  return req;
}

async function refreshActivePreview({ force = false } = {}) {
  const state = readCaptureState();
  if (captureActiveLabelEl) captureActiveLabelEl.textContent = state.label;
  if (!invoke || !capturePreviewImgEl || !capturePreviewPlaceholderEl) return;
  const seq = ++capturePreviewSeq;
  const res = await fetchCapturePreview(state.kind, captureActiveId(state), { force });
  if (seq !== capturePreviewSeq) return;
  applyPreviewResult(capturePreviewImgEl, capturePreviewPlaceholderEl, res, "No preview available");
}

function updateActiveCardHighlight() {
  const state = readCaptureState();
  const activeId = captureActiveId(state);
  const cards = document.querySelectorAll("#capture .capture-card");
  for (const card of cards) {
    const cKind = card.dataset.captureKind || "";
    const cId = card.dataset.captureId || "";
    const isMatch = cKind === state.kind && (cKind === "all" || cKind === "auto" || cId === (activeId || ""));
    card.classList.toggle("active", isMatch);
    card.setAttribute("aria-pressed", String(isMatch));
  }
}

function setCaptureSelection(kind, id, label) {
  save("captureKind", kind);
  save("monitorId", kind === "monitor" ? String(id || "") : "");
  save("bgWindowId", kind === "window" ? String(id || "") : "");
  save("captureLabel", label);
  updateActiveCardHighlight();
  void refreshActivePreview({ force: true });
}

function disconnectThumbObserver() {
  if (captureThumbObserver) {
    captureThumbObserver.disconnect();
    captureThumbObserver = null;
  }
}

function ensureThumbObserver() {
  if (captureThumbObserver) return captureThumbObserver;
  if (typeof IntersectionObserver !== "function") return null;
  captureThumbObserver = new IntersectionObserver((entries, observer) => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      const card = entry.target;
      observer.unobserve(card);
      const kind = card.dataset.captureKind || "";
      const id = card.dataset.captureId || null;
      const imgEl = card.querySelector("img");
      const placeholderEl = card.querySelector(".capture-thumb-placeholder");
      if (!kind || !imgEl || !placeholderEl) continue;
      void fetchCapturePreview(kind, id).then((res) => {
        if (!card.isConnected) return;
        applyPreviewResult(imgEl, placeholderEl, res, "No preview");
      });
    }
  }, { root: document.querySelector("main"), rootMargin: "120px" });
  return captureThumbObserver;
}

function createCaptureCard({ kind, id, title, subtitle, badge }) {
  const state = readCaptureState();
  const activeId = captureActiveId(state);
  const isMatch = kind === state.kind && (kind === "all" || kind === "auto" || String(id || "") === (activeId || ""));

  const card = document.createElement("button");
  card.type = "button";
  card.className = isMatch ? "capture-card active" : "capture-card";
  card.dataset.captureKind = kind;
  card.dataset.captureId = id == null ? "" : String(id);
  card.setAttribute("aria-pressed", String(isMatch));

  const thumb = document.createElement("div");
  thumb.className = "capture-thumb";
  const img = document.createElement("img");
  img.alt = "";
  img.hidden = true;
  const placeholder = document.createElement("div");
  placeholder.className = "capture-thumb-placeholder";
  placeholder.textContent = "Loading…";
  thumb.appendChild(img);
  thumb.appendChild(placeholder);
  card.appendChild(thumb);

  const head = document.createElement("div");
  head.className = "capture-card-head";
  const titleEl = document.createElement("span");
  titleEl.className = "capture-card-title";
  titleEl.textContent = title;
  head.appendChild(titleEl);
  if (badge) {
    const badgeEl = document.createElement("span");
    badgeEl.className = "capture-badge";
    badgeEl.textContent = badge;
    head.appendChild(badgeEl);
  }
  card.appendChild(head);

  if (subtitle) {
    const subEl = document.createElement("div");
    subEl.className = "capture-card-sub";
    subEl.textContent = subtitle;
    card.appendChild(subEl);
  }

  card.onclick = () => {
    setCaptureSelection(kind, id, title);
  };

  const cached = captureThumbCache.get(captureTargetKey(kind, id));
  if (cached) {
    applyPreviewResult(img, placeholder, cached, "No preview");
  } else if (invoke) {
    const obs = ensureThumbObserver();
    if (obs) {
      obs.observe(card);
    } else {
      void fetchCapturePreview(kind, id).then((res) => {
        if (!card.isConnected) return;
        applyPreviewResult(img, placeholder, res, "No preview");
      });
    }
  } else {
    placeholder.textContent = "No preview";
  }

  return card;
}

function renderCaptureMonitorsGrid() {
  if (!captureMonitorsGridEl) return;
  const frag = document.createDocumentFragment();
  frag.appendChild(createCaptureCard({
    kind: "all",
    id: null,
    title: "All Displays",
    subtitle: "Capture entire virtual desktop",
    badge: null,
  }));
  frag.appendChild(createCaptureCard({
    kind: "auto",
    id: null,
    title: "Auto (Active Display)",
    subtitle: "Follow the display with focus",
    badge: "Default",
  }));
  for (let i = 0; i < captureMonitors.length; i += 1) {
    const m = captureMonitors[i];
    if (!m || m.id == null) continue;
    const name = (m.name || "").trim() || `Display ${i + 1}`;
    const dims = (m.width && m.height) ? `${m.width}×${m.height}` : "";
    const scale = m.scale_factor ? ` · ${m.scale_factor}×` : "";
    frag.appendChild(createCaptureCard({
      kind: "monitor",
      id: String(m.id),
      title: name,
      subtitle: dims ? `${dims}${scale}` : "Monitor",
      badge: m.is_primary ? "Primary" : null,
    }));
  }
  captureMonitorsGridEl.replaceChildren(frag);
}

function renderCaptureWindowsGrid() {
  if (!captureWindowsGridEl) return;
  const query = (captureWindowSearchEl?.value || "").trim().toLowerCase();
  const filtered = query
    ? captureWindows.filter((w) => {
      const hay = `${w.app_name || ""} ${w.title || ""} ${w.subtitle || ""}`.toLowerCase();
      return hay.includes(query);
    })
    : captureWindows;

  const frag = document.createDocumentFragment();
  if (filtered.length === 0) {
    const empty = document.createElement("div");
    empty.className = "capture-thumb-placeholder";
    empty.textContent = query ? "No matching windows." : "No capturable windows found.";
    frag.appendChild(empty);
  } else {
    for (const w of filtered) {
      if (!w || w.window_id == null) continue;
      const app = (w.app_name || "").trim();
      const title = (w.title || "").trim();
      const cardTitle = app || title || String(w.window_id);
      const subParts = [];
      if (w.subtitle) subParts.push(String(w.subtitle));
      else if (app && title) subParts.push(title);
      if (w.width && w.height) subParts.push(`${w.width}×${w.height}`);
      frag.appendChild(createCaptureCard({
        kind: "window",
        id: String(w.window_id),
        title: cardTitle,
        subtitle: subParts.join(" · ") || "Window",
        badge: w.has_bounds === false ? "Hidden" : null,
      }));
    }
  }
  captureWindowsGridEl.replaceChildren(frag);
}

async function refreshCaptureTargets({ force = false } = {}) {
  if (!invoke) return;
  const state = readCaptureState();
  if (captureActiveLabelEl) captureActiveLabelEl.textContent = state.label;
  try {
    const res = await invoke("list_capture_targets");
    const nextMonitors = Array.isArray(res?.monitors) ? res.monitors : [];
    const nextWindows = Array.isArray(res?.windows) ? res.windows : [];
    const sig = buildCaptureSignature(nextMonitors, nextWindows);

    if (!force && sig === lastCaptureSignature) {
      return;
    }

    const nextWinKeys = new Map();
    for (const w of nextWindows) {
      if (!w || w.window_id == null) continue;
      const wid = String(w.window_id);
      const rKey = windowRowKey(w);
      nextWinKeys.set(wid, rKey);
      if (force || capturePrevWindowKeys.get(wid) !== rKey) {
        captureThumbCache.delete(captureTargetKey("window", wid));
      }
    }
    if (force) {
      captureThumbCache.clear();
    }
    capturePrevWindowKeys = nextWinKeys;
    captureMonitors = nextMonitors;
    captureWindows = nextWindows;
    lastCaptureSignature = sig;

    disconnectThumbObserver();
    renderCaptureMonitorsGrid();
    renderCaptureWindowsGrid();
    void refreshActivePreview({ force });
  } catch {
    // Keep existing capture UI on error
  }
}

if (captureActiveLabelEl) {
  captureActiveLabelEl.textContent = readCaptureState().label;
}
if (captureWindowSearchEl) {
  captureWindowSearchEl.addEventListener("input", () => {
    if (captureThumbObserver && captureWindowsGridEl) {
      for (const card of captureWindowsGridEl.querySelectorAll(".capture-card")) {
        captureThumbObserver.unobserve(card);
      }
    }
    renderCaptureWindowsGrid();
  });
}
if (captureRefreshBtn) {
  captureRefreshBtn.onclick = () => {
    captureThumbCache.clear();
    void refreshCaptureTargets({ force: true });
  };
}
window.addEventListener("focus", () => {
  if (isCaptureTabActive()) {
    void refreshCaptureTargets({ force: false });
    startCapturePolling();
  }
});
window.addEventListener("blur", () => {
  stopCapturePolling();
});
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && isCaptureTabActive() && document.hasFocus()) {
    void refreshCaptureTargets({ force: false });
    startCapturePolling();
  } else {
    stopCapturePolling();
  }
});

const trustPresetEl = byId("trust-preset");
const trustHostsEl = byId("trust-hosts");
const saveTrustPolicyBtn = byId("save-trust-policy");
const trustPolicyStatusEl = byId("trust-policy-status");
if (invoke && trustPresetEl && trustHostsEl) {
  invoke("get_trust_policy").then((policy) => {
    if (!policy) return;
    if (policy.preset) trustPresetEl.value = policy.preset;
    if (Array.isArray(policy.trusted_hosts)) {
      trustHostsEl.value = policy.trusted_hosts.join(", ");
    }
  }).catch(() => {});
}
if (saveTrustPolicyBtn) {
  saveTrustPolicyBtn.onclick = async () => {
    if (!invoke) return;
    const preset = trustPresetEl?.value || "balanced";
    const trusted_hosts = (trustHostsEl?.value || "")
      .split(/[\n,]+/)
      .map((s) => s.trim())
      .filter(Boolean);
    saveTrustPolicyBtn.disabled = true;
    if (trustPolicyStatusEl) trustPolicyStatusEl.textContent = "Saving…";
    try {
      const saved = await invoke("save_trust_policy", { preset, trustedHosts: trusted_hosts });
      const normalized = saved?.trusted_hosts || [];
      if (trustHostsEl) trustHostsEl.value = normalized.join(", ");
      if (trustPolicyStatusEl) {
        trustPolicyStatusEl.textContent = normalized.length < trusted_hosts.length
          ? "Saved (invalid hosts skipped)"
          : "Saved";
      }
    } catch (err) {
      if (trustPolicyStatusEl) trustPolicyStatusEl.textContent = window.formatUserError(err, "Could not save trust policy.");
    } finally {
      saveTrustPolicyBtn.disabled = false;
    }
  };
}

const ttsEngine = byId("tts-engine");
const ttsVoice = byId("tts-voice");
const ttsStyle = byId("tts-style");
function syncTtsVoiceFields() {
  const isSystem = !ttsEngine || ttsEngine.value === "system";
  if (ttsVoice) ttsVoice.disabled = isSystem;
  if (ttsStyle) ttsStyle.disabled = isSystem;
}
if (ttsEngine) {
  ttsEngine.value = get("ttsEngine") || "system";
  ttsEngine.onchange = () => {
    save("ttsEngine", ttsEngine.value);
    syncTtsVoiceFields();
    refreshTtsVoices();
  };
}
if (ttsVoice) {
  ttsVoice.value = get("ttsVoice") || "";
  ttsVoice.oninput = () => save("ttsVoice", ttsVoice.value);
}
if (ttsStyle) {
  ttsStyle.value = get("ttsStyle") || "";
  ttsStyle.oninput = () => save("ttsStyle", ttsStyle.value);
}
syncTtsVoiceFields();

const ttsSpeed = byId("tts-speed");
if (ttsSpeed) {
  ttsSpeed.value = get("ttsSpeed") || "1.0";
  ttsSpeed.onchange = () => {
    const parsed = parseFloat(ttsSpeed.value);
    const clamped = Number.isFinite(parsed) ? Math.min(2.0, Math.max(0.5, parsed)) : 1.0;
    ttsSpeed.value = String(clamped);
    save("ttsSpeed", ttsSpeed.value);
  };
}

function loadProviderState() {
  let rawProvider = (localStorage.getItem("gliderun.provider") || "").trim();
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
    save("provider", rawProvider);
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

  return { providerId: rawProvider || "", modelsByProvider: map };
}

function saveModelsByProvider(map) {
  localStorage.setItem("gliderun.modelsByProvider", JSON.stringify(map));
}

function syncModelOverrideInput() {
  if (!modelOverride) return;
  const { modelsByProvider } = loadProviderState();
  const pid = provider.value || get("provider") || "";
  modelOverride.value = (pid && modelsByProvider[pid]) || "";
}

const modelOverride = byId("model-override");
if (modelOverride) {
  syncModelOverrideInput();
  modelOverride.oninput = () => {
    const pid = provider.value;
    if (!pid) return;
    const { modelsByProvider } = loadProviderState();
    const val = modelOverride.value.trim();
    if (val) modelsByProvider[pid] = val;
    else delete modelsByProvider[pid];
    saveModelsByProvider(modelsByProvider);
  };
}

const voiceModelDir = byId("voice-model-dir");
if (voiceModelDir) {
  voiceModelDir.value = get("voiceModelDir") || "";
  voiceModelDir.oninput = () => save("voiceModelDir", voiceModelDir.value);
}

const voiceLanguage = byId("voice-language");
if (voiceLanguage) {
  voiceLanguage.value = get("language") || "";
  voiceLanguage.oninput = () => save("language", voiceLanguage.value.trim());
  voiceLanguage.onchange = () => save("language", voiceLanguage.value.trim());
}

const voiceMode = byId("voice-mode");
if (voiceMode) {
  voiceMode.value = get("voiceMode") || "stt";
  voiceMode.onchange = () => {
    save("voiceMode", voiceMode.value);
    const liveModelGroup = byId("live-model-group");
    if (liveModelGroup) liveModelGroup.hidden = voiceMode.value === "stt";
  };
}

const liveModelGroup = byId("live-model-group");
if (liveModelGroup && voiceMode) {
  liveModelGroup.hidden = voiceMode.value === "stt";
}
const liveModelOverride = byId("live-model-override");
if (liveModelOverride) {
  liveModelOverride.value = get("liveModelOverride") || "";
  liveModelOverride.oninput = () => save("liveModelOverride", liveModelOverride.value);
}
const addressingMode = byId("addressing-mode");
if (addressingMode) {
  addressingMode.value = get("addressingMode") || "always";
  addressingMode.onchange = () => save("addressingMode", addressingMode.value);
}

function row(title, detail, status, ok) {
  const container = document.createElement("div");
  const text = document.createElement("div");
  const name = document.createElement("b");
  const description = document.createElement("small");
  const badge = document.createElement("em");
  name.textContent = title;
  description.textContent = detail;
  badge.textContent = status;
  badge.classList.toggle("warn", !ok);
  text.append(name, description);
  container.append(text, badge);
  return container;
}

function showProvider() {
  const option = provider.selectedOptions[0];
  byId("current-provider").textContent = option?.value || "Unavailable";
  byId("model").textContent = option ? "Default model · " + option.dataset.model : "No providers available";
}
const providerDefaults = {
  codex: { kind: "cli", api: "codex", endpoint: "", model: "default", keyEnv: "" },
  ollama: { kind: "local", api: "openai_compatible", endpoint: "http://127.0.0.1:11434/v1/chat/completions", model: "qwen2.5vl", keyEnv: "" },
  blazr: { kind: "local", api: "openai_compatible", endpoint: "http://127.0.0.1:8080/v1/chat/completions", model: "default", keyEnv: "" },
  openai: { kind: "cloud", api: "openai_compatible", endpoint: "https://api.openai.com/v1/chat/completions", model: "gpt-5-mini", keyEnv: "OPENAI_API_KEY" },
  openrouter: { kind: "cloud", api: "openai_compatible", endpoint: "https://openrouter.ai/api/v1/chat/completions", model: "openai/gpt-5-mini", keyEnv: "OPENROUTER_API_KEY" },
  gemini: { kind: "cloud", api: "gemini", endpoint: "https://generativelanguage.googleapis.com/v1beta/models", model: "gemini-4-hydrogen", keyEnv: "GEMINI_API_KEY" },
  anthropic: { kind: "cloud", api: "anthropic", endpoint: "https://api.anthropic.com/v1/messages", model: "claude-sonnet-4-5", keyEnv: "ANTHROPIC_API_KEY" },
};

provider.onchange = () => {
  save("model", provider.selectedOptions[0].dataset.model);
  save("provider", provider.value);
  const suggestions = byId("model-suggestions");
  if (suggestions) suggestions.replaceChildren();
  const fetchStatus = byId("model-fetch-status");
  if (fetchStatus) fetchStatus.textContent = "";
  const testStatus = byId("test-status");
  if (testStatus) testStatus.textContent = "";
  syncModelOverrideInput();
  showProvider();
};
engine.onchange = () => save("engine", engine.value);

async function load() {
  refresh.disabled = true;
  const recheckBtn = byId("setup-recheck");
  if (recheckBtn) {
    recheckBtn.disabled = true;
    recheckBtn.textContent = "Checking…";
  }
  byId("report").textContent = "Checking this device…";
  const summaryStart = byId("setup-summary");
  if (summaryStart) summaryStart.textContent = "Checking your desktop setup…";
  const quickStart = byId("setup-quick-status");
  if (quickStart) quickStart.textContent = "Checking…";
  try {
    if (!invoke) throw Error("Open Settings in the desktop app.");
    const [report, voiceList, liveList, providersCfg, smartTurnStatus] = await Promise.all([
      invoke("doctor"),
      invoke("voice_engines"),
      invoke("live_providers"),
      invoke("get_providers_config").catch(() => null),
      invoke("smart_turn_status", {}).catch(() => null),
    ]);
    const { providers, checks } = report;
    lastProviders = Array.isArray(providers) ? providers : [];
    const engines = Array.isArray(voiceList) ? voiceList : report.voice_engines;
    const { providerId: savedProviderId } = loadProviderState();
    provider.replaceChildren();
    for (const item of providers) {
      const option = new Option(item.id, item.id);
      option.dataset.model = item.default_model;
      option.disabled = !item.available;
      provider.add(option);
    }
    const choice = (savedProviderId ? providers.find(p => p.id === savedProviderId && p.available) : null)
      || providers.find(p => p.id !== "demo" && p.available)
      || providers.find(p => p.id === "demo" && p.available)
      || providers.find(p => p.available)
      || providers[0];
    provider.value = choice?.id || "";
    if (choice && choice.id !== savedProviderId) {
      save("provider", choice.id);
      save("model", choice.default_model || "");
    }
    syncModelOverrideInput();
    showProvider();

    const displayProviders = providers.map(p => ({ ...p, disabled: false }));
    const disabledIds = Array.isArray(providersCfg?.disabled_providers) ? providersCfg.disabled_providers : [];
    for (const disabledId of disabledIds) {
      if (displayProviders.some(p => p.id.toLowerCase() === disabledId.toLowerCase())) continue;
      const customEntry = providersCfg?.providers?.[disabledId];
      const defaults = providerDefaults[disabledId];
      const api = customEntry?.api || defaults?.api || "openai_compatible";
      displayProviders.push({
        id: disabledId,
        aliases: [],
        default_model: customEntry?.default_model || defaults?.model || "default",
        kind: api === "codex" ? "cli" : (defaults?.kind || "cloud"),
        available: false,
        disabled: true,
        source: "Disabled in providers.toml",
      });
    }

    byId("providers").replaceChildren(...displayProviders.map(p => {
      const detail = p.source ? `${p.source} · ${p.default_model}` : p.default_model;
      const badgeLabel = p.disabled ? "Disabled" : (p.available ? "Ready" : "Unavailable");
      const r = row(p.id, detail, badgeLabel, p.available);
      r.classList.add("provider-item");
      const badge = r.querySelector("em");
      const right = document.createElement("div");
      right.className = "provider-row-right";
      if (badge) {
        badge.remove();
        right.append(badge);
      }
      if (p.id !== "demo") {
        const cfgBtn = document.createElement("button");
        cfgBtn.type = "button";
        cfgBtn.className = "configure-btn";
        cfgBtn.textContent = "Configure";
        cfgBtn.onclick = (ev) => {
          ev.stopPropagation();
          openProviderModal(p);
        };
        right.append(cfgBtn);
        r.onclick = () => openProviderModal(p);
      }
      r.append(right);
      return r;
    }));
    engine.replaceChildren(new Option("Automatic", ""));
    for (const item of engines) {
      if (item.available) engine.add(new Option(item.id, item.id));
    }
    engine.value = get("engine") || "";
    if (engine.selectedIndex < 0) {
      engine.selectedIndex = 0;
      save("engine", "");
    }
    if (ttsEngine) {
      ttsEngine.replaceChildren(new Option("Browser / OS Speech", "system"));
      for (const e of engines) {
        if (e.supports_tts === true) {
          const label = e.available ? e.id : `${e.id} (unavailable)`;
          const opt = new Option(label, e.id);
          opt.disabled = !e.available;
          ttsEngine.add(opt);
        }
      }
      ttsEngine.value = get("ttsEngine") || "system";
      if (ttsEngine.selectedIndex < 0) {
        ttsEngine.value = "system";
        save("ttsEngine", "system");
      }
      syncTtsVoiceFields();
    }
    if (voiceMode && Array.isArray(liveList)) {
      voiceMode.replaceChildren(new Option("Turn-based STT (local Whisper / Gemini)", "stt"));
      for (const lp of liveList) {
        const label = lp.available
          ? `Realtime Live — ${lp.id}`
          : `Realtime Live — ${lp.id} (unavailable)`;
        const opt = new Option(label, lp.id);
        opt.disabled = !lp.available;
        voiceMode.add(opt);
      }
      voiceMode.value = get("voiceMode") || "stt";
      if (voiceMode.selectedIndex < 0) {
        voiceMode.value = "stt";
        save("voiceMode", "stt");
      }
      const liveGroup = byId("live-model-group");
      if (liveGroup) liveGroup.hidden = voiceMode.value === "stt";
    }
    byId("engines").replaceChildren(...engines.map(e => {
      const r = row(e.id, e.detail, e.available ? "Ready" : "Unavailable", e.available);
      const isBuiltinLocal = e.id === "axp-voice" || e.id === "axp-tts" || e.id.toLowerCase().includes("whisper");
      if (!isBuiltinLocal) {
        r.classList.add("provider-item");
        r.title = "Click to edit in Voice Endpoint form";
        r.onclick = () => {
          const idInput = byId("vcfg-id");
          const endpointInput = byId("vcfg-endpoint");
          if (idInput) idInput.value = e.id;
          if (endpointInput) {
            const urlMatch = e.detail?.match(/https?:\/\/[^\s)]+/);
            endpointInput.value = urlMatch ? urlMatch[0] : "";
          }
          byId("voice-provider-form")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
          (endpointInput && !endpointInput.value ? endpointInput : idInput)?.focus();
        };
      }
      return r;
    }));
    byId("checks").replaceChildren(...checks.map(c => {
      const statusLabel = c.status === "ok" ? "Ready" : c.status === "warn" ? "Review" : "Error";
      const r = row(c.name, c.detail, statusLabel, c.status === "ok");
      if (c.status !== "ok" && c.settings_uri) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "open-settings-btn";
        btn.textContent = "Open Settings";
        btn.onclick = () => invoke("open_permission_settings", { uri: c.settings_uri });
        r.append(btn);
      } else if (c.name.toLowerCase().includes("ocr") && c.status !== "ok") {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "open-settings-btn";
        btn.disabled = installingOcr;
        btn.textContent = installingOcr ? "Downloading…" : "Install Local OCR (6.2 MB)";
        btn.onclick = async () => {
          if (installingOcr) return;
          installingOcr = true;
          btn.disabled = true;
          btn.textContent = "Downloading…";
          try {
            await invoke("install_ocr_models");
            installingOcr = false;
            await load();
          } catch (err) {
            installingOcr = false;
            btn.disabled = false;
            btn.textContent = "Install Local OCR (6.2 MB)";
            const small = r.querySelector("small");
            if (small) small.textContent = window.formatUserError(err, "Could not install Local OCR.");
          }
        };
        r.append(btn);
      }
      return r;
    }));
    const requiredChecks = checks.filter(c => {
      const lower = c.name.toLowerCase();
      return !lower.includes("ocr") && !lower.includes("whisper") && !lower.includes("vad") && !lower.includes("smart turn") && !lower.includes("tts");
    });
    const issues = requiredChecks.filter(c => c.status !== "ok").length;
    byId("health").textContent = issues ? issues + " to review" : "All clear";
    byId("report").textContent = report.host_os === report.backend
      ? report.host_os
      : `${report.host_os} · ${report.backend}`;

    const permChecks = checks.filter(c => {
      const lower = c.name.toLowerCase();
      return !lower.includes("ocr") && !lower.includes("whisper") && !lower.includes("vad") && !lower.includes("smart turn") && !lower.includes("tts");
    });
    const missingPerms = permChecks.filter(c => c.status !== "ok").length;
    const permOk = missingPerms === 0;

    const readyProvider = providers.find(p => p.id !== "demo" && p.available === true);
    const providerOk = Boolean(readyProvider);

    const ocrCheck = checks.find(c => c.name.toLowerCase().includes("ocr"));
    const ocrOk = ocrCheck?.status === "ok";

    const whisperCheck = checks.find(c => c.name.toLowerCase().includes("whisper"));
    const whisperVoice = engines.find(e => e.id === "axp-voice");
    const whisperOk = whisperCheck?.status === "ok" || whisperVoice?.available === true;
    const vadCheck = checks.find(c => c.name === "Local Silero VAD");
    const vadOk = vadCheck?.status === "ok" && Boolean(vadCheck?.detail?.startsWith("ready"));

    const setupItems = [];

    const permRow = row(
      "System Permissions",
      permOk ? "All required OS permissions granted" : `${missingPerms} permission${missingPerms === 1 ? "" : "s"} missing`,
      permOk ? "Ready" : "Action needed",
      permOk
    );
    if (!permOk) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "open-settings-btn";
      btn.textContent = "Open Permissions →";
      btn.onclick = () => show("access");
      permRow.append(btn);
    }
    setupItems.push(permRow);

    const provRow = row(
      "AI Provider",
      providerOk ? `Ready (${readyProvider.id})` : "Recommended — connect an AI provider",
      providerOk ? "Ready" : "Recommended",
      providerOk
    );
    if (!providerOk) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "open-settings-btn";
      btn.textContent = "Connect Provider →";
      btn.onclick = () => show("connection");
      provRow.append(btn);
    }
    setupItems.push(provRow);

    const ocrRow = row(
      "Local OCR",
      ocrOk ? "Local OCR models installed" : "Optional — offline screen text recognition (6.2 MB)",
      ocrOk ? "Ready" : "Optional",
      true
    );
    if (!ocrOk) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "open-settings-btn";
      btn.disabled = installingOcr;
      btn.textContent = installingOcr ? "Downloading…" : "Install OCR";
      btn.onclick = async () => {
        if (installingOcr) return;
        installingOcr = true;
        btn.disabled = true;
        btn.textContent = "Downloading…";
        try {
          await invoke("install_ocr_models");
          installingOcr = false;
          await load();
        } catch (err) {
          installingOcr = false;
          btn.disabled = false;
          btn.textContent = "Install OCR";
          const small = ocrRow.querySelector("small");
          if (small) small.textContent = window.formatUserError(err, "Could not install OCR.");
        }
      };
      ocrRow.append(btn);
    }
    setupItems.push(ocrRow);

    const whisperRow = row(
      "Local Offline Whisper",
      whisperOk ? "Local Whisper voice model ready" : "Optional — offline speech-to-text transcription",
      whisperOk ? "Ready" : "Optional",
      true
    );
    if (!whisperOk) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "open-settings-btn";
      btn.disabled = installingWhisper;
      btn.textContent = installingWhisper ? "Downloading…" : "Install Whisper";
      btn.onclick = () => runInstallWhisper(btn, whisperRow.querySelector("small"));
      whisperRow.append(btn);
    }
    setupItems.push(whisperRow);

    const vadRow = row(
      "Local Silero VAD",
      vadOk ? "Silero VAD speech pre-gate ready" : "Optional — filters non-speech before live/Whisper STT (1.2 MB)",
      vadOk ? "Ready" : "Optional",
      true
    );
    if (!vadOk) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "open-settings-btn";
      btn.disabled = installingVad;
      btn.textContent = installingVad ? "Downloading…" : "Install VAD";
      btn.onclick = () => runInstallVad(btn, vadRow.querySelector("small"));
      vadRow.append(btn);
    }
    setupItems.push(vadRow);

    const smartTurnOk = Boolean(smartTurnStatus && smartTurnStatus.installed);
    const smartTurnRow = row(
      "Smart Turn v3",
      smartTurnOk ? "Natural end-of-turn pause detection ready" : "Natural end-of-turn pause detection (~31 MB)",
      smartTurnOk ? "Ready" : "Missing",
      smartTurnOk
    );
    if (!smartTurnOk) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "open-settings-btn";
      btn.disabled = installingSmartTurn;
      btn.textContent = installingSmartTurn ? "Downloading…" : "Install Smart Turn v3";
      btn.onclick = () => runInstallSmartTurn();
      smartTurnRow.append(btn);
    }
    setupItems.push(smartTurnRow);

    const checklistEl = byId("setup-checklist");
    if (checklistEl) checklistEl.replaceChildren(...setupItems);

    const requiredReady = [permOk, providerOk].filter(Boolean).length;
    const remainingRequired = 2 - requiredReady;
    const totalReady = [permOk, providerOk, ocrOk, whisperOk, vadOk, smartTurnOk].filter(Boolean).length;
    const summaryEl = byId("setup-summary");
    if (summaryEl) {
      summaryEl.textContent = remainingRequired === 0
        ? (totalReady === 6
            ? "All 6 steps ready — you're good to go!"
            : !smartTurnOk
              ? `${totalReady} of 6 ready — Smart Turn v3 missing`
              : `Required setup complete (${totalReady} of 6 total, optional add-ons available)`)
        : `${requiredReady} of 2 required ready — ${remainingRequired} step${remainingRequired === 1 ? "" : "s"} remaining`;
    }
    const navBadge = byId("setup-nav-badge");
    if (navBadge) {
      navBadge.textContent = remainingRequired > 0 ? `${remainingRequired} left` : "";
      navBadge.classList.toggle("hidden", remainingRequired === 0);
    }
    const quickSetupStatus = byId("setup-quick-status");
    if (quickSetupStatus) {
      quickSetupStatus.textContent = remainingRequired === 0
        ? (totalReady === 6 ? "All 6 ready ✓" : !smartTurnOk ? "Smart Turn missing" : "Required ready ✓")
        : `${requiredReady} of 2 required`;
    }

    const voiceVadBtn = byId("install-vad-btn");
    const voiceVadStatus = byId("vad-install-status");
    if (voiceVadBtn) {
      if (installingVad) {
        voiceVadBtn.disabled = true;
        voiceVadBtn.textContent = "Downloading…";
      } else if (vadOk) {
        voiceVadBtn.disabled = false;
        voiceVadBtn.className = "secondary-btn";
        voiceVadBtn.textContent = "Reinstall";
        if (voiceVadStatus) {
          voiceVadStatus.textContent = "Ready";
          voiceVadStatus.classList.toggle("warn", false);
        }
      } else {
        voiceVadBtn.disabled = false;
        voiceVadBtn.className = "open-settings-btn";
        voiceVadBtn.textContent = "Install Silero VAD";
        if (voiceVadStatus) {
          voiceVadStatus.textContent = "Missing";
          voiceVadStatus.classList.toggle("warn", true);
        }
      }
    }

    const voiceWhisperBtn = byId("install-whisper-btn");
    const voiceWhisperStatus = byId("whisper-install-status");
    if (voiceWhisperBtn) {
      if (installingWhisper) {
        voiceWhisperBtn.disabled = true;
        voiceWhisperBtn.textContent = "Downloading…";
      } else if (whisperOk) {
        voiceWhisperBtn.disabled = false;
        voiceWhisperBtn.className = "secondary-btn";
        voiceWhisperBtn.textContent = "Reinstall";
        if (voiceWhisperStatus) {
          voiceWhisperStatus.textContent = "Ready";
          voiceWhisperStatus.classList.toggle("warn", false);
        }
      } else {
        voiceWhisperBtn.disabled = false;
        voiceWhisperBtn.className = "open-settings-btn";
        voiceWhisperBtn.textContent = "Install Local Whisper";
        if (voiceWhisperStatus) {
          voiceWhisperStatus.textContent = "Missing";
          voiceWhisperStatus.classList.toggle("warn", true);
        }
      }
    }

    const smartTurnBtn = byId("install-smart-turn-btn");
    const smartTurnStatusEl = byId("smart-turn-status");
    const smartTurnToggle = byId("smart-turn-enabled");
    if (smartTurnBtn) {
      if (installingSmartTurn) {
        smartTurnBtn.disabled = true;
        smartTurnBtn.textContent = "Downloading…";
      } else if (smartTurnOk) {
        smartTurnBtn.disabled = false;
        smartTurnBtn.className = "secondary-btn";
        smartTurnBtn.textContent = "Reinstall";
        if (smartTurnStatusEl) {
          smartTurnStatusEl.textContent = "Ready";
          smartTurnStatusEl.classList.toggle("warn", false);
        }
        if (smartTurnToggle) {
          const stored = get("smartTurnEnabled");
          smartTurnToggle.checked = stored === null || stored === undefined ? true : stored !== "false";
          smartTurnToggle.disabled = false;
          smartTurnToggle.onchange = () => {
            save("smartTurnEnabled", smartTurnToggle.checked ? "true" : "false");
            invoke("set_smart_turn_enabled", { enabled: smartTurnToggle.checked }).catch(() => {});
          };
        }
      } else {
        smartTurnBtn.disabled = false;
        smartTurnBtn.className = "open-settings-btn";
        smartTurnBtn.textContent = "Install Smart Turn v3";
        if (smartTurnStatusEl) {
          smartTurnStatusEl.textContent = "Missing";
          smartTurnStatusEl.classList.toggle("warn", true);
        }
        if (smartTurnToggle) {
          smartTurnToggle.checked = false;
          smartTurnToggle.disabled = true;
        }
      }
    }
    refreshTtsStatus();
    refreshTtsVoices();
  } catch (err) {
    const msg = window.formatUserError(err, "Setup check failed.");
    byId("report").textContent = msg;
    byId("health").textContent = "Retry checks";
    byId("current-provider").textContent = "Unavailable";
    const summaryEl = byId("setup-summary");
    if (summaryEl) summaryEl.textContent = "Setup check failed: " + msg;
    const quickStatusEl = byId("setup-quick-status");
    if (quickStatusEl) quickStatusEl.textContent = "Check failed";
  } finally {
    refresh.disabled = false;
    if (recheckBtn) {
      recheckBtn.disabled = false;
      recheckBtn.textContent = "Recheck All";
    }
  }
}
byId("test-provider").onclick = async () => {
  const status = byId("test-status");
  if (!invoke || !provider.value) return;
  const { modelsByProvider } = loadProviderState();
  const model = (modelOverride?.value || modelsByProvider[provider.value] || "").trim();
  const spec = model ? `${provider.value}:${model}` : provider.value;
  status.textContent = "Testing…";
  try {
    const ms = await invoke("test_provider", { provider: spec });
    status.textContent = `OK (${ms} ms)`;
  } catch (err) {
    status.textContent = window.formatUserError(err, "Provider test failed.");
  }
};

const fetchModelsBtn = byId("fetch-models-btn");
if (fetchModelsBtn) {
  fetchModelsBtn.onclick = async () => {
    const status = byId("model-fetch-status");
    const list = byId("model-suggestions");
    if (!invoke || !provider.value) return;
    const isCli = lastProviders.find(p => p.id === provider.value)?.kind === "cli";
    fetchModelsBtn.disabled = true;
    if (status) status.textContent = "Fetching models…";
    try {
      const models = await invoke("list_provider_models", { providerId: provider.value });
      if (list) {
        list.replaceChildren(...models.map(m => {
          const opt = document.createElement("option");
          opt.value = m;
          return opt;
        }));
      }
      if (status) {
        status.textContent = models.length
          ? `Loaded ${models.length} model${models.length === 1 ? "" : "s"}`
          : (isCli ? "CLI provider uses its own configured model" : "No models returned by endpoint");
      }
    } catch (err) {
      if (status) {
        status.textContent = isCli
          ? "CLI provider uses its own configured model"
          : window.formatUserError(err, "Could not fetch models.");
      }
    } finally {
      fetchModelsBtn.disabled = false;
    }
  };
}

const providerModal = byId("provider-modal");
const providerModalForm = byId("provider-modal-form");
const modalTitle = byId("modal-title");
const modalStatusBanner = byId("modal-status-banner");
const modalTestResult = byId("modal-test-result");
const mId = byId("m-id");
const mApiRow = byId("m-api-row");
const mApi = byId("m-api");
const mCliFields = byId("m-cli-fields");
const mBinaryPath = byId("m-binary-path");
const mCodexHome = byId("m-codex-home");
const mHttpFields = byId("m-http-fields");
const mEndpoint = byId("m-endpoint");
const mAuthFields = byId("m-auth-fields");
const mKeyEnvField = byId("m-key-env-field");
const mKeyEnv = byId("m-key-env");
const mApiKey = byId("m-api-key");
const mClearKeyRow = byId("m-clear-key-row");
const mClearKey = byId("m-clear-key");
const mModel = byId("m-model");
const mModelSuggestions = byId("m-model-suggestions");
const mFetchModels = byId("m-fetch-models");
const mFetchStatus = byId("m-fetch-status");
const mThinking = byId("m-thinking");
const mTestBtn = byId("m-test-btn");
const mDeleteBtn = byId("m-delete-btn");
const mDisableBtn = byId("m-disable-btn");
const mCancelBtn = byId("m-cancel-btn");
const mSaveBtn = byId("m-save-btn");
const modalCloseBtn = byId("modal-close-btn");

let modalState = {
  isNew: false,
  isBuiltin: false,
  disabled: false,
  kind: "cloud",
  hasEntry: false,
};

function setModalTestResult(text, tone = "") {
  if (!modalTestResult) return;
  modalTestResult.textContent = text;
  modalTestResult.className = tone ? `modal-test-result ${tone}` : "modal-test-result";
}

function updateModalFieldVisibility(kind, isNew) {
  const api = mApi.value;
  const effectiveKind = api === "codex" ? "cli" : (kind === "local" ? "local" : "cloud");
  const isCli = effectiveKind === "cli";
  mApiRow.classList.toggle("hidden", !isNew && effectiveKind !== "cloud");
  mCliFields.classList.toggle("hidden", !isCli);
  mHttpFields.classList.toggle("hidden", isCli);
  mAuthFields.classList.toggle("hidden", isCli);
  if (mKeyEnvField) mKeyEnvField.classList.toggle("hidden", isCli);
  mFetchModels.classList.toggle("hidden", isCli && api !== "codex");
}

async function openProviderModal(p) {
  if (!providerModal || !invoke) return;
  const isNew = !p;
  const id = p ? p.id : "";
  const defaults = p ? providerDefaults[p.id] : null;
  const isBuiltin = Boolean(defaults);

  let cfgData = { entry: null, disabled: false, has_saved_key: false };
  if (!isNew) {
    try {
      cfgData = await invoke("get_provider_config", { id });
    } catch {
      cfgData = { entry: null, disabled: Boolean(p.disabled), has_saved_key: false };
    }
  }

  const entry = cfgData.entry || null;
  const api = entry?.api || defaults?.api || (p?.kind === "cli" ? "codex" : "openai_compatible");
  const kind = api === "codex" ? "cli" : (p?.kind || defaults?.kind || "cloud");
  const disabled = Boolean(cfgData.disabled ?? p?.disabled);
  const hasSavedKey = Boolean(cfgData.has_saved_key);

  modalState = {
    isNew,
    isBuiltin,
    disabled,
    kind,
    hasEntry: Boolean(entry),
  };

  modalTitle.textContent = isNew ? "Add Custom Provider" : `Configure ${id}`;
  if (isNew) {
    modalStatusBanner.textContent = "";
    modalStatusBanner.className = "modal-banner";
  } else {
    modalStatusBanner.textContent = disabled
      ? "Disabled in providers.toml"
      : (p.source || (p.available ? "Ready" : "Unavailable"));
    modalStatusBanner.className = `modal-banner ${p.available ? "ok" : "warn"}`;
  }

  mId.value = id;
  mId.readOnly = !isNew;
  mApi.value = api;
  mBinaryPath.value = entry?.binary_path || "";
  mCodexHome.value = entry?.codex_home || "";
  mEndpoint.value = entry?.endpoint_url || defaults?.endpoint || "";
  if (id === "gemini") {
    mKeyEnv.value = entry?.api_key_env ?? "";
    mKeyEnv.placeholder = "GEMINI_API_KEY (or GOOGLE_API_KEY)";
  } else {
    mKeyEnv.value = entry?.api_key_env ?? defaults?.keyEnv ?? "";
    mKeyEnv.placeholder = defaults?.keyEnv || "";
  }
  mApiKey.value = "";
  mApiKey.placeholder = hasSavedKey
    ? "Saved ✓ (leave blank to keep)"
    : "Optional — saved to keyring / credentials.env";
  mClearKey.checked = false;
  mClearKeyRow.classList.toggle("hidden", !hasSavedKey);
  mModel.value = entry?.default_model || p?.default_model || defaults?.model || "";
  mThinking.value = entry?.thinking && entry.thinking !== "default" ? entry.thinking : "";
  if (mModelSuggestions) mModelSuggestions.replaceChildren();
  if (mFetchStatus) mFetchStatus.textContent = "";
  setModalTestResult("");

  mDeleteBtn.classList.toggle("hidden", isNew || !entry);
  mDeleteBtn.textContent = isBuiltin ? "Reset to Default" : "Delete";
  mDisableBtn.classList.toggle("hidden", isNew);
  mDisableBtn.textContent = disabled ? "Enable" : "Disable";

  updateModalFieldVisibility(kind, isNew);
  providerModal.showModal();
  providerModal.querySelector(".modal-body")?.scrollTo(0, 0);
}

const addProviderBtn = byId("add-provider-btn");
if (addProviderBtn) {
  addProviderBtn.onclick = () => openProviderModal(null);
}

if (mApi) {
  mApi.onchange = () => {
    const nextKind = mApi.value === "codex" ? "cli" : modalState.kind;
    updateModalFieldVisibility(nextKind, modalState.isNew);
  };
}

if (mCancelBtn) mCancelBtn.onclick = () => providerModal?.close();
if (modalCloseBtn) modalCloseBtn.onclick = () => providerModal?.close();
if (mApiKey && mClearKey) {
  mApiKey.oninput = () => {
    if (mApiKey.value.trim()) mClearKey.checked = false;
  };
  mClearKey.onchange = () => {
    if (mClearKey.checked) mApiKey.value = "";
  };
}

async function saveModalConfig() {
  const id = mId.value.trim();
  if (!id) throw new Error("Provider ID is required.");
  const api = mApi.value;
  const endpointUrl = api === "codex" ? "" : mEndpoint.value.trim();
  const defaultModel = mModel.value.trim() || (api === "codex" ? "default" : "");
  if (api !== "codex" && !endpointUrl) {
    throw new Error("Endpoint URL is required.");
  }
  if (!defaultModel) {
    throw new Error("Default Model is required.");
  }
  const apiKey = mApiKey.value;
  const apiKeyEnv = mKeyEnv.value.trim() || (apiKey.trim() && id === "gemini" ? "GEMINI_API_KEY" : "");
  if (apiKey.trim() && !apiKeyEnv) {
    throw new Error("API Key Env Var is required to store a secret.");
  }

  await invoke("save_provider_config", {
    id,
    api,
    endpointUrl: endpointUrl || null,
    defaultModel,
    apiKeyEnv: apiKeyEnv || null,
    apiKey: apiKey.trim() ? apiKey : null,
    clearKey: Boolean(mClearKey.checked),
    binaryPath: api === "codex" ? (mBinaryPath.value.trim() || null) : null,
    codexHome: api === "codex" ? (mCodexHome.value.trim() || null) : null,
    thinking: mThinking.value,
  });

  return { id, model: defaultModel };
}

function setModalBusy(busy) {
  mSaveBtn.disabled = busy;
  mTestBtn.disabled = busy;
  mDeleteBtn.disabled = busy;
  mDisableBtn.disabled = busy;
}

if (providerModalForm) {
  providerModalForm.onsubmit = async (ev) => {
    ev.preventDefault();
    if (!invoke) return;
    setModalBusy(true);
    setModalTestResult("Saving…");
    try {
      await saveModalConfig();
      mApiKey.value = "";
      providerModal.close();
      await load();
    } catch (err) {
      setModalTestResult(window.formatUserError(err, "Provider action failed."), "err");
    } finally {
      setModalBusy(false);
    }
  };
}

if (mTestBtn) {
  mTestBtn.onclick = async () => {
    if (!invoke) return;
    setModalBusy(true);
    setModalTestResult("Saving and testing…");
    let saved = false;
    try {
      const { id, model } = await saveModalConfig();
      saved = true;
      mApiKey.value = "";
      const spec = model ? `${id}:${model}` : id;
      const ms = await invoke("test_provider", { provider: spec });
      setModalTestResult(`OK (${ms} ms)`, "ok");
      modalStatusBanner.textContent = `Ready · tested in ${ms} ms`;
      modalStatusBanner.className = "modal-banner ok";
      await load();
    } catch (err) {
      setModalTestResult(window.formatUserError(err, "Provider test failed."), "err");
      if (saved) await load().catch(() => {});
    } finally {
      setModalBusy(false);
    }
  };
}

if (mDeleteBtn) {
  mDeleteBtn.onclick = async () => {
    if (!invoke) return;
    const id = mId.value.trim();
    if (!id) return;
    setModalBusy(true);
    setModalTestResult("Removing…");
    try {
      await invoke("delete_provider_config", { id });
      providerModal.close();
      await load();
    } catch (err) {
      setModalTestResult(window.formatUserError(err, "Provider action failed."), "err");
    } finally {
      setModalBusy(false);
    }
  };
}

if (mDisableBtn) {
  mDisableBtn.onclick = async () => {
    if (!invoke) return;
    const id = mId.value.trim();
    if (!id) return;
    setModalBusy(true);
    setModalTestResult(modalState.disabled ? "Enabling…" : "Disabling…");
    try {
      await invoke("set_provider_disabled", { id, disabled: !modalState.disabled });
      providerModal.close();
      await load();
    } catch (err) {
      setModalTestResult(window.formatUserError(err, "Provider action failed."), "err");
    } finally {
      setModalBusy(false);
    }
  };
}

if (mFetchModels) {
  mFetchModels.onclick = async () => {
    if (!invoke) return;
    const id = mId.value.trim() || "custom";
    const endpoint = mEndpoint.value.trim() || null;
    const apiKeyEnv = mKeyEnv.value.trim() || null;
    mFetchModels.disabled = true;
    if (mFetchStatus) mFetchStatus.textContent = "Fetching models…";
    try {
      const models = await invoke("list_provider_models", {
        providerId: id,
        endpoint,
        apiKeyEnv,
        api: mApi?.value || null,
      });
      if (mModelSuggestions) {
        mModelSuggestions.replaceChildren(...models.map(m => {
          const opt = document.createElement("option");
          opt.value = m;
          return opt;
        }));
      }
      if (!mModel.value.trim() && models.length) {
        mModel.value = models[0];
      }
      if (mFetchStatus) {
        mFetchStatus.textContent = models.length
          ? `Loaded ${models.length} model${models.length === 1 ? "" : "s"}`
          : "No models returned by endpoint";
      }
    } catch (err) {
      if (mFetchStatus) mFetchStatus.textContent = window.formatUserError(err, "Could not fetch models.");
    } finally {
      mFetchModels.disabled = false;
    }
  };
}

const voiceProviderForm = byId("voice-provider-form");
if (voiceProviderForm) {
  voiceProviderForm.onsubmit = async (ev) => {
    ev.preventDefault();
    const status = byId("vcfg-save-status");
    if (!invoke) return;
    const id = byId("vcfg-id").value.trim();
    const endpoint = byId("vcfg-endpoint").value.trim();
    const ttsModel = byId("vcfg-tts-model").value.trim();
    const sttModel = byId("vcfg-stt-model").value.trim();
    const defaultVoice = byId("vcfg-voice").value.trim();
    const apiKeyEnv = byId("vcfg-key-env").value.trim();
    const secretInput = byId("vcfg-api-key");
    const apiKey = secretInput.value;
    status.textContent = "Saving…";
    try {
      if (apiKey.trim() && !apiKeyEnv) {
        throw new Error("API Key Env Var is required to store a secret.");
      }
      await invoke("save_voice_provider", {
        id,
        endpoint,
        ttsModel,
        sttModel,
        defaultVoice,
        apiKeyEnv: apiKeyEnv || null,
        apiKey: apiKey.trim() ? apiKey : null,
      });
      secretInput.value = "";
      status.textContent = "Saved";
      await load();
    } catch (err) {
      status.textContent = window.formatUserError(err, "Could not save settings.");
    }
  };
}

const autostartToggle = byId("autostart-toggle");
if (autostartToggle && invoke) {
  invoke("get_autostart")
    .then(enabled => { autostartToggle.checked = Boolean(enabled); })
    .catch(() => {});
  autostartToggle.onchange = async () => {
    try {
      autostartToggle.checked = await invoke("set_autostart", { enabled: autostartToggle.checked });
    } catch {
      autostartToggle.checked = !autostartToggle.checked;
    }
  };
}

const hideFromCaptureToggle = byId("hide-from-capture");
if (hideFromCaptureToggle) {
  hideFromCaptureToggle.checked = localStorage.getItem("gliderun_hide_from_capture") === "true";
  if (invoke) {
    invoke("get_hide_from_capture")
      .then(hidden => { hideFromCaptureToggle.checked = Boolean(hidden); })
      .catch(() => {});
  }
  hideFromCaptureToggle.onchange = async () => {
    const hidden = hideFromCaptureToggle.checked;
    localStorage.setItem("gliderun_hide_from_capture", hidden ? "true" : "false");
    if (invoke) {
      try {
        hideFromCaptureToggle.checked = await invoke("set_hide_from_capture", { hidden });
      } catch {
        hideFromCaptureToggle.checked = !hidden;
        localStorage.setItem("gliderun_hide_from_capture", hideFromCaptureToggle.checked ? "true" : "false");
      }
    }
  };
}
const setupRecheck = byId("setup-recheck");
if (setupRecheck) setupRecheck.onclick = load;

const setupFinish = byId("setup-finish");
if (setupFinish) {
  setupFinish.onclick = async () => {
    localStorage.setItem("gliderun.onboarded", "1");
    if (invoke) {
      await invoke("close_settings").catch(() => {});
    } else {
      window.close();
    }
  };
}

const installWhisperBtn = byId("install-whisper-btn");
if (installWhisperBtn) {
  installWhisperBtn.onclick = () => runInstallWhisper(installWhisperBtn, byId("whisper-install-status"));
}

const installVadBtn = byId("install-vad-btn");
if (installVadBtn) {
  installVadBtn.onclick = () => runInstallVad(installVadBtn, byId("vad-install-status"));
}

if (localStorage.getItem("gliderun.onboarded") !== "1") {
  show("setup");
}

const appVersionEl = byId("app-version");
const checkUpdateBtn = byId("check-update-btn");
const autoCheckUpdatesToggle = byId("auto-check-updates");
const updateBanner = byId("update-banner");
const updateTitle = byId("update-title");
const updateBadge = byId("update-badge");
const updateNotes = byId("update-notes");
const installUpdateBtn = byId("install-update-btn");
const openReleasesLink = byId("open-releases-link");
const updateProgress = byId("update-progress");

if (appVersionEl && invoke) {
  invoke("app_version")
    .then(ver => { appVersionEl.textContent = `v${ver}`; })
    .catch(() => {});
}

if (autoCheckUpdatesToggle) {
  autoCheckUpdatesToggle.checked = localStorage.getItem("gliderun.autoCheckUpdates") !== "0";
  autoCheckUpdatesToggle.onchange = () => {
    localStorage.setItem("gliderun.autoCheckUpdates", autoCheckUpdatesToggle.checked ? "1" : "0");
  };
}

function formatBytesMb(bytes) {
  return (bytes / (1024 * 1024)).toFixed(1);
}

function appendInlineMarkdown(parent, text) {
  const tokenRe = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let lastIndex = 0;
  let match;
  while ((match = tokenRe.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parent.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
    }
    const token = match[0];
    if (token.startsWith("**") && token.endsWith("**")) {
      const strong = document.createElement("strong");
      strong.textContent = token.slice(2, -2);
      parent.appendChild(strong);
    } else if (token.startsWith("`") && token.endsWith("`")) {
      const code = document.createElement("code");
      code.textContent = token.slice(1, -1);
      parent.appendChild(code);
    }
    lastIndex = tokenRe.lastIndex;
  }
  if (lastIndex < text.length) {
    parent.appendChild(document.createTextNode(text.slice(lastIndex)));
  }
}

function renderMarkdownToElement(container, markdown) {
  container.textContent = "";
  const lines = markdown.replace(/\r\n/g, "\n").split("\n");
  let listEl = null;
  const flushList = () => {
    if (listEl) {
      container.appendChild(listEl);
      listEl = null;
    }
  };
  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      flushList();
      continue;
    }
    if (line.startsWith("#### ")) {
      flushList();
      const h4 = document.createElement("h4");
      appendInlineMarkdown(h4, line.slice(5).trim());
      container.appendChild(h4);
    } else if (line.startsWith("### ")) {
      flushList();
      const h3 = document.createElement("h3");
      appendInlineMarkdown(h3, line.slice(4).trim());
      container.appendChild(h3);
    } else if (line.startsWith("- ") || line.startsWith("* ")) {
      if (!listEl) {
        listEl = document.createElement("ul");
      }
      const li = document.createElement("li");
      appendInlineMarkdown(li, line.slice(2).trim());
      listEl.appendChild(li);
    } else {
      flushList();
      const p = document.createElement("p");
      appendInlineMarkdown(p, line);
      container.appendChild(p);
    }
  }
  flushList();
}

function renderUpdateState(info, { silent = false } = {}) {
  if (!updateBanner || !updateTitle) return;
  updateBanner.classList.remove("hidden");
  if (updateProgress) updateProgress.textContent = "";

  if (info.available) {
    updateTitle.textContent = `Update available: v${info.version}`;
    if (updateBadge) {
      updateBadge.classList.remove("hidden");
    }
    if (updateNotes) {
      const rawNotes = (info.notes || "").trim();
      if (rawNotes) {
        renderMarkdownToElement(updateNotes, rawNotes);
        updateNotes.classList.remove("hidden");
      } else {
        updateNotes.textContent = "";
        updateNotes.classList.add("hidden");
      }
    }
    if (info.can_self_update) {
      if (installUpdateBtn) installUpdateBtn.classList.remove("hidden");
      if (openReleasesLink) openReleasesLink.classList.add("hidden");
    } else {
      if (installUpdateBtn) installUpdateBtn.classList.add("hidden");
      if (openReleasesLink) {
        openReleasesLink.dataset.url = info.release_url || "https://github.com/ml-rust/gliderun/releases/latest";
        openReleasesLink.classList.remove("hidden");
      }
    }
  } else {
    updateTitle.textContent = `You're up to date (v${info.current_version}) ✓`;
    if (updateBadge) updateBadge.classList.add("hidden");
    if (updateNotes) {
      updateNotes.textContent = "";
      updateNotes.classList.add("hidden");
    }
    if (installUpdateBtn) installUpdateBtn.classList.add("hidden");
    if (openReleasesLink) openReleasesLink.classList.add("hidden");
  }
}

async function runUpdateCheck({ silent = false } = {}) {
  if (!invoke) return;
  if (!silent && checkUpdateBtn) {
    checkUpdateBtn.disabled = true;
    checkUpdateBtn.textContent = "Checking…";
    if (updateProgress) updateProgress.textContent = "";
  }
  try {
    const info = await invoke("check_update");
    if (appVersionEl && info?.current_version) {
      appVersionEl.textContent = `v${info.current_version}`;
    }
    if (!silent || info?.available) {
      renderUpdateState(info, { silent });
    }
  } catch (err) {
    if (!silent && updateBanner && updateTitle) {
      updateBanner.classList.remove("hidden");
      updateTitle.textContent = "Unable to check for updates";
      if (updateBadge) updateBadge.classList.add("hidden");
      if (updateNotes) updateNotes.classList.add("hidden");
      if (installUpdateBtn) installUpdateBtn.classList.add("hidden");
      if (openReleasesLink) openReleasesLink.classList.add("hidden");
      if (updateProgress) updateProgress.textContent = window.formatUserError(err, "Could not check for updates.");
    }
  } finally {
    if (!silent && checkUpdateBtn) {
      checkUpdateBtn.disabled = false;
      checkUpdateBtn.textContent = "Check for Updates";
    }
  }
}

if (checkUpdateBtn) {
  checkUpdateBtn.onclick = () => runUpdateCheck({ silent: false });
}

if (openReleasesLink) {
  openReleasesLink.onclick = () => {
    if (!invoke) return;
    const url = openReleasesLink.dataset.url || "https://github.com/ml-rust/gliderun/releases/latest";
    invoke("open_releases_page", { url }).catch(() => {});
  };
}

if (installUpdateBtn) {
  installUpdateBtn.onclick = async () => {
    if (!invoke) return;
    installUpdateBtn.disabled = true;
    installUpdateBtn.textContent = "Installing…";
    if (checkUpdateBtn) checkUpdateBtn.disabled = true;
    if (updateProgress) updateProgress.textContent = "Starting download…";
    try {
      await invoke("install_update");
    } catch (err) {
      installUpdateBtn.disabled = false;
      installUpdateBtn.textContent = "Download & Install";
      if (checkUpdateBtn) checkUpdateBtn.disabled = false;
      if (updateProgress) updateProgress.textContent = window.formatUserError(err, "Update failed.");
    }
  };
}

if (listen) {
  listen("gliderun://update-progress", (event) => {
    if (!updateProgress || !event?.payload) return;
    const { downloaded, total } = event.payload;
    if (typeof total === "number" && total > 0) {
      const pct = Math.min(100, Math.round((downloaded / total) * 100));
      updateProgress.textContent = `Downloading… ${formatBytesMb(downloaded)} MB / ${formatBytesMb(total)} MB (${pct}%)`;
    } else if (typeof downloaded === "number") {
      updateProgress.textContent = `Downloading… ${formatBytesMb(downloaded)} MB`;
    }
  });

  listen("gliderun://open-updates", () => {
    show("general");
    checkUpdateBtn?.scrollIntoView({ block: "nearest" });
    runUpdateCheck({ silent: false });
  });

  listen("gliderun://trace-rotated", () => {
    const logsSection = byId("logs");
    if (logsSection && !logsSection.hidden) {
      void refreshLogsList();
    }
  });

  listen("gliderun://open-settings-tab", (event) => {
    const tab = typeof event?.payload === "string" ? event.payload : null;
    if (tab && byId(tab)) {
      show(tab, false);
    }
  });
}

if (invoke && localStorage.getItem("gliderun.autoCheckUpdates") !== "0") {
  runUpdateCheck({ silent: true });
}

const logsRefreshBtn = byId("logs-refresh-btn");
const logsExportAllBtn = byId("logs-export-all-btn");
const logsClearAllBtn = byId("logs-clear-all-btn");
const logsStatus = byId("logs-status");
const logsList = byId("logs-list");
const logsViewerWrap = byId("logs-viewer-wrap");
const logsViewer = byId("logs-viewer");
const logsFormatReadableBtn = byId("logs-format-readable");
const logsFormatJsonlBtn = byId("logs-format-jsonl");
const logsCopyBtn = byId("logs-copy-btn");
const logsSaveBtn = byId("logs-save-btn");
const logsDeleteBtn = byId("logs-delete-btn");

const LOGS_LAST_DIR_KEY = "gliderun.logs.lastSaveDir";
let logsFormat = "readable";
let selectedLogId = null;
let cachedLogs = [];

function parentDirOf(filePath) {
  const idx = Math.max(filePath.lastIndexOf("/"), filePath.lastIndexOf("\\"));
  return idx > 0 ? filePath.slice(0, idx) : "";
}

function joinDirFile(dir, filename) {
  if (!dir) return filename;
  const sep = dir.includes("\\") ? "\\" : "/";
  return dir.endsWith("/") || dir.endsWith("\\") ? `${dir}${filename}` : `${dir}${sep}${filename}`;
}

function formatLogTimestamp(ms) {
  if (!ms) return "Unknown time";
  try {
    return new Date(ms).toLocaleString(undefined, {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return String(ms);
  }
}

function setLogsFormat(nextFormat) {
  logsFormat = nextFormat === "jsonl" ? "jsonl" : "readable";
  const isReadable = logsFormat === "readable";
  logsFormatReadableBtn?.classList.toggle("active", isReadable);
  logsFormatReadableBtn?.setAttribute("aria-pressed", String(isReadable));
  logsFormatJsonlBtn?.classList.toggle("active", !isReadable);
  logsFormatJsonlBtn?.setAttribute("aria-pressed", String(!isReadable));
  if (selectedLogId) void loadSelectedLog();
}

let logsLoadSeq = 0;
let logsCopyTimer = null;

function resetClearAllConfirm() {
  if (logsClearAllTimer) {
    clearTimeout(logsClearAllTimer);
    logsClearAllTimer = null;
  }
  const clearBtn = byId("logs-clear-all-btn");
  if (clearBtn) {
    clearBtn.classList.remove("confirming");
    clearBtn.textContent = "Clear All";
  }
}

async function loadSelectedLog() {
  if (!invoke || !selectedLogId || !logsViewer || !logsViewerWrap) return;
  const seq = ++logsLoadSeq;
  logsViewerWrap.classList.remove("hidden");
  logsViewer.textContent = "Loading…";
  try {
    const content = await invoke("read_session_log", {
      id: selectedLogId,
      format: logsFormat,
    });
    if (seq !== logsLoadSeq) return;
    logsViewer.textContent = content || "(empty log)";
  } catch (err) {
    if (seq !== logsLoadSeq) return;
    logsViewer.textContent = `Failed to load log: ${window.formatUserError(err, "Could not load session log.")}`;
  }
}

function renderLogsList() {
  if (!logsList) return;
  if (logsExportAllBtn) logsExportAllBtn.disabled = !cachedLogs.length;
  if (logsClearAllBtn) logsClearAllBtn.disabled = !cachedLogs.length;
  logsList.replaceChildren();
  if (!cachedLogs.length) {
    const empty = document.createElement("div");
    empty.className = "logs-empty";
    empty.textContent = "No recorded session logs yet.";
    logsList.appendChild(empty);
    logsViewerWrap?.classList.add("hidden");
    return;
  }

  for (const item of cachedLogs) {
    const row = document.createElement("button");
    row.type = "button";
    row.className = "logs-row" + (item.id === selectedLogId ? " selected" : "");
    row.setAttribute("role", "option");
    row.setAttribute("aria-selected", String(item.id === selectedLogId));

    const main = document.createElement("div");
    main.className = "logs-row-main";

    const title = document.createElement("div");
    title.className = "logs-row-title";
    title.textContent = item.first_prompt || (item.is_live ? "Live Session" : item.filename || item.id);

    const meta = document.createElement("div");
    meta.className = "logs-row-meta";
    meta.textContent = `${formatLogTimestamp(item.started_at_ms)} · ${item.event_count ?? 0} events`;

    main.append(title, meta);

    const badges = document.createElement("div");
    badges.className = "logs-row-badges";
    if (item.is_live) {
      const liveBadge = document.createElement("span");
      liveBadge.className = "logs-pill live";
      liveBadge.textContent = "Live";
      badges.appendChild(liveBadge);
    } else if (item.outcome) {
      const outcomeBadge = document.createElement("span");
      const normOutcome = String(item.outcome).toLowerCase();
      outcomeBadge.className = `logs-pill ${normOutcome}`;
      outcomeBadge.textContent = normOutcome;
      badges.appendChild(outcomeBadge);
    }

    row.append(main, badges);
    row.onclick = () => {
      selectedLogId = item.id;
      renderLogsList();
      void loadSelectedLog();
    };
    logsList.appendChild(row);
  }
}

async function refreshLogsList() {
  if (!invoke) return;
  if (logsStatus) logsStatus.textContent = "Loading…";
  try {
    const list = await invoke("list_session_logs");
    cachedLogs = Array.isArray(list) ? list : [];
    if (selectedLogId && !cachedLogs.some((item) => item.id === selectedLogId)) {
      selectedLogId = null;
    }
    if (!selectedLogId && cachedLogs.length) {
      selectedLogId = cachedLogs[0].id;
    }
    renderLogsList();
    if (selectedLogId) {
      await loadSelectedLog();
    }
    if (logsStatus) {
      logsStatus.textContent = `${cachedLogs.length} session${cachedLogs.length === 1 ? "" : "s"}`;
    }
  } catch (err) {
    if (logsStatus) logsStatus.textContent = `Failed to list logs: ${window.formatUserError(err, "Could not list session logs.")}`;
  }
}

logsRefreshBtn?.addEventListener("click", () => {
  resetClearAllConfirm();
  void refreshLogsList();
});
logsFormatReadableBtn?.addEventListener("click", () => setLogsFormat("readable"));
logsFormatJsonlBtn?.addEventListener("click", () => setLogsFormat("jsonl"));

logsCopyBtn?.addEventListener("click", async () => {
  if (!logsViewer || !logsCopyBtn) return;
  try {
    await navigator.clipboard.writeText(logsViewer.textContent || "");
    clearTimeout(logsCopyTimer);
    logsCopyBtn.textContent = "Copied ✓";
    logsCopyTimer = setTimeout(() => {
      logsCopyTimer = null;
      logsCopyBtn.textContent = "Copy";
    }, 1500);
  } catch (err) {
    if (logsStatus) logsStatus.textContent = `Copy failed: ${window.formatUserError(err, "Could not copy log.")}`;
  }
});

logsSaveBtn?.addEventListener("click", async () => {
  if (!invoke || !selectedLogId) return;
  const saveDialog = window.__TAURI__?.dialog?.save;
  if (!saveDialog) {
    if (logsStatus) logsStatus.textContent = "Save dialog unavailable.";
    return;
  }
  const ext = logsFormat === "jsonl" ? "jsonl" : "txt";
  const lastDir = localStorage.getItem(LOGS_LAST_DIR_KEY) || "";
  const baseLogId =
    selectedLogId === "__live__"
      ? "gliderun-live-session"
      : selectedLogId.replace(/\.jsonl$/i, "");
  const defaultPath = joinDirFile(lastDir, `${baseLogId}.${ext}`);
  try {
    const destPath = await saveDialog({ defaultPath });
    if (!destPath) return;
    const dir = parentDirOf(destPath);
    if (dir) localStorage.setItem(LOGS_LAST_DIR_KEY, dir);
    await invoke("save_session_log_to_path", {
      id: selectedLogId,
      format: logsFormat,
      destPath,
    });
    if (logsStatus) logsStatus.textContent = `Saved to ${destPath}`;
  } catch (err) {
    if (logsStatus) logsStatus.textContent = `Save failed: ${window.formatUserError(err, "Could not save log.")}`;
  }
});

logsDeleteBtn?.addEventListener("click", async () => {
  if (!invoke || !selectedLogId) return;
  try {
    await invoke("delete_session_log", { id: selectedLogId });
    selectedLogId = null;
    await refreshLogsList();
  } catch (err) {
    if (logsStatus) logsStatus.textContent = `Delete failed: ${window.formatUserError(err, "Could not delete log.")}`;
  }
});

logsExportAllBtn?.addEventListener("click", async () => {
  if (!invoke) return;
  const saveDialog = window.__TAURI__?.dialog?.save;
  if (!saveDialog) {
    if (logsStatus) logsStatus.textContent = "Save dialog unavailable.";
    return;
  }
  const ext = logsFormat === "jsonl" ? "jsonl" : "txt";
  const lastDir = localStorage.getItem(LOGS_LAST_DIR_KEY) || "";
  const defaultPath = joinDirFile(lastDir, `gliderun-all-sessions.${ext}`);
  try {
    const destPath = await saveDialog({ defaultPath });
    if (!destPath) return;
    const dir = parentDirOf(destPath);
    if (dir) localStorage.setItem(LOGS_LAST_DIR_KEY, dir);
    await invoke("export_all_session_logs_to_path", {
      format: logsFormat,
      destPath,
    });
    if (logsStatus) logsStatus.textContent = `Exported all sessions to ${destPath}`;
  } catch (err) {
    if (logsStatus) logsStatus.textContent = `Export failed: ${window.formatUserError(err, "Could not export logs.")}`;
  }
});

logsClearAllBtn?.addEventListener("click", async () => {
  if (!invoke || !logsClearAllBtn) return;
  if (!logsClearAllBtn.classList.contains("confirming")) {
    logsClearAllBtn.classList.add("confirming");
    logsClearAllBtn.textContent = "Confirm Clear?";
    clearTimeout(logsClearAllTimer);
    logsClearAllTimer = setTimeout(resetClearAllConfirm, 4000);
    return;
  }
  resetClearAllConfirm();
  try {
    await invoke("clear_all_session_logs");
    selectedLogId = null;
    await refreshLogsList();
  } catch (err) {
    if (logsStatus) logsStatus.textContent = `Clear failed: ${window.formatUserError(err, "Could not clear logs.")}`;
  }
});

window.addEventListener("storage", (e) => {
  if (e.key === "gliderun_settings_tab" && e.newValue) {
    const tab = e.newValue;
    localStorage.removeItem("gliderun_settings_tab");
    if (byId(tab)) show(tab, false);
  }
  if (e.key === "gliderun.mode" && e.newValue) {
    for (const radio of document.querySelectorAll('input[name="mode"]')) {
      radio.checked = radio.value === e.newValue;
    }
  }
});

const pendingTab = localStorage.getItem("gliderun_settings_tab");
if (pendingTab) {
  localStorage.removeItem("gliderun_settings_tab");
  if (byId(pendingTab)) show(pendingTab, false);
}

if (invoke) {
  invoke("take_pending_settings_tab")
    .then((tab) => {
      if (typeof tab === "string" && tab && byId(tab)) {
        show(tab, false);
      }
    })
    .catch(() => {});

  invoke("take_pending_open_updates")
    .then((pending) => {
      if (pending) {
        show("general", false);
        checkUpdateBtn?.scrollIntoView({ block: "nearest" });
        runUpdateCheck({ silent: false });
      }
    })
    .catch(() => {});
}

refresh.onclick = load;
load();
