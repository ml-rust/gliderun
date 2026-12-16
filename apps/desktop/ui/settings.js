const invoke = window.__TAURI__?.core?.invoke;
const byId = id => document.getElementById(id);
const get = key => localStorage.getItem("gliderun." + key);
const save = (key, value) => localStorage.setItem("gliderun." + key, value);
const provider = byId("provider-select");
const engine = byId("engine");
const refresh = byId("refresh");
let installingOcr = false;
let installingWhisper = false;

function show(page, focusNav = false) {
  const current = document.querySelector("[aria-current]");
  if (current) current.removeAttribute("aria-current");
  const navBtn = document.querySelector('nav [data-page="' + page + '"]');
  if (navBtn) navBtn.setAttribute("aria-current", "page");
  for (const panel of document.querySelectorAll("section")) panel.hidden = panel.id !== page;
  document.querySelector("main").scrollTop = 0;
  if (focusNav && navBtn) navBtn.focus();
}

for (const button of document.querySelectorAll("[data-page]")) {
  button.onclick = () => show(button.dataset.page, Boolean(button.closest("main")));
}

async function runInstallWhisper(btn, statusEl) {
  if (installingWhisper || !invoke) return;
  installingWhisper = true;
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Downloading…";
  }
  if (statusEl) statusEl.textContent = "Downloading…";
  try {
    const dir = await invoke("install_whisper_models");
    installingWhisper = false;
    if (statusEl) statusEl.textContent = "Installed: " + dir;
    await load();
  } catch (err) {
    installingWhisper = false;
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Install Local Whisper (~151 MB)";
    }
    if (statusEl) statusEl.textContent = String(err);
  }
}

for (const radio of document.querySelectorAll("input[type=radio]")) {
  const key = radio.name;
  radio.checked = radio.value === (get(key) || (key === "theme" ? "system" : "dry_run"));
  function render() {
    if (key === "theme") syncTheme();
    else byId("current-mode").textContent = radio.parentElement.querySelector("b").textContent;
  }
  if (radio.checked) render();
  radio.onchange = () => {
    save(key, radio.value);
    render();
  };
}

for (const id of ["default-mic", "speak-replies"]) {
  const box = byId(id);
  const key = id.replace("-", "_");
  box.checked = id === "default-mic" ? get(key) !== "0" : get(key) === "1";
  box.onchange = () => save(key, box.checked ? "1" : "0");
}
if (!window.speechSynthesis && !invoke) {
  byId("speak-replies").disabled = true;
  byId("speak-replies").parentElement.querySelector("b").textContent = "Spoken replies unavailable on this device";
}

const hudCaptionsToggle = byId("hud-captions-toggle");
if (hudCaptionsToggle) {
  hudCaptionsToggle.checked = get("hudCaptions") !== "0";
  hudCaptionsToggle.onchange = () => save("hudCaptions", hudCaptionsToggle.checked ? "1" : "0");
}

const ttsEngine = byId("tts-engine");
if (ttsEngine) {
  ttsEngine.value = get("ttsEngine") || "system";
  ttsEngine.onchange = () => save("ttsEngine", ttsEngine.value);
}

const ttsVoice = byId("tts-voice");
if (ttsVoice) {
  ttsVoice.value = get("ttsVoice") || "";
  ttsVoice.oninput = () => save("ttsVoice", ttsVoice.value);
}

const ttsStyle = byId("tts-style");
if (ttsStyle) {
  ttsStyle.value = get("ttsStyle") || "";
  ttsStyle.oninput = () => save("ttsStyle", ttsStyle.value);
}

const ttsSpeed = byId("tts-speed");
if (ttsSpeed) {
  ttsSpeed.value = get("ttsSpeed") || "1.0";
  ttsSpeed.onchange = () => save("ttsSpeed", ttsSpeed.value);
}

const modelOverride = byId("model-override");
if (modelOverride) {
  modelOverride.value = get("modelOverride") || "";
  modelOverride.oninput = () => save("modelOverride", modelOverride.value);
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
  voiceMode.onchange = () => save("voiceMode", voiceMode.value);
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
provider.onchange = () => {
  save("model", provider.selectedOptions[0].dataset.model);
  save("provider", provider.value);
  showProvider();
};
engine.onchange = () => save("engine", engine.value);

async function load() {
  refresh.disabled = true;
  byId("report").textContent = "Checking this device…";
  try {
    if (!invoke) throw Error("Open Settings in the desktop app.");
    const [report, voiceList, liveList] = await Promise.all([
      invoke("doctor"),
      invoke("voice_engines"),
      invoke("live_providers"),
    ]);
    const { providers, checks } = report;
    const engines = Array.isArray(voiceList) ? voiceList : report.voice_engines;
    provider.replaceChildren();
    for (const item of providers) {
      const option = new Option(item.id, item.id);
      option.dataset.model = item.default_model;
      option.disabled = !item.available;
      provider.add(option);
    }
    const choice = providers.find(p => p.id === (get("provider") || "demo") && p.available)
      || providers.find(p => p.available);
    provider.value = choice?.id || "";
    showProvider();
    const providerDefaults = {
      ollama: { api: "openai_compatible", endpoint: "http://127.0.0.1:11434/v1/chat/completions", model: "llama3.2", keyEnv: "" },
      blazr: { api: "openai_compatible", endpoint: "http://127.0.0.1:8080/v1/chat/completions", model: "default", keyEnv: "" },
      openai: { api: "openai_compatible", endpoint: "https://api.openai.com/v1/chat/completions", model: "gpt-4o-mini", keyEnv: "OPENAI_API_KEY" },
      openrouter: { api: "openai_compatible", endpoint: "https://openrouter.ai/api/v1/chat/completions", model: "openai/gpt-4o-mini", keyEnv: "OPENROUTER_API_KEY" },
      gemini: { api: "gemini", endpoint: "https://generativelanguage.googleapis.com/v1beta/models", model: "gemini-2.5-flash", keyEnv: "GEMINI_API_KEY" },
      anthropic: { api: "anthropic", endpoint: "https://api.anthropic.com/v1/messages", model: "claude-sonnet-4-5", keyEnv: "ANTHROPIC_API_KEY" },
    };
    byId("providers").replaceChildren(...providers.map(p => {
      const detail = p.source ? `${p.source} · ${p.default_model}` : p.default_model;
      const r = row(p.id, detail, p.available ? "Ready" : "Unavailable", p.available);
      r.classList.add("provider-item");
      r.title = `Click to configure ${p.id}`;
      r.onclick = () => {
        const defaults = providerDefaults[p.id];
        byId("cfg-id").value = p.id;
        if (defaults) {
          byId("cfg-api").value = defaults.api;
          byId("cfg-endpoint").value = defaults.endpoint;
          byId("cfg-model").value = p.default_model || defaults.model;
          byId("cfg-key-env").value = defaults.keyEnv;
        } else {
          byId("cfg-model").value = p.default_model || "";
        }
        const form = byId("provider-form");
        if (form) form.scrollIntoView({ behavior: "smooth", block: "center" });
      };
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
    }
    byId("engines").replaceChildren(...engines.map(e =>
      row(e.id, e.detail, e.available ? "Ready" : "Unavailable", e.available)));
    byId("checks").replaceChildren(...checks.map(c => {
      const r = row(c.name, c.detail, c.status, c.status === "ok");
      if (c.settings_uri) {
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
            if (small) small.textContent = String(err);
          }
        };
        r.append(btn);
      }
      return r;
    }));
    const issues = checks.filter(c => c.status !== "ok").length;
    byId("health").textContent = issues ? issues + " to review" : "All clear";
    byId("report").textContent = report.host_os + " · " + report.backend;

    const permChecks = checks.filter(
      c => !c.name.toLowerCase().includes("ocr") && !c.name.toLowerCase().includes("whisper")
    );
    const missingPerms = permChecks.filter(c => c.status !== "ok").length;
    const permOk = missingPerms === 0;

    const readyProvider = providers.find(p => p.id !== "demo" && p.available === true);
    const providerOk = Boolean(readyProvider);

    const ocrCheck = checks.find(c => c.name.toLowerCase().includes("ocr"));
    const ocrOk = ocrCheck?.status === "ok";

    const whisperCheck = checks.find(c => c.name.toLowerCase().includes("whisper"));
    const whisperVoice = engines.find(e => e.id === "axp-voice");
    const whisperOk = whisperCheck?.status === "ok" || whisperVoice?.available === true;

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
      "Local OCR (6.2 MB)",
      ocrOk ? "Local OCR models installed" : "Offline screen text recognition",
      ocrOk ? "Ready" : "Not installed",
      ocrOk
    );
    if (!ocrOk) {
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
          const small = ocrRow.querySelector("small");
          if (small) small.textContent = String(err);
        }
      };
      ocrRow.append(btn);
    }
    setupItems.push(ocrRow);

    const whisperRow = row(
      "Local Offline Whisper (~151 MB)",
      whisperOk ? "Local Whisper voice model ready" : "Offline speech-to-text transcription",
      whisperOk ? "Ready" : "Not installed",
      whisperOk
    );
    if (!whisperOk) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "open-settings-btn";
      btn.disabled = installingWhisper;
      btn.textContent = installingWhisper ? "Downloading…" : "Install Local Whisper (~151 MB)";
      btn.onclick = () => runInstallWhisper(btn, whisperRow.querySelector("small"));
      whisperRow.append(btn);
    }
    setupItems.push(whisperRow);

    const checklistEl = byId("setup-checklist");
    if (checklistEl) checklistEl.replaceChildren(...setupItems);

    const readyCount = [permOk, providerOk, ocrOk, whisperOk].filter(Boolean).length;
    const remainingCount = 4 - readyCount;
    const summaryEl = byId("setup-summary");
    if (summaryEl) {
      summaryEl.textContent = remainingCount === 0
        ? "All 4 steps ready — you're good to go!"
        : `${readyCount} of 4 ready — ${remainingCount} step${remainingCount === 1 ? "" : "s"} remaining`;
    }
    const navBadge = byId("setup-nav-badge");
    if (navBadge) {
      navBadge.textContent = remainingCount > 0 ? `${remainingCount} left` : "";
      navBadge.classList.toggle("hidden", remainingCount === 0);
    }
    const quickSetupStatus = byId("setup-quick-status");
    if (quickSetupStatus) {
      quickSetupStatus.textContent = remainingCount === 0 ? "All 4 ready ✓" : `${readyCount} of 4 ready`;
    }

    const voiceWhisperBtn = byId("install-whisper-btn");
    const voiceWhisperStatus = byId("whisper-install-status");
    if (voiceWhisperBtn) {
      if (installingWhisper) {
        voiceWhisperBtn.disabled = true;
        voiceWhisperBtn.textContent = "Downloading…";
      } else if (whisperOk) {
        voiceWhisperBtn.disabled = true;
        voiceWhisperBtn.textContent = "Installed";
        if (voiceWhisperStatus && !voiceWhisperStatus.textContent) {
          voiceWhisperStatus.textContent = "Local Whisper is ready.";
        }
      } else {
        voiceWhisperBtn.disabled = false;
        voiceWhisperBtn.textContent = "Install Local Whisper (~151 MB)";
      }
    }
  } catch (err) {
    byId("report").textContent = String(err);
    byId("health").textContent = "Retry checks";
    byId("current-provider").textContent = "Unavailable";
  } finally {
    refresh.disabled = false;
  }
}
byId("test-provider").onclick = async () => {
  const status = byId("test-status");
  if (!invoke || !provider.value) return;
  status.textContent = "Testing…";
  try {
    const ms = await invoke("test_provider", { provider: provider.value });
    status.textContent = `OK (${ms} ms)`;
  } catch (err) {
    status.textContent = String(err);
  }
};

const fetchModelsBtn = byId("fetch-models-btn");
if (fetchModelsBtn) {
  fetchModelsBtn.onclick = async () => {
    const status = byId("model-fetch-status");
    const list = byId("model-suggestions");
    if (!invoke || !provider.value) return;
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
          : "No models returned by endpoint";
      }
    } catch (err) {
      if (status) status.textContent = String(err);
    } finally {
      fetchModelsBtn.disabled = false;
    }
  };
}

byId("provider-form").onsubmit = async (ev) => {
  ev.preventDefault();
  const status = byId("save-status");
  if (!invoke) return;
  const id = byId("cfg-id").value.trim();
  const api = byId("cfg-api").value;
  const endpointUrl = byId("cfg-endpoint").value.trim();
  const defaultModel = byId("cfg-model").value.trim();
  const apiKeyEnv = byId("cfg-key-env").value.trim();
  const secretInput = byId("api-key");
  const secret = secretInput.value;
  status.textContent = "Saving…";
  try {
    if (secret.trim() && !apiKeyEnv) {
      throw new Error("API Key Env Var is required to store a secret.");
    }
    await invoke("save_provider_config", {
      id,
      api,
      endpointUrl,
      defaultModel,
      apiKeyEnv: apiKeyEnv || null,
    });
    if (secret.trim()) {
      await invoke("save_credential_cmd", { envName: apiKeyEnv, secret });
    }

    secretInput.value = "";
    status.textContent = "Saved";
    await load();
  } catch (err) {
    secretInput.value = "";
    status.textContent = String(err);
  }
};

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
      secretInput.value = "";
      status.textContent = String(err);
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

if (localStorage.getItem("gliderun.onboarded") !== "1") {
  show("setup");
}

refresh.onclick = load;
load();
