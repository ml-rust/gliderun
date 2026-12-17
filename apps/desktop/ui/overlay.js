const listen = window.__TAURI__?.event?.listen;
const hud = document.getElementById("hud");
const hudText = document.getElementById("hud-text");
const hudChip = document.getElementById("hud-chip");
const hudCaption = document.getElementById("hud-caption");
const hudCaptionText = document.getElementById("hud-caption-text") || hudCaption;

let hideTimer = null;
let hudHideTimer = null;

function hudCaptionsEnabled() {
  return localStorage.getItem("gliderun.hudCaptions") !== "0";
}

function clearHud() {
  clearTimeout(hudHideTimer);
  hudChip.textContent = "";
  hudCaptionText.textContent = "";
  hudChip.classList.add("hidden");
  hudCaption.classList.add("hidden");
}

function showHud(status, caption) {
  if (!hudCaptionsEnabled()) {
    clearHud();
    return;
  }
  const cleanStatus = typeof status === "string" ? status.trim() : "";
  const cleanCaption = typeof caption === "string" ? caption.trim() : "";
  if (!cleanStatus && !cleanCaption) {
    clearHud();
    return;
  }
  if (cleanStatus) {
    hudChip.textContent = cleanStatus;
    hudChip.classList.remove("hidden");
  } else {
    hudChip.textContent = "";
    hudChip.classList.add("hidden");
  }
  if (cleanCaption) {
    hudCaptionText.textContent = cleanCaption;
    hudCaption.classList.remove("hidden");
  } else {
    hudCaptionText.textContent = "";
    hudCaption.classList.add("hidden");
  }
  clearTimeout(hudHideTimer);
  hudHideTimer = setTimeout(clearHud, 6000);
}

function showMessage(text, click) {
  if (!text) {
    hud.classList.add("hidden");
    return;
  }
  hud.toggleAttribute("data-click", Boolean(click));
  hudText.textContent = text;
  hud.classList.remove("hidden");
  clearTimeout(hideTimer);
  hideTimer = setTimeout(() => {
    hud.classList.add("hidden");
  }, 4500);
}

if (listen) {
  listen("gliderun://overlay", (event) => {
    const payload = event.payload || {};
    if (payload.kind === "hud") {
      if (payload.clear) {
        clearHud();
        return;
      }
      showHud(payload.status || "", payload.caption || "");
      return;
    }
    if (payload.clear) {
      clearTimeout(hideTimer);
      hud.classList.add("hidden");
      clearHud();
      return;
    }
    showMessage(payload.text || "", payload.click);
  });
}
