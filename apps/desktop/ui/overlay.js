const listen = window.__TAURI__?.event?.listen;
const hud = document.getElementById("hud");
const hudStack = document.getElementById("hud-stack");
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

function isActiveHudStatus(status) {
  const s = (status || "").trim().toLowerCase();
  return (
    s.startsWith("listening") ||
    s.startsWith("thinking") ||
    s.startsWith("working") ||
    s.startsWith("confirm") ||
    s.startsWith("waiting") ||
    s.startsWith("replying")
  );
}

function showHud(status, caption, anchor) {
  if (hudStack) {
    const isBelow = anchor === "below";
    hudStack.classList.toggle("below", isBelow);
    hudStack.classList.toggle("above", !isBelow);
  }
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
  if (!isActiveHudStatus(cleanStatus)) {
    hudHideTimer = setTimeout(clearHud, 6000);
  }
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
  listen("hud-anchor", (event) => {
    const anchor = event.payload === "below" ? "below" : "above";
    hudStack.classList.toggle("below", anchor === "below");
    hudStack.classList.toggle("above", anchor !== "below");
  });

  listen("gliderun://overlay", (event) => {
    const payload = event.payload || {};
    if (payload.kind === "hud") {
      if (payload.clear) {
        clearHud();
        return;
      }
      showHud(payload.status || "", payload.caption || "", payload.anchor || "above");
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
