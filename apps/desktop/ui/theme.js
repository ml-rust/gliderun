function syncTheme() {
  document.documentElement.dataset.theme = localStorage.getItem("gliderun.theme") || "system";
}
syncTheme();
window.addEventListener("storage", syncTheme);

const EDITABLE_INPUT_TYPES = new Set(["text", "url", "password", "number", "search"]);

window.addEventListener("contextmenu", (e) => {
  e.preventDefault();
  const invoke = window.__TAURI__?.core?.invoke;
  if (!invoke) return;

  const target = e.target instanceof Element ? e.target : null;
  const input = target?.closest("input, textarea");
  if (input instanceof HTMLTextAreaElement && !input.readOnly && !input.disabled) {
    void invoke("show_edit_context_menu").catch(() => {});
    return;
  }
  if (
    input instanceof HTMLInputElement &&
    !input.readOnly &&
    !input.disabled &&
    EDITABLE_INPUT_TYPES.has((input.type || "text").toLowerCase())
  ) {
    void invoke("show_edit_context_menu").catch(() => {});
    return;
  }

  if (window.getSelection()?.toString()?.trim()) {
    void invoke("show_copy_context_menu").catch(() => {});
    return;
  }

  if (document.getElementById("prompt-form")) {
    void invoke("show_pill_context_menu", {
      collapsed: document.body.classList.contains("compact"),
      running: document.body.dataset.running === "1",
      hasMessages: document.body.dataset.hasMessages === "1",
      annotationsActive: document.body.dataset.annotationsActive === "1",
    }).catch(() => {});
  }
});
