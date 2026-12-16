function syncTheme() {
  document.documentElement.dataset.theme = localStorage.getItem("gliderun.theme") || "system";
}
syncTheme();
window.addEventListener("storage", syncTheme);
