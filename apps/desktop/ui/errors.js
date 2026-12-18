window.formatUserError = function formatUserError(
  err,
  fallback = "Something went wrong. Please try again.",
) {
  console.error("[gliderun]", err);

  let name = "";
  let raw = "";
  try {
    if (err && typeof err === "object") {
      if (typeof err.name === "string") name = err.name;
      if (typeof err.message === "string") raw = err.message;
      else if (typeof err.error === "string") raw = err.error;
    } else if (typeof err === "string") {
      raw = err;
    } else if (err != null) {
      raw = String(err);
    }
  } catch {
    raw = "";
  }
  if (raw === "[object Object]") raw = "";

  if (
    name === "NotAllowedError" ||
    name === "PermissionDeniedError" ||
    name === "SecurityError"
  ) {
    return "Permission denied. Allow access in your system settings and try again.";
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError") {
    return "No audio input device was found. Connect a microphone and try again.";
  }
  if (name === "NotReadableError" || name === "TrackStartError") {
    return "Microphone is busy or unavailable. Close other apps using it and try again.";
  }
  if (name === "OverconstrainedError") {
    return "Your microphone doesn't support the requested audio settings.";
  }

  const runtimeNameRe =
    /^(TypeError|ReferenceError|SyntaxError|RangeError|URIError|EvalError)$/i;
  if (
    err instanceof TypeError ||
    err instanceof ReferenceError ||
    err instanceof SyntaxError ||
    err instanceof RangeError ||
    err instanceof URIError ||
    err instanceof EvalError ||
    runtimeNameRe.test(name) ||
    /^(TypeError|ReferenceError|SyntaxError|RangeError|URIError|EvalError):/i.test(
      raw,
    ) ||
    /(is not a function|is not defined|is not a constructor|is not iterable|Can't find variable:|Cannot read propert|Cannot destructure propert|undefined is not an object|null is not an object|Maximum call stack size exceeded|Converting circular structure)/i.test(
      raw,
    )
  ) {
    return fallback;
  }

  const cleaned = raw.replace(/^Error:\s*/i, "").replace(/\s+/g, " ").trim();
  return cleaned || fallback;
};
