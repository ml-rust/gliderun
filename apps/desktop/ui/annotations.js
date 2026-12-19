(() => {
  const SVG_NS = "http://www.w3.org/2000/svg";
  const listen = window.__TAURI__?.event?.listen;
  const itemsLayer = document.getElementById("ann-items");

  if (!itemsLayer) return;

  const entries = new Map();
  let nextGeneratedId = 1;

  function el(tag, attrs = {}) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [key, value] of Object.entries(attrs)) {
      if (value !== null && value !== undefined) {
        node.setAttribute(key, String(value));
      }
    }
    return node;
  }

  function finiteNumber(value, fallback = 0) {
    return typeof value === "number" && Number.isFinite(value) ? value : fallback;
  }

  function positiveNumber(value, fallback) {
    return typeof value === "number" && Number.isFinite(value) && value > 0
      ? value
      : fallback;
  }

  function appendLabel(group, text, x, y, align = "start") {
    const clean = typeof text === "string" ? text.trim() : "";
    if (!clean) return;

    const labelGroup = el("g", { class: "ann-label" });
    const bg = el("rect", { class: "ann-label-bg", rx: 6, ry: 6 });
    const labelText = el("text", {
      class: "ann-label-text",
      x: 0,
      y: 0,
      "dominant-baseline": "central",
    });
    labelText.textContent = clean;
    labelGroup.appendChild(bg);
    labelGroup.appendChild(labelText);
    group.appendChild(labelGroup);

    const padX = 8;
    const height = 24;
    let width = Math.max(28, clean.length * 7.2 + padX * 2);
    try {
      const box = labelText.getBBox();
      if (box && box.width > 0) {
        width = box.width + padX * 2;
      }
    } catch {
      // Fallback estimate already set above.
    }

    let rectX = x;
    if (align === "middle") rectX = x - width / 2;
    else if (align === "end") rectX = x - width;

    const rectY = y - height / 2;
    bg.setAttribute("x", String(rectX));
    bg.setAttribute("y", String(rectY));
    bg.setAttribute("width", String(width));
    bg.setAttribute("height", String(height));
    labelText.setAttribute("x", String(rectX + padX));
    labelText.setAttribute("y", String(rectY + height / 2));
  }

  function removeAnnotation(id) {
    const entry = entries.get(id);
    if (!entry) return;
    clearTimeout(entry.timer);
    entry.node.remove();
    entries.delete(id);
  }

  function clearAnnotations() {
    for (const entry of entries.values()) {
      clearTimeout(entry.timer);
      entry.node.remove();
    }
    entries.clear();
  }

  function renderAnnotation(payload) {
    if (!payload || typeof payload !== "object") return;

    const rawId = typeof payload.id === "string" ? payload.id.trim() : "";
    const id = rawId || `ann-${nextGeneratedId++}`;
    const shape = typeof payload.shape === "string" ? payload.shape : "point";
    const x = finiteNumber(payload.x, 0);
    const y = finiteNumber(payload.y, 0);
    const width = positiveNumber(payload.width, 0);
    const height = positiveNumber(payload.height, 0);
    const toX = finiteNumber(payload.to_x, x);
    const toY = finiteNumber(payload.to_y, y);
    const label = typeof payload.label === "string" ? payload.label : null;
    const stepNumber =
      typeof payload.step_number === "number" && Number.isFinite(payload.step_number)
        ? payload.step_number
        : null;
    const ttlMs =
      typeof payload.ttl_ms === "number" && Number.isFinite(payload.ttl_ms) && payload.ttl_ms > 0
        ? payload.ttl_ms
        : null;

    // Replace any existing entry with the same id so timers and DOM nodes stay unique.
    removeAnnotation(id);

    const group = el("g", { class: "ann-group", "data-id": id, "data-shape": shape });
    itemsLayer.appendChild(group);

    switch (shape) {
      case "point": {
        group.appendChild(
          el("circle", {
            class: "ann-point-ring ann-glow",
            cx: x,
            cy: y,
            r: 14,
          })
        );
        group.appendChild(
          el("circle", {
            class: "ann-point-core",
            cx: x,
            cy: y,
            r: 5,
          })
        );
        if (label) {
          appendLabel(group, label, x + 20, y, "start");
        }
        break;
      }

      case "circle": {
        const rx = width > 0 ? width / 2 : 24;
        const ry = height > 0 ? height / 2 : rx;
        group.appendChild(
          el("ellipse", {
            class: "ann-circle ann-glow",
            cx: x,
            cy: y,
            rx,
            ry,
          })
        );
        if (label) {
          const labelY = y - ry - 18 >= 14 ? y - ry - 18 : y + ry + 18;
          appendLabel(group, label, x, labelY, "middle");
        }
        break;
      }

      case "box": {
        const w = width > 0 ? width : 120;
        const h = height > 0 ? height : 40;
        group.appendChild(
          el("rect", {
            class: "ann-box ann-glow",
            x,
            y,
            width: w,
            height: h,
            rx: 8,
            ry: 8,
          })
        );
        if (label) {
          const labelY = y - 18 >= 14 ? y - 18 : y + h + 18;
          appendLabel(group, label, x, labelY, "start");
        }
        break;
      }

      case "highlight": {
        const w = width > 0 ? width : 120;
        const h = height > 0 ? height : 32;
        group.appendChild(
          el("rect", {
            class: "ann-highlight",
            x,
            y,
            width: w,
            height: h,
            rx: 6,
            ry: 6,
          })
        );
        if (label) {
          const labelY = y - 18 >= 14 ? y - 18 : y + h + 18;
          appendLabel(group, label, x, labelY, "start");
        }
        break;
      }

      case "arrow": {
        let startX = x;
        let startY = y;
        let endX = toX;
        let endY = toY;
        const len = Math.hypot(endX - startX, endY - startY);
        if (len < 40) {
          const dx = width > 0 ? Math.max(width, 40) : 51;
          const dy = height > 0 ? Math.max(height, 40) : 51;
          startX = x - dx;
          startY = y - dy;
          endX = x;
          endY = y;
        }
        group.appendChild(
          el("line", {
            class: "ann-arrow-line ann-glow",
            x1: startX,
            y1: startY,
            x2: endX,
            y2: endY,
            "marker-end": "url(#ann-arrowhead)",
          })
        );
        if (label) {
          const midX = (startX + endX) / 2;
          const midY = (startY + endY) / 2;
          appendLabel(group, label, midX, midY - 26, "middle");
        }
        break;
      }

      case "step": {
        const radius = 14;
        group.appendChild(
          el("circle", {
            class: "ann-step-circle",
            cx: x,
            cy: y,
            r: radius,
          })
        );
        const textNode = el("text", {
          class: "ann-step-number",
          x,
          y,
          "text-anchor": "middle",
          "dominant-baseline": "central",
        });
        textNode.textContent = stepNumber !== null ? String(stepNumber) : "•";
        group.appendChild(textNode);
        if (label) {
          appendLabel(group, label, x + radius + 8, y, "start");
        }
        break;
      }

      default: {
        group.appendChild(
          el("circle", {
            class: "ann-point-ring ann-glow",
            cx: x,
            cy: y,
            r: 12,
          })
        );
        if (label) {
          appendLabel(group, label, x + 18, y, "start");
        }
        break;
      }
    }

    const timer =
      ttlMs !== null
        ? setTimeout(() => {
            removeAnnotation(id);
            if (entries.size === 0) {
              window.__TAURI__?.core?.invoke?.("annotations_empty")?.catch(() => {});
            }
          }, ttlMs)
        : null;

    entries.set(id, { node: group, timer });
  }

  if (listen) {
    Promise.all([
      listen("gliderun://annotation", (event) => {
        renderAnnotation(event?.payload);
      }),
      listen("gliderun://annotations-clear", () => {
        clearAnnotations();
      }),
    ])
      .then(() => {
        window.__TAURI__?.core?.invoke?.("annotations_ready")?.catch((err) => {
          console.error("[gliderun:annotations] ready failed:", err);
        });
      })
      .catch((err) => {
        console.error("[gliderun:annotations] listen failed:", err);
      });
  }
})();
