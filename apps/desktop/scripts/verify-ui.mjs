import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const DESKTOP_DIR = path.resolve(SCRIPT_DIR, "..");
const UI_DIR = path.join(DESKTOP_DIR, "ui");
const LIB_RS = path.join(DESKTOP_DIR, "src-tauri", "src", "lib.rs");
const CAPABILITIES_DEFAULT = path.join(DESKTOP_DIR, "src-tauri", "capabilities", "default.json");
const SVG_NS = "http://www.w3.org/2000/svg";

function readText(filePath) {
  return fs.readFileSync(filePath, "utf8");
}

function stripJsComments(source) {
  let out = "";
  let i = 0;
  const len = source.length;

  while (i < len) {
    const ch = source[i];
    if (ch === '"' || ch === "'" || ch === "`") {
      const quote = ch;
      out += ch;
      i += 1;
      while (i < len) {
        const cur = source[i];
        out += cur;
        if (cur === "\\" && i + 1 < len) {
          i += 1;
          out += source[i];
        } else if (cur === quote) {
          i += 1;
          break;
        }
        i += 1;
      }
    } else if (ch === "/" && i + 1 < len && source[i + 1] === "/") {
      while (i < len && source[i] !== "\n") {
        i += 1;
      }
    } else if (ch === "/" && i + 1 < len && source[i + 1] === "*") {
      i += 2;
      while (i + 1 < len && !(source[i] === "*" && source[i + 1] === "/")) {
        i += 1;
      }
      i += 2;
    } else {
      out += ch;
      i += 1;
    }
  }

  return out;
}

function extractHtmlIds(html) {
  const ids = new Set();
  const re = /\bid="([^"]+)"/g;
  let match;
  while ((match = re.exec(html)) !== null) {
    ids.add(match[1]);
  }
  return ids;
}

function extractLiteralDomIds(jsSource) {
  const stripped = stripJsComments(jsSource);
  const ids = new Set();
  const re = /\b(?:byId|document\.getElementById)\(\s*(["'])([^"']+)\1\s*\)/g;
  let match;
  while ((match = re.exec(stripped)) !== null) {
    ids.add(match[2]);
  }
  return ids;
}

function extractLiteralInvokes(jsSource) {
  const stripped = stripJsComments(jsSource);
  const commands = new Set();
  const re = /\binvoke\(\s*(["'])([^"']+)\1/g;
  let match;
  while ((match = re.exec(stripped)) !== null) {
    commands.add(match[2]);
  }
  return commands;
}

function extractRegisteredCommands(libRsSource) {
  const blockMatch = libRsSource.match(/tauri::generate_handler!\[([\s\S]*?)\]/);
  assert.ok(blockMatch, "Could not locate tauri::generate_handler![...] in src-tauri/src/lib.rs");

  const commands = new Set();
  for (const rawLine of blockMatch[1].split("\n")) {
    const cleaned = rawLine.replace(/\/\/.*$/, "").trim().replace(/,$/, "").trim();
    if (cleaned) {
      // Commands are registered by path (`state::doctor`) but invoked by name (`doctor`).
      commands.add(cleaned.split("::").pop());
    }
  }
  assert.ok(commands.size > 0, "Parsed empty tauri::generate_handler! command list");
  return commands;
}

function checkDomIdContracts() {
  const pairs = [
    ["settings.js", "settings.html"],
    ["app.js", "index.html"],
  ];

  const summaries = [];
  for (const [jsName, htmlName] of pairs) {
    const jsIds = extractLiteralDomIds(readText(path.join(UI_DIR, jsName)));
    const htmlIds = extractHtmlIds(readText(path.join(UI_DIR, htmlName)));
    const missing = [...jsIds].filter((id) => !htmlIds.has(id)).sort();

    assert.equal(
      missing.length,
      0,
      `Missing DOM IDs referenced by ${jsName} in ${htmlName}: ${missing.join(", ")}`
    );
    summaries.push(`${jsName}->${htmlName} (${jsIds.size} IDs)`);
  }

  const requiredSettingsIds = [
    "capture",
    "capture-preview-img",
    "capture-monitors-grid",
    "capture-windows-grid",
    "capture-window-search",
  ];
  const settingsHtmlIds = extractHtmlIds(readText(path.join(UI_DIR, "settings.html")));
  const missingSettings = requiredSettingsIds.filter((id) => !settingsHtmlIds.has(id));
  assert.equal(
    missingSettings.length,
    0,
    `Missing required capture DOM IDs in settings.html: ${missingSettings.join(", ")}`
  );

  const indexHtmlIds = extractHtmlIds(readText(path.join(UI_DIR, "index.html")));
  assert.ok(indexHtmlIds.has("target-pill"), "Missing required #target-pill in index.html");

  return summaries.join(", ");
}

function checkTauriIpcContracts() {
  const registered = extractRegisteredCommands(readText(LIB_RS));
  const requiredCommands = [
    "annotations_ready",
    "list_capture_targets",
    "capture_target_preview",
    "take_pending_settings_tab",
    "open_settings_tab",
    "sync_tray_mode",
    "get_boot_id",
    "show_mode_menu",
  ];
  const missingRequired = requiredCommands.filter((cmd) => !registered.has(cmd));
  assert.equal(
    missingRequired.length,
    0,
    `Missing required Tauri commands in generate_handler![]: ${missingRequired.join(", ")}`
  );

  const files = ["settings.js", "app.js"];
  let totalUnique = new Set();

  const summaries = [];
  for (const jsName of files) {
    const invoked = extractLiteralInvokes(readText(path.join(UI_DIR, jsName)));
    const missing = [...invoked].filter((cmd) => !registered.has(cmd)).sort();

    assert.equal(
      missing.length,
      0,
      `Unregistered Tauri commands invoked by ${jsName}: ${missing.join(", ")}`
    );
    for (const cmd of invoked) {
      totalUnique.add(cmd);
    }
    summaries.push(`${jsName} (${invoked.size})`);
  }

  return `${summaries.join(", ")} -> ${registered.size} registered (${totalUnique.size} unique used)`;
}

function checkCapabilities() {
  const caps = JSON.parse(readText(CAPABILITIES_DEFAULT));
  assert.ok(
    Array.isArray(caps.windows) && caps.windows.includes("annotations-*"),
    "capabilities/default.json windows must include \"annotations-*\""
  );
  return "annotations-* capability present";
}

async function checkAnnotationsSandbox() {
  const source = readText(path.join(UI_DIR, "annotations.js"));
  let innerHtmlWrites = 0;
  let nextTimerId = 1;
  const activeTimers = new Map();
  const clearedTimerIds = new Set();
  const listeners = new Map();

  function createMockNode(tagName, namespaceURI = null) {
    const node = {
      tagName,
      namespaceURI,
      attributes: new Map(),
      children: [],
      parentNode: null,
      textContent: "",
      setAttribute(name, value) {
        this.attributes.set(name, String(value));
      },
      getAttribute(name) {
        return this.attributes.has(name) ? this.attributes.get(name) : null;
      },
      appendChild(child) {
        if (child.parentNode) {
          child.remove();
        }
        child.parentNode = this;
        this.children.push(child);
        return child;
      },
      remove() {
        if (!this.parentNode) return;
        const idx = this.parentNode.children.indexOf(this);
        if (idx !== -1) {
          this.parentNode.children.splice(idx, 1);
        }
        this.parentNode = null;
      },
      getBBox() {
        return { width: this.textContent.length * 8, height: 16 };
      },
    };

    Object.defineProperty(node, "innerHTML", {
      enumerable: true,
      get() {
        return "";
      },
      set() {
        innerHtmlWrites += 1;
      },
    });

    return node;
  }

  const itemsLayer = createMockNode("g", SVG_NS);
  itemsLayer.setAttribute("id", "ann-items");

  const mockDocument = {
    getElementById(id) {
      return id === "ann-items" ? itemsLayer : null;
    },
    createElementNS(ns, tag) {
      return createMockNode(tag, ns);
    },
  };

  let resolveListenAnnotation;
  let resolveListenClear;
  const invokeCalls = [];
  const mockWindow = {
    __TAURI__: {
      core: {
        invoke(cmd) {
          invokeCalls.push({ cmd });
          return Promise.resolve();
        },
      },
      event: {
        listen(eventName, handler) {
          listeners.set(eventName, handler);
          return new Promise((resolve) => {
            const unlisten = () => {
              listeners.delete(eventName);
            };
            if (eventName === "gliderun://annotation") {
              resolveListenAnnotation = () => resolve(unlisten);
            } else if (eventName === "gliderun://annotations-clear") {
              resolveListenClear = () => resolve(unlisten);
            } else {
              resolve(unlisten);
            }
          });
        },
      },
    },
  };

  const sandbox = {
    document: mockDocument,
    window: mockWindow,
    console,
    Promise,
    setTimeout(fn, delay) {
      const id = nextTimerId++;
      activeTimers.set(id, { fn, delay });
      return id;
    },
    clearTimeout(id) {
      if (id === null || id === undefined) return;
      clearedTimerIds.add(id);
      activeTimers.delete(id);
    },
    Map,
    Object,
    String,
    Number,
    Math,
  };

  vm.runInNewContext(source, sandbox, { filename: "annotations.js" });

  assert.ok(listeners.has("gliderun://annotation"), "Missing listener for gliderun://annotation");
  assert.ok(
    listeners.has("gliderun://annotations-clear"),
    "Missing listener for gliderun://annotations-clear"
  );
  assert.equal(
    invokeCalls.length,
    0,
    "annotations_ready must not be invoked before both listen calls resolve"
  );
  resolveListenAnnotation();
  await Promise.resolve();
  assert.equal(
    invokeCalls.length,
    0,
    "annotations_ready must not be invoked before gliderun://annotations-clear resolves"
  );
  resolveListenClear();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(invokeCalls.length, 1, "Expected exactly 1 invoke call after both listeners resolve");
  assert.equal(invokeCalls[0].cmd, "annotations_ready", "Expected annotations_ready invoke call");

  const emitAnnotation = (payload) => listeners.get("gliderun://annotation")({ payload });
  const emitClear = () => listeners.get("gliderun://annotations-clear")({});

  function findGroup(id) {
    return itemsLayer.children.find((node) => node.getAttribute("data-id") === id);
  }

  function assertLabel(group, expectedText) {
    const labelGroup = group.children.find((c) => c.getAttribute("class") === "ann-label");
    assert.ok(labelGroup, `Missing .ann-label in group ${group.getAttribute("data-id")}`);
    assert.equal(labelGroup.namespaceURI, SVG_NS);
    assert.equal(labelGroup.children.length, 2, "Label group should have rect + text");
    const [bg, labelText] = labelGroup.children;
    assert.equal(bg.tagName, "rect");
    assert.equal(bg.getAttribute("class"), "ann-label-bg");
    assert.equal(bg.getAttribute("height"), "24");
    assert.equal(labelText.tagName, "text");
    assert.equal(labelText.getAttribute("class"), "ann-label-text");
    assert.equal(labelText.textContent, expectedText);
  }

  // Emit all 6 shapes with labels.
  emitAnnotation({ id: "p1", shape: "point", x: 100, y: 200, label: "Click here", ttl_ms: 500 });
  emitAnnotation({
    id: "c1",
    shape: "circle",
    x: 300,
    y: 150,
    width: 80,
    height: 60,
    label: "Target area",
    ttl_ms: 1500,
  });
  emitAnnotation({
    id: "b1",
    shape: "box",
    x: 50,
    y: 60,
    width: 140,
    height: 50,
    label: "Input box",
  });
  emitAnnotation({
    id: "h1",
    shape: "highlight",
    x: 20,
    y: 10,
    width: 200,
    height: 40,
    label: "Read this",
  });
  emitAnnotation({
    id: "a1",
    shape: "arrow",
    x: 10,
    y: 20,
    to_x: 110,
    to_y: 120,
    label: "Drag here",
  });
  emitAnnotation({
    id: "s1",
    shape: "step",
    x: 400,
    y: 300,
    step_number: 3,
    label: "Press Save",
  });

  assert.equal(itemsLayer.children.length, 6, "Expected 6 rendered annotation groups");
  assert.equal(activeTimers.size, 2, "Expected 2 active TTL timers (p1 and c1)");

  // Verify every created element uses the SVG namespace.
  const walkNodes = (node, fn) => {
    fn(node);
    for (const child of node.children) walkNodes(child, fn);
  };
  walkNodes(itemsLayer, (node) => {
    assert.equal(node.namespaceURI, SVG_NS, `Element <${node.tagName}> missing SVG namespace`);
  });

  // 1. point
  const p1 = findGroup("p1");
  assert.equal(p1.getAttribute("data-shape"), "point");
  assert.equal(p1.children.length, 3, "point should have ring + core + label");
  assert.equal(p1.children[0].tagName, "circle");
  assert.equal(p1.children[0].getAttribute("cx"), "100");
  assert.equal(p1.children[0].getAttribute("cy"), "200");
  assert.equal(p1.children[0].getAttribute("r"), "14");
  assert.equal(p1.children[1].tagName, "circle");
  assert.equal(p1.children[1].getAttribute("r"), "5");
  assertLabel(p1, "Click here");

  // 2. circle
  const c1 = findGroup("c1");
  assert.equal(c1.getAttribute("data-shape"), "circle");
  assert.equal(c1.children.length, 2, "circle should have ellipse + label");
  assert.equal(c1.children[0].tagName, "ellipse");
  assert.equal(c1.children[0].getAttribute("cx"), "300");
  assert.equal(c1.children[0].getAttribute("cy"), "150");
  assert.equal(c1.children[0].getAttribute("rx"), "40");
  assert.equal(c1.children[0].getAttribute("ry"), "30");
  assertLabel(c1, "Target area");

  // 3. box
  const b1 = findGroup("b1");
  assert.equal(b1.getAttribute("data-shape"), "box");
  assert.equal(b1.children.length, 2, "box should have rect + label");
  assert.equal(b1.children[0].tagName, "rect");
  assert.equal(b1.children[0].getAttribute("class"), "ann-box ann-glow");
  assert.equal(b1.children[0].getAttribute("width"), "140");
  assert.equal(b1.children[0].getAttribute("height"), "50");
  assertLabel(b1, "Input box");

  // 4. highlight
  const h1 = findGroup("h1");
  assert.equal(h1.getAttribute("data-shape"), "highlight");
  assert.equal(h1.children.length, 2, "highlight should have rect + label");
  assert.equal(h1.children[0].tagName, "rect");
  assert.equal(h1.children[0].getAttribute("class"), "ann-highlight");
  assert.equal(h1.children[0].getAttribute("width"), "200");
  assert.equal(h1.children[0].getAttribute("height"), "40");
  assertLabel(h1, "Read this");

  // 5. arrow
  const a1 = findGroup("a1");
  assert.equal(a1.getAttribute("data-shape"), "arrow");
  assert.equal(a1.children.length, 2, "arrow should have line + label");
  assert.equal(a1.children[0].tagName, "line");
  assert.equal(a1.children[0].getAttribute("x1"), "10");
  assert.equal(a1.children[0].getAttribute("y1"), "20");
  assert.equal(a1.children[0].getAttribute("x2"), "110");
  assert.equal(a1.children[0].getAttribute("y2"), "120");
  assert.equal(a1.children[0].getAttribute("marker-end"), "url(#ann-arrowhead)");
  assertLabel(a1, "Drag here");

  // 6. step
  const s1 = findGroup("s1");
  assert.equal(s1.getAttribute("data-shape"), "step");
  assert.equal(s1.children.length, 3, "step should have circle + text + label");
  assert.equal(s1.children[0].tagName, "circle");
  assert.equal(s1.children[0].getAttribute("r"), "14");
  assert.equal(s1.children[1].tagName, "text");
  assert.equal(s1.children[1].getAttribute("class"), "ann-step-number");
  assert.equal(s1.children[1].textContent, "3");
  assertLabel(s1, "Press Save");

  // Replace existing id -> old timer cleared, node count stays 6.
  const [[firstTimerId]] = activeTimers.entries();
  emitAnnotation({ id: "p1", shape: "point", x: 105, y: 205, label: "Updated", ttl_ms: 800 });
  assert.equal(itemsLayer.children.length, 6, "Replacing id must not duplicate DOM groups");
  assert.ok(clearedTimerIds.has(firstTimerId), "Replacing id must clear previous timer");
  assert.equal(activeTimers.size, 2, "Active timer count should remain 2 after replacing p1");
  assertLabel(findGroup("p1"), "Updated");

  // Trigger TTL expiry on updated p1 timer.
  const p1TimerEntry = [...activeTimers.entries()].find(([, t]) => t.delay === 800);
  assert.ok(p1TimerEntry, "Expected replacement p1 timer with 800ms delay");
  p1TimerEntry[1].fn();
  assert.equal(findGroup("p1"), undefined, "Expired p1 annotation should be removed");
  assert.equal(itemsLayer.children.length, 5, "Expected 5 groups after p1 TTL expiry");
  assert.equal(activeTimers.size, 1, "Expected 1 remaining active timer after p1 TTL expiry");

  // Emit clear event -> all remaining nodes removed and timers cleared.
  emitClear();
  assert.equal(itemsLayer.children.length, 0, "Expected 0 groups after gliderun://annotations-clear");
  assert.equal(activeTimers.size, 0, "Expected 0 active timers after gliderun://annotations-clear");
  assert.equal(innerHtmlWrites, 0, `Expected 0 innerHTML writes, saw ${innerHtmlWrites}`);

  return "6 shapes + label + replace + TTL expiry + clear + 0 innerHTML writes";
}

try {
  const domSummary = checkDomIdContracts();
  const ipcSummary = checkTauriIpcContracts();
  const capsSummary = checkCapabilities();
  const svgSummary = await checkAnnotationsSandbox();
  console.log(`PASS [DOM IDs]: ${domSummary}`);
  console.log(`PASS [Tauri IPC]: ${ipcSummary}`);
  console.log(`PASS [Capabilities]: ${capsSummary}`);
  console.log(`PASS [annotations.js SVG]: ${svgSummary}`);
} catch (err) {
  console.error(`FAIL: ${err?.message || err}`);
  process.exit(1);
}
