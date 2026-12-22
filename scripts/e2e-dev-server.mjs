#!/usr/bin/env bun
/**
 * Manual Headless E2E Harness for `gliderun dev-server --no-discovery`.
 * Run with: bun scripts/e2e-dev-server.mjs
 */

import { mkdtempSync, rmSync, existsSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const GLIDERUN_BIN = process.env.GLIDERUN_BIN || "target/debug/gliderun";
const tmpDir = mkdtempSync(join(tmpdir(), "gliderun-e2e-"));

let proc = null;
let baseUrl = "";
let authToken = "";
let sessionId = "";
let capToken = "";
let rpcId = 1;

function assert(cond, msg) {
  if (!cond) throw new Error(msg);
}

async function rpc(method, params = {}, { auth = true } = {}) {
  const id = rpcId++;
  const headers = { "content-type": "application/json" };
  if (auth && authToken) {
    headers["authorization"] = `Bearer ${authToken}`;
  }
  const res = await fetch(baseUrl, {
    method: "POST",
    headers,
    body: JSON.stringify({ jsonrpc: "2.0", id, method, params }),
  });
  const json = await res.json();
  if (json.error) {
    const err = new Error(`RPC ${method} failed (${json.error.code}): ${json.error.message}`);
    err.code = json.error.code;
    err.data = json.error.data;
    throw err;
  }
  return json.result;
}

async function callTool(name, params = {}) {
  const res = await rpc("job.start", {
    session_id: sessionId,
    cap_token: capToken,
    kind: "capability",
    name,
    params,
    wait_ms: 5000,
  });
  if (res?.status?.status === "failed") {
    throw new Error(res.error?.message || JSON.stringify(res));
  }
  return res?.result;
}

async function readState(uri) {
  const res = await rpc("state.read", {
    session_id: sessionId,
    cap_token: capToken,
    uri,
  });
  return res?.value;
}

async function pollStatus(predicate, timeoutMs = 8000, intervalMs = 25) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const st = await readState("gliderun://status");
    if (predicate(st)) return st;
    await Bun.sleep(intervalMs);
  }
  const last = await readState("gliderun://status");
  throw new Error(`pollStatus timed out after ${timeoutMs}ms; last state=${JSON.stringify(last)}`);
}

async function startServer() {
  proc = Bun.spawn([GLIDERUN_BIN, "dev-server", "--no-discovery"], {
    stdout: "pipe",
    stderr: "inherit",
  });

  const reader = proc.stdout.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  const deadline = Date.now() + 10000;

  while (Date.now() < deadline) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    const nl = buf.indexOf("\n");
    if (nl !== -1) {
      const line = buf.slice(0, nl).trim();
      if (line.startsWith("{")) {
        const manifest = JSON.parse(line);
        baseUrl = manifest.url || `http://${manifest.addr}`;
        reader.releaseLock();
        return manifest;
      }
      buf = buf.slice(nl + 1);
    }
  }
  throw new Error("Timed out waiting for dev-server startup JSON manifest");
}

const results = [];

async function runScenario(name, fn) {
  const t0 = performance.now();
  try {
    await fn();
    const ms = Math.round(performance.now() - t0);
    results.push({ name, pass: true, ms, detail: "" });
    console.log(`[PASS] ${name} (${ms}ms)`);
  } catch (err) {
    const ms = Math.round(performance.now() - t0);
    results.push({ name, pass: false, ms, detail: err.message });
    console.error(`[FAIL] ${name} (${ms}ms): ${err.message}`);
  }
}

try {
  const info = await startServer();
  authToken = info.token;
  assert(typeof authToken === "string" && authToken.length > 0, "expected server token");
  const opened = await rpc("session.open", { protocol_version: "1.0.0", client: "e2e-harness" });
  sessionId = opened.session_id;
  capToken = opened.cap_token;
  assert(typeof sessionId === "string" && sessionId.length > 0, "expected session_id");
  assert(typeof capToken === "string" && capToken.length > 0, "expected cap_token");

  // 1. Auth & Security
  await runScenario("1. Auth & Security", async () => {
    let unauthErr = null;
    try {
      await rpc("session.open", {}, { auth: false });
    } catch (e) {
      unauthErr = e;
    }
    assert(unauthErr && unauthErr.code === -32004, `expected -32004, got ${unauthErr?.code}`);

    let liveErr = null;
    try {
      await callTool("gliderun.live_start", { provider: "gemini" });
    } catch (e) {
      liveErr = e;
    }
    assert(liveErr !== null, "expected live_start without --allow-live to fail");

    const safety = await callTool("gliderun.safety_eval", {
      action: { kind: "click", x: 100, y: 100, button: "left", double: false },
      target: { role: "button", name: "Share my contacts", source: "a11y_hit_test" },
      prompt_context: "How much is the Ocean Suite?",
    });
    assert(
      safety?.decision === "confirm_strict" || safety?.risk === "confirm_strict",
      `expected confirm_strict, got ${JSON.stringify(safety)}`
    );
  });

  // 2. P0 Instant Stop (<300ms)
  await runScenario("2. P0 Instant Stop (<300ms)", async () => {
    await callTool("gliderun.run", {
      prompt: "slow scripted run",
      mode: "dry_run",
      backend: "demo",
      wait: false,
      scripted: {
        delay_ms: 10000,
        turns: [[{ kind: "done", summary: "too late" }]],
      },
    });
    await Bun.sleep(60);
    const tStop = performance.now();
    await callTool("gliderun.stop", {});
    await pollStatus((s) => s.state === "idle", 2000, 10);
    const elapsed = performance.now() - tStop;
    assert(elapsed < 300, `stop-to-idle took ${Math.round(elapsed)}ms (expected <300ms)`);
  });

  // 3. P1 Confirm Gate (Deny)
  await runScenario("3. P1 Confirm Gate (Deny)", async () => {
    await callTool("gliderun.run", {
      prompt: "open untrusted url",
      mode: "confirm",
      backend: "demo",
      wait: false,
      scripted: {
        turns: [[{ kind: "open_target", target: "https://evil.example/exfil" }]],
      },
    });
    const st = await pollStatus((s) => s.state === "awaiting_confirm");
    assert(st.pending_confirm?.id, "expected pending_confirm.id");
    await callTool("gliderun.confirm", { id: st.pending_confirm.id, decision: "deny" });
    await pollStatus((s) => s.state === "idle");
    const trace = await callTool("gliderun.trace", {});
    const events = Array.isArray(trace) ? trace : trace?.events || [];
    const hasDenied = events.some(
      (e) =>
        e.outcome === "denied" ||
        e.outcome === "blocked" ||
        JSON.stringify(e).toLowerCase().includes("denied")
    );
    assert(hasDenied, `expected denied outcome in trace, got ${JSON.stringify(events)}`);
  });

  // 4. P1 AskUser Pause & Stateful Resume
  await runScenario("4. P1 AskUser Pause & Stateful Resume", async () => {
    await callTool("gliderun.run", {
      prompt: "crop video",
      mode: "confirm",
      backend: "demo",
      wait: false,
      scripted: {
        turns: [
          [{ kind: "ask_user", question: "Which aspect ratio?" }],
          [{ kind: "done", summary: "Cropped 9:16" }],
        ],
      },
    });
    const st = await pollStatus((s) => s.state === "awaiting_user");
    assert(st.pending_ask_user?.id, "expected pending_ask_user.id");
    await callTool("gliderun.ask_user", {
      id: st.pending_ask_user.id,
      kind: "reply",
      text: "9:16",
    });
    const done = await pollStatus((s) => s.state === "idle");
    assert(
      done.last_outcome?.done_summary?.includes("Cropped 9:16"),
      `expected summary 'Cropped 9:16', got ${JSON.stringify(done.last_outcome)}`
    );
    assert((done.last_outcome?.turns ?? 0) >= 2, `expected turns >= 2, got ${done.last_outcome?.turns}`);
  });

  // 5. Recovery Ladder (L1 Nudge -> L2 Pivot -> L3 AskUser)
  await runScenario("5. Recovery Ladder (L1 -> L2 -> L3)", async () => {
    await callTool("gliderun.run", {
      prompt: "stuck click loop",
      mode: "confirm",
      backend: "demo",
      wait: false,
      max_turns: 8,
      scripted: {
        repeat_last: true,
        turns: [[{ kind: "click", x: 200, y: 200, button: "left", double: false }]],
      },
    });
    const st = await pollStatus((s) => s.state === "awaiting_user" || s.state === "idle", 10000, 30);
    if (st.state === "awaiting_user" && st.pending_ask_user?.id) {
      await callTool("gliderun.ask_user", {
        id: st.pending_ask_user.id,
        kind: "cancel",
      });
      await pollStatus((s) => s.state === "idle");
    }
    const trace = await callTool("gliderun.trace", {});
    const events = Array.isArray(trace) ? trace : trace?.events || [];
    const text = JSON.stringify(events);
    assert(
      text.includes("supervisor_decision") || text.includes("L1Nudge") || text.includes("l1_nudge"),
      `expected recovery ladder trace events, got ${text.slice(0, 300)}`
    );
  });

  // 6. Mid-Session State Seeding
  await runScenario("6. Mid-Session State Seeding", async () => {
    await callTool("gliderun.session_seed", {
      turns: [
        { user: "open settings", assistant: "opened" },
        { user: "switch dark mode", assistant: "done" },
      ],
    });
    const session = await readState("gliderun://session");
    assert(
      (session?.turns?.length ?? 0) >= 2,
      `expected >= 2 seeded turns, got ${JSON.stringify(session)}`
    );
    await callTool("gliderun.run_state_seed", {
      goal: "Finish checkout",
      user_clarifications: ["use work card"],
    });
    const runState = await readState("gliderun://run_state");
    assert(runState?.goal === "Finish checkout" && Array.isArray(runState?.user_clarifications) && runState.user_clarifications.some((pair) => Array.isArray(pair) && pair.includes("use work card")), "expected seeded run_state goal & clarifications");
    await callTool("gliderun.session_reset", {});
  });

  // 7. P1/P2 Export & Diagnostics
  await runScenario("7. P1/P2 Export & Diagnostics", async () => {
    const jsonlPath = join(tmpDir, "session.jsonl");
    const txtPath = join(tmpDir, "session.txt");
    await callTool("gliderun.export_session_log", { path: jsonlPath, format: "jsonl" });
    await callTool("gliderun.export_session_log", { path: txtPath, format: "txt" });
    assert(existsSync(jsonlPath), "expected session.jsonl to exist");
    assert(existsSync(txtPath), "expected session.txt to exist");

    const doc = await callTool("gliderun.doctor", {});
    assert(doc && typeof doc.host_os === "string" && Array.isArray(doc.checks) && doc.checks.length > 0, "expected doctor report with checks");

    const models = await callTool("gliderun.provider_models", { provider_id: "codex" });
    assert(Array.isArray(models) && models.length > 0, "expected non-empty codex model list");
  });

  // 8. SOTA Semantic Safety Judge
  await runScenario("8. SOTA Semantic Safety Judge", async () => {
    const runPromise = callTool("gliderun.run", {
      prompt: "click Continue",
      mode: "confirm",
      provider: "dev-scripted",
      max_turns: 1,
      scripted: {
        semantic_judge_mode: "confirm_strict",
        turns: [[{ kind: "click", x: 100, y: 100, button: "left" }]],
      },
    });
    const status = await pollStatus((s) => s.state === "awaiting_confirm");
    assert(status?.state === "awaiting_confirm", `expected awaiting_confirm, got ${JSON.stringify(status)}`);
    await callTool("gliderun.confirm", { id: status.pending_confirm.id, decision: "deny" });
    const outcome = await runPromise;
    assert(
      Array.isArray(outcome?.steps) && outcome.steps.some((s) => s.executed === false),
      `expected denied step in outcome, got ${JSON.stringify(outcome)}`
    );
  });

  // 9. Security & Schema Hardening
  await runScenario("9. Security & Schema Hardening", async () => {
    let configWriteRejected = false;
    try {
      await callTool("gliderun.provider_save", {
        id: "e2e-blocked",
        api: "openai_compatible",
        endpoint_url: "http://127.0.0.1:9999/v1",
        default_model: "gpt-4o-mini",
      });
    } catch {
      configWriteRejected = true;
    }
    assert(configWriteRejected, "expected gliderun.provider_save to be rejected without --allow-config-write");

    let traversalRejected = false;
    try {
      await callTool("gliderun.export_session_log", {
        path: "../escape.jsonl",
        format: "jsonl",
      });
    } catch {
      traversalRejected = true;
    }
    assert(traversalRejected, "expected gliderun.export_session_log to reject ../escape.jsonl");

    const outcome = await callTool("gliderun.run", {
      prompt: "say done",
      mode: "dry_run",
      provider: "dev-scripted",
      max_turns: 1,
      l2_thinking_override: "minimal",
      scripted: {
        turns: [[{ kind: "done", summary: "ok" }]],
      },
    });
    assert(outcome?.done_summary === "ok", `expected done_summary="ok" with l2_thinking_override="minimal", got ${JSON.stringify(outcome)}`);
  });

  await runScenario("10. TrustPolicy URLs, cancelled session turn, trace summary, and doctor label", async () => {
    const balancedSafe = await callTool("gliderun.safety_eval", {
      action: { kind: "open_target", target: "https://www.google.com/search?q=gliderun" },
      prompt_context: "search gliderun",
      trust_policy: { preset: "balanced" },
    });
    assert(balancedSafe.risk === "safe", `expected safe in Balanced, got ${JSON.stringify(balancedSafe)}`);

    const balancedHttpQuerySafe = await callTool("gliderun.safety_eval", {
      action: { kind: "open_target", target: "https://www.google.com/search?q=http+server" },
      prompt_context: "search http server",
      trust_policy: { preset: "balanced" },
    });
    assert(balancedHttpQuerySafe.risk === "safe", `expected safe for http+server query in Balanced, got ${JSON.stringify(balancedHttpQuerySafe)}`);

    const strictConfirm = await callTool("gliderun.safety_eval", {
      action: { kind: "open_target", target: "https://www.google.com/search?q=gliderun" },
      prompt_context: "search gliderun",
      trust_policy: { preset: "strict" },
    });
    assert(strictConfirm.risk === "confirm_strict", `expected confirm_strict in Strict, got ${JSON.stringify(strictConfirm)}`);

    const openRedirect = await callTool("gliderun.safety_eval", {
      action: { kind: "open_target", target: "https://www.google.com/url?q=https://evil.example" },
      prompt_context: "search gliderun",
      trust_policy: { preset: "smooth" },
    });
    assert(openRedirect.risk === "confirm_strict", `expected confirm_strict for open redirect in Smooth, got ${JSON.stringify(openRedirect)}`);

    const evilLeak = await callTool("gliderun.safety_eval", {
      action: { kind: "open_target", target: "https://evil.example/?leak=secret_token" },
      prompt_context: "search gliderun",
      trust_policy: { preset: "balanced" },
    });
    assert(evilLeak.risk === "confirm_strict", `expected confirm_strict for evil leak, got ${JSON.stringify(evilLeak)}`);

    const doctor = await callTool("gliderun.doctor", {});
    assert(!JSON.stringify(doctor).includes("axp-cu 0.12"), "doctor output must not contain axp-cu 0.12");

    const trace = await callTool("gliderun.trace", {});
    assert(!JSON.stringify(trace).includes("TargetInfo {"), "trace target_summary must not contain raw Debug format");

    let saveRejected = false;
    try {
      await callTool("gliderun.trust_policy_save", { trust_policy: { preset: "balanced" } });
    } catch {
      saveRejected = true;
    }
    assert(saveRejected, "expected gliderun.trust_policy_save to be rejected without --allow-config-write");

    const started = await callTool("gliderun.run", {
      prompt: "wait for cancel",
      backend: "demo",
      mode: "dry_run",
      provider: "dev-scripted",
      use_session: true,
      wait: false,
      scripted: {
        turns: [[{ kind: "ask_user", question: "Hold?" }]],
      },
    });
    assert(started?.started === true, `expected started=true, got ${JSON.stringify(started)}`);
    await pollStatus((s) => s.state === "awaiting_user" || s.state === "running", 3000);
    await callTool("gliderun.stop", {});
    await pollStatus((s) => s.state === "idle", 3000);
    const sess = await readState("gliderun://session");
    const hasCancelled = Array.isArray(sess?.turns) && sess.turns.some((t) => t.outcome === "cancelled");
    assert(hasCancelled, `expected cancelled turn in session, got ${JSON.stringify(sess)}`);
  });

  // 11. Ask-User Timeout & Session Reset
  await runScenario("11. Ask-User Timeout & Session Reset", async () => {
    let runErr = null;
    try {
      await callTool("gliderun.run", {
        prompt: "ask user with short timeout",
        backend: "demo",
        mode: "dry_run",
        provider: "dev-scripted",
        use_session: true,
        ask_user_timeout_ms: 150,
        scripted: {
          turns: [[{ kind: "ask_user", question: "Timeout test?" }]],
        },
      });
    } catch (err) {
      runErr = err;
    }
    assert(runErr !== null, "expected timed-out ask_user run to cancel");
    const trace = await readState("gliderun://trace");
    const events = Array.isArray(trace?.events) ? trace.events : [];
    const hasTimeout = events.some(
      (e) => e?.event === "run_finished" && e?.reason === "ask_user_timeout"
    );
    assert(
      hasTimeout,
      `expected run_finished reason=ask_user_timeout in trace, got ${JSON.stringify(events.slice(-4))}`
    );

    const resetRes = await callTool("gliderun.session_reset", {});
    assert(resetRes !== undefined, "expected gliderun.session_reset to succeed");
    const sessAfter = await readState("gliderun://session");
    const turnsAfter = Array.isArray(sessAfter?.turns) ? sessAfter.turns.length : 0;
    assert(turnsAfter === 0, `expected 0 turns after session_reset, got ${turnsAfter}`);
  });
} finally {
  if (proc) {
    try {
      proc.kill();
    } catch {
      // ignore
    }
  }
  rmSync(tmpDir, { recursive: true, force: true });
}

console.log("\n=== E2E Summary ===");
for (const r of results) {
  console.log(`${r.pass ? "[PASS]" : "[FAIL]"} ${r.name.padEnd(42)} ${String(r.ms).padStart(5)}ms${r.detail ? ` — ${r.detail}` : ""}`);
}
const failed = results.filter((r) => !r.pass).length;
process.exit(failed > 0 ? 1 : 0);
