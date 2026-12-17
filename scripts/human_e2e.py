#!/usr/bin/env python3
"""Closed-loop Human-Simulator ("Instructor") E2E test harness for Gliderun.

An Instructor LLM sees the live desktop screenshot, acts like a real human user
giving natural spoken commands (synthesized via `gliderun voice speak`), and
feeds ONLY the resulting WAV audio into `gliderun run --voice-file`. Gliderun
transcribes, observes via `axp-cu 0.8`, and executes natively until the
Instructor sees the goal achieved on screen.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path


def _read_ui_bridge_token() -> str | None:
    token_path = Path(tempfile.gettempdir()) / "gliderun-ui-bridge.token"
    try:
        token = token_path.read_text(encoding="utf-8").strip()
        return token or None
    except OSError:
        return None


def push_ui_state(
    state: str,
    prompt: str | None = None,
    subtitle: str | None = None,
    reply: str | None = None,
    mic_on: bool | None = None,
    collapsed: bool | None = None,
    port: int = 47891,
) -> None:
    payload: dict[str, object] = {"state": state}
    token = _read_ui_bridge_token()
    if token is not None:
        payload["token"] = token
    if prompt is not None:
        payload["prompt"] = prompt
    if subtitle is not None:
        payload["subtitle"] = subtitle
    if reply is not None:
        payload["reply"] = reply
    if mic_on is not None:
        payload["mic_on"] = mic_on
    if collapsed is not None:
        payload["collapsed"] = collapsed
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.4) as sock:
            sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
    except OSError:
        pass

INSTRUCTOR_SYSTEM = (
    "You are a STRICT QA human sitting at a 1920x1080 Linux desktop testing a voice desktop agent named Gliderun. "
    "Look closely at the screenshot and your high-level goal. Decide the ONE next short, natural, conversational "
    "voice command a real human would say out loud to Gliderun (at most 14 words, no robotic jargon). "
    "Never say 'https://' or 'slash slash' — say domain names naturally like '2048game.com' or '10fastfingers.com'. "
    "STRICT VERIFICATION: NEVER set done=true unless you visually confirm concrete proof on screen: "
    "for 2048, SCORE must be strictly > 40 with visible tiles; for 10FastFingers, you MUST see green/red typed letters "
    "AND the timer strictly below 01:00 (NEVER mark done if timer is still 01:00 or no letters are typed!). "
    "If typing failed, tell Gliderun clearly to click directly on the words and type them. "
    "Only when the ENTIRE goal is visibly proven, set done=true with a brief closing reaction. "
    'Return ONLY valid JSON: {"done": bool, "say": "short natural spoken line", "reason": "brief observation"}.'
)


def ask_instructor(
    api_key: str,
    model: str,
    goal: str,
    screenshot_path: Path,
    history: list[dict],
) -> dict:
    img_b64 = base64.b64encode(screenshot_path.read_bytes()).decode("ascii")
    hist_text = "\n".join(
        f"- Turn {h['turn']}: I said \"{h['say']}\" -> Gliderun result: {h['result']}"
        for h in history
    ) or "(none yet — fresh desktop)"
    user_text = f"High-level goal: {goal}\n\nWhat happened so far:\n{hist_text}\n\nWhat do you see on screen right now, and what do you say next?"

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {
        "systemInstruction": {"parts": [{"text": INSTRUCTOR_SYSTEM}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": user_text},
                    {"inlineData": {"mimeType": "image/png", "data": img_b64}},
                ],
            }
        ],
        "generationConfig": {"responseMimeType": "application/json"},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
            "User-Agent": "gliderun-e2e/0.1",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    raw_text = payload["candidates"][0]["content"]["parts"][0]["text"].strip()
    start, end = raw_text.find("{"), raw_text.rfind("}")
    if start != -1 and end > start:
        raw_text = raw_text[start : end + 1]
    return json.loads(raw_text)


def trim_wav(src: Path, dst: Path) -> float:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(src),
            "-af",
            "silenceremove=start_periods=1:start_threshold=-25dB:detection=peak,"
            "areverse,silenceremove=start_periods=1:start_threshold=-25dB:detection=peak,areverse",
            str(dst),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=nw=1:nk=1",
            str(dst),
        ],
        text=True,
    ).strip()
    return float(out)


def run_e2e(args: argparse.Namespace) -> int:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("error: GEMINI_API_KEY must be set", file=sys.stderr)
        return 1

    cli_bin = Path(args.cli_bin).resolve()
    desktop_bin = Path(args.desktop_bin).resolve()
    out_mp4 = Path(args.out_mp4).resolve()
    out_gif = Path(args.out_gif).resolve() if args.out_gif else None
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    tmpdir = Path(tempfile.mkdtemp(prefix="gliderun-human-e2e-"))
    procs: list[subprocess.Popen] = []
    ffmpeg_proc: subprocess.Popen | None = None

    env = os.environ.copy()
    env["DISPLAY"] = args.display
    env["WEBKIT_DISABLE_DMABUF_RENDERER"] = "1"
    env["WEBKIT_DISABLE_COMPOSITING_MODE"] = "1"
    env["LIBGL_ALWAYS_SOFTWARE"] = "1"
    env["GDK_BACKEND"] = "x11"

    try:
        subprocess.run(
            [
                "xdg-mime",
                "default",
                "org.gnome.Epiphany.desktop",
                "x-scheme-handler/http",
                "x-scheme-handler/https",
                "text/html",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )

        # Start isolated Xvfb + openbox + xcompmgr + dedicated session dbus
        procs.append(
            subprocess.Popen(
                [
                    "Xvfb",
                    args.display,
                    "-screen",
                    "0",
                    "1920x1080x24",
                    "-ac",
                    "+extension",
                    "Composite",
                    "+extension",
                    "RENDER",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        )
        time.sleep(1.0)
        subprocess.run(["xsetroot", "-solid", "#0f172a", "-cursor_name", "left_ptr"], env=env, check=False)
        subprocess.run(["xdotool", "mousemove", "960", "540"], env=env, check=False)
        procs.append(
            subprocess.Popen(
                ["openbox"],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        )
        time.sleep(0.5)
        procs.append(
            subprocess.Popen(
                ["xcompmgr", "-n"],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        )
        time.sleep(0.5)

        dbus_out = subprocess.check_output(
            ["dbus-daemon", "--session", "--fork", "--print-address=1", "--print-pid=1"],
            env=env,
            text=True,
        ).splitlines()
        env["DBUS_SESSION_BUS_ADDRESS"] = dbus_out[0].strip()
        dbus_pid = int(dbus_out[1].strip()) if len(dbus_out) > 1 else None

        subprocess.run(
            ["gsettings", "set", "org.gnome.Epiphany", "ask-for-default", "false"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        subprocess.run(
            ["gsettings", "set", "org.gnome.Epiphany", "restore-session-policy", "crashed"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )

        # Fresh per-run Chrome profile (always starts at Score 0, zero ToS/restore popups)
        chrome_prof = tmpdir / "chrome-profile"
        chrome_prof.mkdir(parents=True, exist_ok=True)
        (chrome_prof / "First Run").write_text("")
        bin_dir = tmpdir / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        chrome_wrap = bin_dir / "google-chrome"
        chrome_wrap.write_text(
            f"#!/bin/sh\nexec /usr/bin/google-chrome --user-data-dir={chrome_prof} "
            f"--no-first-run --no-default-browser-check --start-maximized \"$@\"\n"
        )
        chrome_wrap.chmod(0o755)
        env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
        env["BROWSER"] = str(chrome_wrap)

        # Start virtual PulseAudio mic so headless VM has a real audio input device
        if shutil.which("pulseaudio"):
            procs.append(
                subprocess.Popen(
                    [
                        "pulseaudio",
                        "--daemonize=no",
                        "--exit-idle-time=-1",
                        "--load=module-null-sink sink_name=demo_sink",
                        "--load=module-virtual-source source_name=demo_mic master=demo_sink.monitor",
                    ],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            )
            time.sleep(0.5)
            subprocess.run(
                ["pactl", "set-default-source", "demo_mic"],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )

        # Launch modern dark Xfce desktop (thunar daemon + Arc-Dark wallpaper + top panel)
        procs.append(
            subprocess.Popen(
                ["thunar", "--daemon"],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        )
        time.sleep(0.4)
        procs.append(
            subprocess.Popen(
                ["xfdesktop"],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        )
        procs.append(
            subprocess.Popen(
                ["xfce4-panel"],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        )
        time.sleep(2.0)

        # Start 720p 15fps recording with visible mouse cursor
        raw_mp4 = tmpdir / "raw.mp4"
        ffmpeg_proc = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-f",
                "x11grab",
                "-draw_mouse",
                "1",
                "-video_size",
                "1920x1080",
                "-framerate",
                "15",
                "-i",
                args.display,
                "-pix_fmt",
                "yuv420p",
                str(raw_mp4),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        t0 = time.monotonic()
        time.sleep(1.0)

        history: list[dict] = []
        audio_events: list[tuple[int, Path, float]] = []

        # 1. Start on the desktop with the human intro line before launching Gliderun
        if args.intro:
            intro_raw = tmpdir / "intro_raw.wav"
            intro_wav = tmpdir / "intro.wav"
            subprocess.run(
                [
                    str(cli_bin),
                    "voice",
                    "speak",
                    args.intro,
                    "--voice",
                    args.voice,
                    "--out",
                    str(intro_raw),
                ],
                env=env,
                check=True,
                stdout=subprocess.DEVNULL,
            )
            intro_dur = trim_wav(intro_raw, intro_wav)
            audio_events.append((int((time.monotonic() - t0) * 1000), intro_wav, intro_dur))
            time.sleep(intro_dur + 0.3)

        # 2. Visibly move cursor to the Gliderun desktop icon (~68, 415) and double-click
        for x, y in [(460, 360), (260, 390), (140, 408), (68, 415)]:
            subprocess.run(["xdotool", "mousemove", str(x), str(y)], env=env, check=False)
            time.sleep(0.14)
        subprocess.run(["xdotool", "click", "--repeat", "2", "--delay", "90", "1"], env=env, check=False)
        time.sleep(2.4)

        app_wid = ""
        wid_res = subprocess.run(
            ["xdotool", "search", "--onlyvisible", "--name", "^Gliderun$"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        app_wid = (wid_res.stdout.strip().splitlines() or [""])[0]
        if not app_wid and desktop_bin.exists():
            procs.append(
                subprocess.Popen(
                    [str(desktop_bin)],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            )
            time.sleep(2.4)
            wid_res = subprocess.run(
                ["xdotool", "search", "--onlyvisible", "--name", "^Gliderun$"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            app_wid = (wid_res.stdout.strip().splitlines() or [""])[0]
        if app_wid:
            subprocess.run(["xdotool", "windowmove", app_wid, "680", "940"], env=env, check=False)
            subprocess.run(["wmctrl", "-i", "-r", app_wid, "-b", "add,above,sticky"], env=env, check=False)
            subprocess.run(["xdotool", "windowraise", app_wid], env=env, check=False)
            time.sleep(1.2)
            push_ui_state("listening", prompt="", subtitle=f"{args.provider} · Live", mic_on=True, collapsed=True)
            time.sleep(0.4)
            subprocess.run(["xdotool", "windowmove", app_wid, "922", "984"], env=env, check=False)
            subprocess.run(["xdotool", "windowraise", app_wid], env=env, check=False)
            time.sleep(0.4)

        for turn in range(1, args.max_turns + 1):
            shot = tmpdir / f"turn_{turn}.png"
            subprocess.run(["scrot", "-o", str(shot)], env=env, check=True)

            decision = ask_instructor(api_key, args.instructor_model, args.goal, shot, history)
            say = str(decision.get("say", "")).strip()
            done = bool(decision.get("done", False))
            reason = str(decision.get("reason", "")).strip()
            print(f"[Instructor turn {turn}] done={done} say={say!r} ({reason})", flush=True)

            if not say:
                break

            raw_wav = tmpdir / f"turn_{turn}_raw.wav"
            wav = tmpdir / f"turn_{turn}.wav"
            subprocess.run(
                [
                    str(cli_bin),
                    "voice",
                    "speak",
                    say,
                    "--voice",
                    args.voice,
                    "--out",
                    str(raw_wav),
                ],
                env=env,
                check=True,
                stdout=subprocess.DEVNULL,
            )
            dur = trim_wav(raw_wav, wav)
            push_ui_state("listening", prompt="", subtitle=f"{args.provider} · Live", mic_on=True, collapsed=True)
            start_ms = int((time.monotonic() - t0) * 1000)
            audio_events.append((start_ms, wav, dur))

            if done:
                push_ui_state("idle", prompt="", subtitle=f"{args.provider} · Live", mic_on=False, collapsed=False)
                time.sleep(max(dur + 0.8, 2.0))
                break

            # Keep collapsed pulsing orb badge active while listening & executing
            time.sleep(min(dur, 2.2))
            push_ui_state("running", prompt=say, subtitle=f"{args.provider} · Live", mic_on=True, collapsed=True)
            run_proc = subprocess.run(
                [
                    str(cli_bin),
                    "run",
                    "--voice-file",
                    str(wav),
                    "--voice-engine",
                    "gemini-voice",
                    "--provider",
                    args.provider,
                    "--mode",
                    "live",
                    "--backend",
                    "linux",
                    "--max-turns",
                    "10",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            summary = (run_proc.stdout or run_proc.stderr).strip()
            print(f"[Gliderun turn {turn}]\n{summary}\n", flush=True)
            last_line = summary.splitlines()[-1] if summary else "ok"
            history.append({"turn": turn, "say": say, "result": last_line})
            push_ui_state("listening", prompt="", subtitle=f"{args.provider} · Live", mic_on=True, collapsed=True)

            # If a browser window opened, ensure it uses full 1280x720 desktop
            web_res = subprocess.run(
                ["xdotool", "search", "--onlyvisible", "--name", "2048"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            web_wid = (web_res.stdout.strip().splitlines() or [""])[0]
            if web_wid:
                subprocess.run(["xdotool", "windowmove", web_wid, "0", "28"], env=env, check=False)
                subprocess.run(["xdotool", "windowsize", web_wid, "1280", "692"], env=env, check=False)
                subprocess.run(["xdotool", "windowfocus", web_wid], env=env, check=False)
            if app_wid:
                subprocess.run(["wmctrl", "-i", "-r", app_wid, "-b", "add,above,sticky"], env=env, check=False)
                subprocess.run(["xdotool", "windowraise", app_wid], env=env, check=False)
            time.sleep(1.0)

        end_png = out_mp4.with_suffix(".png")
        subprocess.run(["scrot", "-o", str(end_png)], env=env, check=False)

        if ffmpeg_proc:
            ffmpeg_proc.send_signal(signal.SIGINT)
            ffmpeg_proc.wait(timeout=15)
            ffmpeg_proc = None

        # Mux glitch-free 48kHz stereo audio with 20ms fades at exact real-time timestamps
        cmd = ["ffmpeg", "-y", "-i", str(raw_mp4)]
        filters = []
        mix_labels = []
        for idx, (ms, wav, dur) in enumerate(audio_events, start=1):
            cmd.extend(["-i", str(wav)])
            fade_out_st = max(0.05, dur - 0.04)
            filters.append(
                f"[{idx}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"afade=t=in:d=0.02,afade=t=out:st={fade_out_st:.3f}:d=0.04,"
                f"adelay={ms}|{ms}[s{idx}]"
            )
            mix_labels.append(f"[s{idx}]")

        if mix_labels:
            filters.append(
                f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=longest:"
                "normalize=0:dropout_transition=0,apad[aout]"
            )
            cmd.extend(
                [
                    "-filter_complex",
                    ";".join(filters),
                    "-map",
                    "0:v:0",
                    "-map",
                    "[aout]",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "20",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    "-movflags",
                    "+faststart",
                    "-shortest",
                    str(out_mp4),
                ]
            )
        else:
            cmd.extend(["-c", "copy", str(out_mp4)])

        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        if out_gif:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(raw_mp4),
                    "-vf",
                    "fps=8,scale=960:-1:flags=lanczos,split[s0][s1];"
                    "[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer",
                    str(out_gif),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

        print(f"Saved: {out_mp4} ({out_mp4.stat().st_size} bytes)")
        if out_gif and out_gif.exists():
            print(f"Saved: {out_gif} ({out_gif.stat().st_size} bytes)")
        return 0
    finally:
        if ffmpeg_proc and ffmpeg_proc.poll() is None:
            ffmpeg_proc.send_signal(signal.SIGINT)
            try:
                ffmpeg_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                ffmpeg_proc.kill()
        subprocess.run(["pkill", "-x", "epiphany"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["pkill", "-x", "chrome"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["pkill", "-x", "mousepad"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for p in reversed(procs):
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    p.kill()
        if "dbus_pid" in locals() and dbus_pid:
            try:
                os.kill(dbus_pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        shutil.rmtree(tmpdir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Closed-loop Human-Simulator E2E harness for Gliderun")
    parser.add_argument("--goal", default="Open 2048 in the browser and play moves until the score is above 40.")
    parser.add_argument("--intro", default="Okay, let's test Gliderun on this desktop.")
    parser.add_argument("--max-turns", type=int, default=5)
    parser.add_argument("--provider", default="gemini")
    parser.add_argument("--instructor-model", default="gemini-4-hydrogen")
    parser.add_argument("--voice", default="Charon")
    parser.add_argument("--display", default=":99")
    repo_root = Path(__file__).resolve().parent.parent
    parser.add_argument("--cli-bin", default=str(repo_root / "target/debug/gliderun"))
    parser.add_argument("--desktop-bin", default=str(repo_root / "apps/desktop/src-tauri/target/debug/gliderun-desktop"))
    parser.add_argument("--out-mp4", default=str(repo_root / "docs/demo/gliderun-human-e2e.mp4"))
    parser.add_argument("--out-gif", default=str(repo_root / "docs/demo/gliderun-human-e2e.gif"))
    return run_e2e(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
