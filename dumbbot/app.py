"""Desktop shell: local server + a chromeless app window (Edge or Chrome app mode, already on every Windows 11 PC)."""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

DATA = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share") / "DumbChatbot"
LOCK = DATA / "instance.json"


def find_browser():
    roots = [os.environ.get(v) for v in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")]
    for exe in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"):
        for root in filter(None, roots):
            if (Path(root) / exe).exists():
                return str(Path(root) / exe)
    names = ("msedge", "microsoft-edge", "google-chrome", "chromium", "chrome")
    return next(filter(None, map(shutil.which, names)), None)


def open_window(url):
    browser = find_browser()
    if not browser:
        webbrowser.open(url)
        return None
    return subprocess.Popen([
        browser, f"--app={url}", f"--user-data-dir={DATA / 'window'}", "--window-size=1040,760", "--no-first-run",
        "--no-default-browser-check", "--disable-background-mode", "--disable-sync", "--disable-extensions",
        "--disable-features=msEdgeStartupBoost,Translate", "--autoplay-policy=no-user-gesture-required"])


def running_instance():
    """URL of an already running app, if there is one."""
    try:
        info = json.loads(LOCK.read_text(encoding="utf-8"))
        base = f"http://127.0.0.1:{int(info['port'])}"
        req = urllib.request.Request(base + "/api/status", headers={"X-Dumb-Token": info["token"]})
        with urllib.request.urlopen(req, timeout=1) as r:
            return f"{base}/#{info['token']}" if r.status == 200 else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def run_app(port=0, window=True, idle=90.0):
    from werkzeug.serving import make_server

    from .server import State, create_app

    DATA.mkdir(parents=True, exist_ok=True)
    if window:
        url = running_instance()
        if url:
            open_window(url)
            return 0
    if not port:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
    state = State()
    server = make_server("127.0.0.1", port, create_app(state), threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    # The token travels in the URL fragment, which browsers never send over the network.
    url = f"http://127.0.0.1:{port}/#{state.token}"
    if window:
        LOCK.write_text(json.dumps({"port": port, "token": state.token}), encoding="utf-8")
    else:
        print(url, flush=True)
    proc = open_window(url) if window else None
    threading.Thread(target=state.load_model, daemon=True).start()
    try:
        while True:
            time.sleep(0.5)
            if not window:
                continue
            now = time.monotonic()
            # A reload also says "bye", but the new page checks in again within a few seconds.
            if state.bye_at and now - state.bye_at > 4:
                break
            if now - state.last_seen > idle and (proc is None or proc.poll() is not None):
                break
    except KeyboardInterrupt:
        pass
    finally:
        state.stop.set()
        server.shutdown()
        if window:
            LOCK.unlink(missing_ok=True)
    return 0


def run_cli():
    from .agent import Agent
    agent = Agent()
    print("Loading the (tiny) brain...", flush=True)
    try:
        from .llm import LLM
        agent.llm = LLM()
        agent.warm()
    except Exception as e:
        print(f"No model ({e}). Using the dialogue memory instead.")
    print("Type 'exit' to quit.")
    while True:
        try:
            text = input("USER: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if text.lower() in ("exit", "quit", "bye"):
            print("BOT: Bye! I will miss you, Kevin.")
            return 0
        if not text:
            continue
        print("BOT: ", end="", flush=True)
        for event in agent.reply(text):
            if event["type"] == "token":
                print(event["text"], end="", flush=True)
        print()


def main(argv=None):
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name)
        if stream is None:  # windowed .exe has no console
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
        elif hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="dumb-chatbot")
    ap.add_argument("--cli", action="store_true", help="chat in the terminal")
    ap.add_argument("--serve", action="store_true", help="server only, no window (for development)")
    ap.add_argument("--port", type=int, default=0)
    args = ap.parse_args(argv)
    if args.cli:
        return run_cli()
    import logging
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    return run_app(args.port, window=not args.serve)


if __name__ == "__main__":
    sys.exit(main())
