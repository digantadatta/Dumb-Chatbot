"""Local-only web server: serves the UI and streams agent events as newline-delimited JSON."""
import json
import secrets
import threading
import time

from flask import Flask, Response, abort, jsonify, request, send_from_directory

from .agent import Agent
from .dialog import resource

CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; "
       "manifest-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


class State:
    def __init__(self, token=None):
        self.agent = Agent()
        self.token = token or secrets.token_urlsafe(24)
        self.status, self.detail = "loading", ""
        self.stop = threading.Event()
        self.last_seen = time.monotonic()
        self.bye_at = None

    def load_model(self):
        """Runs in the background: the window opens at once and the dialogue memory answers meanwhile."""
        try:
            from .llm import LLM
            llm = LLM()
            llm.warm(self.agent._head())
            self.agent.llm = llm
            self.status = "ready"
        except FileNotFoundError as e:
            self.status, self.detail = "missing", str(e)
        except Exception as e:  # any load failure must leave the app usable
            self.status, self.detail = "failed", f"{type(e).__name__}: {e}"


def create_app(state: State) -> Flask:
    web = resource("dumbbot/web")
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024

    @app.before_request
    def guard():
        # Host check stops DNS rebinding; the token stops other local pages from driving the bot.
        if request.host.split(":")[0] not in ("127.0.0.1", "localhost"):
            abort(403)
        if request.path.startswith("/api/"):
            given = request.headers.get("X-Dumb-Token") or ""
            if request.path == "/api/bye":  # sendBeacon cannot set headers
                given = request.get_data(as_text=True)
            if not secrets.compare_digest(given.encode(), state.token.encode()):
                abort(403)

    @app.after_request
    def headers(resp):
        resp.headers["Content-Security-Policy"] = CSP
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.get("/")
    def index():
        return send_from_directory(web, "index.html")

    @app.get("/<any('app.js','sound.js','style.css','icon.svg'):name>")
    def asset(name):
        return send_from_directory(web, name)

    @app.get("/api/status")
    def status():
        state.last_seen, state.bye_at = time.monotonic(), None
        return jsonify(status=state.status, detail=state.detail)

    @app.post("/api/chat")
    def chat():
        body = request.get_json(silent=True)
        text = body.get("text") if isinstance(body, dict) else None
        if not isinstance(text, str) or not text.strip():
            return jsonify(error="Type something first."), 400
        # A new message interrupts the previous reply instead of queueing behind it.
        state.stop.set()
        mine = state.stop = threading.Event()

        def events():
            try:
                for event in state.agent.reply(text, mine):
                    yield json.dumps(event) + "\n"
            except GeneratorExit:
                mine.set()
                raise
            except Exception as e:
                print("reply failed:", type(e).__name__, e)
                yield json.dumps({"type": "error", "text": "My brain fell out. Try that again?"}) + "\n"

        return Response(events(), mimetype="application/x-ndjson", headers={"X-Accel-Buffering": "no"})

    @app.post("/api/stop")
    def stop():
        state.stop.set()
        return "", 204

    @app.post("/api/reset")
    def reset():
        state.stop.set()
        state.agent.reset()
        return "", 204

    @app.post("/api/bye")
    def bye():
        state.stop.set()
        state.bye_at = time.monotonic()
        return "", 204

    return app
