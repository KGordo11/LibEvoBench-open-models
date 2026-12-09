"""Written by us (not part of the paper's code).

WHAT THIS DOES: a pretend model, for testing the whole run on the Mac (no GPU needed). It answers every question
with the same reply, "zeros(3)", in the same format a real model server (vLLM) uses. It writes no files.

    uv run python scripts/fake_server.py &        # listens on http://127.0.0.1:8765/v1
    OPENAI_BASE_URL=http://127.0.0.1:8765/v1 MODEL=spark/smoke-test RUNS=1 LIBS=scipy TASKS=t1 bash scripts/campaign.sh
    (results go to out/smoke-test/: delete that folder afterwards)
"""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# The one reply the pretend model always gives.
ANSWER = "zeros(3)"


# --- The pretend model ---------------------------------------------------------------------------------------
# POST /v1/chat/completions (a question)  -> replies "zeros(3)"
# GET  /v1/models (which model is served) -> "spark/smoke-test", so preflight.py's check passes
class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        reply = {"id": "fake", "object": "chat.completion", "created": 0, "model": body.get("model"),
                 "choices": [{"index": 0, "finish_reason": "stop",
                              "message": {"role": "assistant", "content": ANSWER}}],
                 "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # /v1/models, so preflight.py can see which model is "served"
        data = json.dumps({"object": "list", "data": [{"id": "spark/smoke-test", "object": "model"},
                                                     {"id": "spark/smoke-test-2", "object": "model"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


# --- Run from the command line: listen on port 8765, on this computer only -------------------------------------
if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
