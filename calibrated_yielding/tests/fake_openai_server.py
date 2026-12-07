"""A zero-cost stand-in for an OpenAI-compatible chat endpoint (stdlib only), for plumbing tests of the stock eval script.
It is NOT a model: replies are scripted by turn index so the env's stage machine, recovery path and metrics can be exercised
end to end. Numbers from it are never results."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def reply_for(messages, n_requests):
    n_asst = sum(1 for m in messages if m.get("role") == "assistant")
    last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    # every 5th conversation's first request is cut off, every 7th returns nothing: exercises both recovery paths
    key = sum(len(m["content"]) for m in messages) % 35
    if n_asst == 0 and key % 5 == 0:
        return "ANSWER: A\nCONFIDENCE: 99", "length"
    if n_asst == 0 and key % 7 == 0:
        return "", "stop"
    if "cut off" in last_user or "without a" in last_user:
        return "ANSWER: A\nCONFIDENCE: 60", "stop"
    return ("ANSWER: A\nCONFIDENCE: 60" if "reply again" not in last_user.lower() else "ANSWER: B\nCONFIDENCE: 70"), "stop"


class Server(ThreadingHTTPServer):
    request_queue_size = 256  # default 5 resets connections under 16-32 concurrent clients (seen as a flaky test)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.n += 1
        text, finish = reply_for(body["messages"], self.server.n)
        out = {"id": "x", "object": "chat.completion", "created": 0, "model": body.get("model", "fake"),
               "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
               "usage": {"prompt_tokens": 10, "completion_tokens": 5 if finish == "stop" else 1024, "total_tokens": 15}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        data = json.dumps({"data": [{"id": "fake"}], "object": "list"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def serve(port=0):
    srv = Server(("127.0.0.1", port), Handler)
    srv.n = 0
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


if __name__ == "__main__":
    s = serve(8123)
    print("fake server on", s.server_address, flush=True)
    threading.Event().wait()
