"""A stand-in for LiteLLM's /v1/chat/completions, for tests."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeLLM:
    def __init__(self, reply="Overview\nA quiet day.", status=200):
        self.reply, self.status, self.requests = reply, status, []
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(
                    {
                        "path": self.path,
                        "auth": self.headers.get("Authorization"),
                        "body": body,
                    }
                )
                if outer.status != 200:
                    payload = {"error": {"message": "model not allowed for this key"}}
                elif outer.reply is None:
                    payload = {"choices": []}
                else:
                    payload = {
                        "model": "claude-sonnet",
                        "choices": [
                            {"message": {"role": "assistant", "content": outer.reply}}
                        ],
                        "usage": {"prompt_tokens": 120, "completion_tokens": 30},
                    }
                data = json.dumps(payload).encode()
                self.send_response(outer.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
