import http.server
import json
from pathlib import Path

PAYLOAD_PATH = Path("webhook_payload.json")
HEADERS_PATH = Path("webhook_headers.json")


class Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        PAYLOAD_PATH.write_bytes(body)
        HEADERS_PATH.write_text(json.dumps(dict(self.headers)))
        self.send_response(200)
        self.end_headers()

    def log_message(self, format, *args):  # noqa: D401 - suppress default logging
        return


if __name__ == "__main__":
    server = http.server.HTTPServer(("127.0.0.1", 8765), Handler)
    print("Webhook server listening on http://127.0.0.1:8765", flush=True)
    server.handle_request()
    print("Webhook server handled a request and is shutting down", flush=True)
