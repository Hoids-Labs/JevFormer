import itertools
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

import requests
from dotenv import load_dotenv

load_dotenv()

KEYS = [
    os.getenv("OPENROUTER_KEY_A"),
    os.getenv("OPENROUTER_KEY_B"),
]
UPSTREAM = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "openrouter/free"


class Handler(BaseHTTPRequestHandler):
    idx = itertools.cycle(range(len(KEYS)))

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        payload = json.loads(body)
        payload["model"] = MODEL  # force the free model

        key = KEYS[next(self.idx)]
        resp = requests.post(
            UPSTREAM,
            json=payload,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            stream=True,
            timeout=120,
        )

        self.send_response(resp.status_code)
        for k, v in resp.headers.items():
            if k.lower() in ("content-type", "content-length"):
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(resp.content)

    def log_message(self, *a):
        pass


HTTPServer(("127.0.0.1", 4011), Handler).serve_forever()
