"""A stand-in for a language model, speaking the OpenAI protocol.

It writes no prose of its own: it quotes the passage sharing the most words with the question. That is
enough to exercise search, streaming and citations without a key. Run it to work on the interface offline:

    python -m tests.fake_model        # then start the API with OPENAI_BASE_URL=http://127.0.0.1:8099/v1
"""
import json
import re
import sys
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from socketserver import TCPServer

from server.answering.language import words


def _vector(text: str) -> list[float]:
    vector = [0.0] * 256
    for word in words(text):
        vector[zlib.crc32(word.encode()) % 256] += 1.0
    return vector


class FakeModel:
    def __init__(self, port: int = 0, pause: float = 0.0):
        self.script: list[str] = []  # replies to give first, in order
        self.asked: list[dict] = []
        self.pause = pause
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path.endswith("/embeddings"):
                    return self._json({"data": [{"index": i, "embedding": _vector(t)} for i, t in enumerate(body["input"])]})
                fake.asked.append(body)
                if not body.get("stream"):
                    return self._json({"choices": [{"message": {"content": fake.structured(body)}}]})
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for piece in re.findall(r"\S+\s*", fake.script.pop(0) if fake.script else fake.written(body)):
                    self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': piece}}]})}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(fake.pause)
                self.wfile.write(b"data: [DONE]\n\n")

            def _json(self, data):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(data).encode())

            def log_message(self, *_):
                pass

        class Server(ThreadingHTTPServer):
            def server_bind(self):
                TCPServer.server_bind(self)
                self.server_name, self.server_port = self.server_address[:2]

        self.server = Server(("127.0.0.1", port), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def start(self) -> "FakeModel":
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()
        return self

    def structured(self, body: dict) -> str:
        prompt = body["messages"][-1]["content"]
        if "`summary`" in prompt:
            titles = re.findall(r'<document title="([^"]+)"', prompt)
            return json.dumps({"summary": f"Covers {', '.join(titles[:4])}.",
                               "questions": [f"What does {title} say?" for title in titles[:3]]})
        question = re.search(r"New question: (.+)", prompt).group(1)
        earlier = re.findall(r"^user: (.+)$", prompt, re.M)
        return json.dumps({"queries": [f"{earlier[-1]} {question}" if earlier else question],
                           "overview": bool(re.search(r"summar|overview", question, re.I))})

    def written(self, body: dict) -> str:
        prompt = body["messages"][-1]["content"]
        asked = set(words(prompt.rsplit("Question: ", 1)[-1]))
        best, score = "The documents don't cover that.", 0
        for number, passage in re.findall(r"^\[(\d+)\][^\n]*\n(.*?)(?=^\[\d+\]|</document>)", prompt, re.M | re.S):
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", passage):
                shared = len(asked & set(words(sentence))) - (0.5 if sentence.startswith("#") else 0)
                if shared > score:
                    best, score = f"{sentence.strip()} [{number}]", shared
        return best


if __name__ == "__main__":
    fake = FakeModel(8099, pause=0.03)
    print(f"Stand-in model on {fake.url}", file=sys.stderr)
    fake.server.serve_forever()
