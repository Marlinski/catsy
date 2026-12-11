#!/usr/bin/env python3
"""A scripted OpenAI-compatible chat server for testing Catsy without a model.

    python3 scripts/mock_llm.py [port]     # default 8080; emulator reaches it at 10.0.2.2

Streams SSE like the real API. When the last user message contains a keyword it
calls the matching tool, then answers with the tool result. Logs every request's
tool list and prompt size to stderr.
"""
import json
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

RULES = [
    # keyword in user text -> (tool, args)
    ("réveil", ("alarm_set", {"hour": 7, "minute": 30, "label": "Catsy test"})),
    ("minuteur", ("system_timer_set", {"seconds": 300, "label": "pâtes"})),
    ("applis", ("apps_list", {})),
    ("batterie", ("device_status", {})),
    ("écran", ("screen_read", {})),
    ("notifs", ("notifications_list", {})),
    ("ouvre", ("app_open", {"app": "Settings"})),
    ("souviens", ("memory_remember", {"text": "L'utilisateur adore les croissants."})),
    ("contente", ("express", {"emotion": "joy"})),
    ("calendrier", ("calendar_events", {})),
    ("photo", ("screen_shot", {})),
]


def last(msgs, role):
    for m in reversed(msgs):
        if m.get("role") == role:
            c = m.get("content")
            if isinstance(c, list):
                c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
            return c or ""
    return ""


def decide(req):
    msgs = req.get("messages", [])
    tools = {t["function"]["name"] for t in req.get("tools", [])}
    if msgs and msgs[-1].get("role") == "tool":
        res = last(msgs, "tool")
        return {"text": "C'est fait ✦ " + res[:300].replace("\n", " ")}
    user = last(msgs, "user").lower()
    for kw, (tool, args) in RULES:
        if kw in user:
            if tool not in tools:
                return {"text": f"(mock) l'outil {tool} n'est pas disponible"}
            return {"call": (tool, args)}
    return {"text": "Mrrrp… je suis là, mais je suis un faux modèle de test. 🐾"}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"data":[{"id":"mock"}]}')

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["content-length"])))
        size = len(json.dumps(req.get("messages", []))) + len(json.dumps(req.get("tools", [])))
        sys.stderr.write(f"[mock] {len(req.get('tools', []))} tools, ~{size} chars, last={last(req.get('messages', []), 'user')[:60]!r}\n")
        d = decide(req)
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()

        def send(delta, finish=None):
            chunk = {"id": "x", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()

        if "call" in d:
            name, args = d["call"]
            send({"role": "assistant", "tool_calls": [{"index": 0, "id": "call_" + uuid.uuid4().hex[:8], "type": "function",
                                                       "function": {"name": name, "arguments": ""}}]})
            send({"tool_calls": [{"index": 0, "function": {"arguments": json.dumps(args)}}]}, "tool_calls")
        else:
            for word in d["text"].split(" "):
                send({"content": word + " "})
                time.sleep(0.03)
            send({}, "stop")
        self.wfile.write(b"data: [DONE]\n\n")


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    print(f"mock LLM on :{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
