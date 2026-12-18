"""Mock hazard dispatch: build a JSON alert and POST it to a local webhook receiver."""
import json, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
import requests
from hybrid_search import HybridSearch

received = {}
class Receiver(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        received.update(json.loads(body))
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *args): pass

if __name__ == "__main__":
    server = HTTPServer(("127.0.0.1", 8765), Receiver)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    h = HybridSearch()
    doc, score = h.search("typhoon warning Jeju", top_n=1, where={"kind": "hazard"})[0]
    alert = {"alert": doc.metadata["name"], "kind": doc.metadata["kind"],
             "category": doc.metadata.get("category"), "detail": doc.page_content,
             "score": round(score, 4), "source": "EdgeTour-RAG mock dispatch"}
    print("sending:", json.dumps(alert, indent=2))
    resp = requests.post("http://127.0.0.1:8765/webhook", json=alert, timeout=10)
    print("webhook status:", resp.status_code)
    print("receiver got:", json.dumps(received, indent=2))
    server.shutdown()