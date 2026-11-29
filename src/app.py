"""ListingPass local web app. Run: python app.py, then open http://127.0.0.1:8000"""
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import gpsr
from ollama_client import MODEL, ask

PAGE = Path(__file__).resolve().parent / "index.html"
HOST, PORT = "127.0.0.1", 8000

LABELS = {
    "manufacturer_name": ("Manufacturer name", "Manufacturer:", "[ADD MANUFACTURER NAME]"),
    "manufacturer_postal": ("Manufacturer postal address", "Manufacturer address:", "[ADD STREET, POSTCODE, CITY, COUNTRY]"),
    "manufacturer_contact": ("Manufacturer email or website", "Manufacturer contact:", "[ADD EMAIL OR WEBSITE]"),
    "rp_name": ("EU responsible person", "EU Responsible Person:", "[ADD EU RESPONSIBLE PERSON]"),
    "rp_postal": ("EU responsible person address", "EU Responsible Person address:", "[ADD EU POSTAL ADDRESS]"),
    "rp_contact": ("EU responsible person email or website", "EU Responsible Person contact:", "[ADD EMAIL OR WEBSITE]"),
    "product_id": ("Product identifier", "Model:", "[ADD MODEL, BATCH OR SERIAL NUMBER]"),
    "safety_warning": ("Warning or safety information", "Safety information:", "[ADD WARNINGS THAT APPLY TO THIS PRODUCT]"),
}


def report(listing, output):
    """Turn model output into a report. A quote that is not in the listing is never accepted."""
    parsed = gpsr.parse(output)
    if parsed is None:
        return {"error": "The model reply could not be read. Please check this listing by hand."}
    states = gpsr.statuses(parsed)
    items = []
    for field in gpsr.FIELDS:
        label, prefix, placeholder = LABELS[field]
        state, quote = states[field], parsed.get(field)
        if state == "present" and (not isinstance(quote, str) or not gpsr.grounded(quote, listing)):
            state = "review"
        if state != "not_required" and "[ADD " in str(quote):
            state, quote = "missing", None  # an unfilled placeholder is not information
        items.append({"field": field, "label": label, "status": state, "quote": quote,
                      "prefix": prefix, "placeholder": placeholder})
    needed = [i for i in items if i["status"] != "not_required"]
    found = sum(i["status"] == "present" for i in needed)
    return {"items": items, "found": found, "needed": len(needed)}


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, content_type="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self.reply(200, PAGE.read_bytes(), "text/html")
        else:
            self.reply(404, {"error": "not found"})

    def do_POST(self):
        # JSON-only and local-host-only, so other websites cannot drive the model.
        if (self.path != "/api/check" or self.headers.get("Host") not in (f"{HOST}:{PORT}", f"localhost:{PORT}")
                or not self.headers.get("Content-Type", "").startswith("application/json")):
            return self.reply(404, {"error": "not found"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > 20000:
                return self.reply(413, {"error": "Listing is too long."})
            listing = json.loads(self.rfile.read(length))["listing"].replace("\r\n", "\n").strip()
            if not listing or len(listing) > 4000:
                return self.reply(400, {"error": "Paste a listing of up to 4000 characters."})
            start = time.time()
            result = report(listing, ask(listing, MODEL_NAME)["response"])
            result["seconds"] = round(time.time() - start, 1)
            self.reply(200, result)
        except (ValueError, KeyError, AttributeError, TypeError):
            self.reply(400, {"error": "Bad request."})
        except OSError as error:
            self.reply(502, {"error": f"Could not reach Ollama. Is it running? ({error})"})

    def log_message(self, *args):
        pass


MODEL_NAME = sys.argv[1] if len(sys.argv) > 1 else MODEL

if __name__ == "__main__":
    print(f"ListingPass running at http://{HOST}:{PORT} using model '{MODEL_NAME}'")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
