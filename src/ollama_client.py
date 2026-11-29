"""Call the fine-tuned model in a local Ollama server."""
import json
import urllib.request

from gpsr import build_prompt

MODEL = "listingpass"
URL = "http://127.0.0.1:11434/api/generate"


def ask(listing, model=MODEL, cpu_only=False):
    options = {"temperature": 0, "num_predict": 320, "num_ctx": 2048, "stop": ["<|im_end|>"]}
    if cpu_only:
        options["num_gpu"] = 0  # keep every layer on the CPU
    body = json.dumps({
        "model": model, "prompt": build_prompt(listing), "raw": True, "stream": False, "options": options,
    }).encode()
    request = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.loads(response.read())
