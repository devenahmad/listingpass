"""Score the quantized model running in Ollama on this machine, and record speed."""
import json
import statistics
import sys
import time
from pathlib import Path

import gpsr
from ollama_client import MODEL, ask

ROOT = Path(__file__).resolve().parent.parent


def main(model=MODEL):
    results = {"model": model}
    ask("Warm up listing", model)
    for split in ("challenge", "test"):
        rows = [json.loads(l) for l in open(ROOT / "data" / f"{split}.jsonl", encoding="utf-8")]
        outputs, seconds, speeds = [], [], []
        for i, row in enumerate(rows, 1):
            start = time.time()
            reply = ask(row["listing"], model)
            seconds.append(time.time() - start)
            if reply.get("eval_duration"):
                speeds.append(reply["eval_count"] / reply["eval_duration"] * 1e9)
            outputs.append(reply["response"])
            print(f"{split} {i}/{len(rows)}", end="\r", flush=True)
        metrics = gpsr.score(rows, outputs)
        metrics["median_seconds_per_listing"] = round(statistics.median(seconds), 2)
        metrics["median_tokens_per_second"] = round(statistics.median(speeds), 1) if speeds else None
        results[split] = metrics
        (ROOT / "results").mkdir(exist_ok=True)
        (ROOT / "results" / f"local_{split}_outputs.json").write_text(
            json.dumps(outputs, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n{split}: {json.dumps({k: v for k, v in metrics.items() if k != 'per_field_accuracy_pct'})}")
        (ROOT / "results" / "local_q4_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # speed without any GPU, on the challenge listings
    rows = [json.loads(l) for l in open(ROOT / "data" / "challenge.jsonl", encoding="utf-8")]
    ask("Warm up listing", model, cpu_only=True)
    seconds, speeds = [], []
    for row in rows:
        start = time.time()
        reply = ask(row["listing"], model, cpu_only=True)
        seconds.append(time.time() - start)
        if reply.get("eval_duration"):
            speeds.append(reply["eval_count"] / reply["eval_duration"] * 1e9)
    results["cpu_only"] = {
        "examples": len(rows),
        "median_seconds_per_listing": round(statistics.median(seconds), 2),
        "median_tokens_per_second": round(statistics.median(speeds), 1) if speeds else None,
    }
    print("cpu only:", json.dumps(results["cpu_only"]))
    (ROOT / "results" / "local_q4_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:2])
