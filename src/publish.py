"""Upload the Q4 GGUF, LoRA adapter and measured results to Hugging Face."""
import json
import shutil
from pathlib import Path

from huggingface_hub import HfApi

api = HfApi()
user = api.whoami()["name"]
repo = f"{user}/listingpass-qwen3-1.7b-gpsr"
results = json.loads(Path("outputs/results.json").read_text(encoding="utf-8"))
t = results["training"]

rows = ["| Split | System | Field accuracy | Whole listing correct | Missing-info F1 | Valid JSON |", "|---|---|---:|---:|---:|---:|"]
for split in ("test", "challenge"):
    for system in ("rules", "base", "finetuned"):
        m = results[split][system]
        rows.append(f"| {split} ({m['examples']}) | {system} | {m['field_accuracy_pct']}% | {m['exact_listing_pct']}% | "
                    f"{m['missing_f1_pct']}% | {m['valid_json_pct']}% |")

card = f"""---
license: apache-2.0
base_model: Qwen/Qwen3-1.7B
language: [en]
tags: [qwen3, lora, gguf, gpsr, information-extraction]
---

# ListingPass: GPSR listing pre-check

Qwen3-1.7B fine-tuned with LoRA to read an English product listing and quote the information that
EU GPSR Article 19 expects an online offer to show. Missing items come back as null.
This is a pre-check tool, **not legal advice**. It cannot check product pictures.

## Files
- `listingpass-q4_k_m.gguf`: merged model, 4-bit (Q4_K_M), for Ollama or llama.cpp
- `adapter/`: LoRA adapter
- `results.json`: measured metrics

## Results (Transformers, fp16, before quantization)

{chr(10).join(rows)}

Both splits are synthetic or authored for this project; they are not real marketplace listings.

## Training
{t['train_examples']} synthetic examples, {t['epochs']} epochs, batch {t['batch_size']}, LR {t['learning_rate']}, LoRA rank {t['rank']},
{t['seconds']} s on {t['gpu']}, peak GPU memory {t['peak_gpu_memory_gb']} GB. Base revision `{t['revision']}`.
"""

folder = Path("release")
folder.mkdir(exist_ok=True)
shutil.copy("listingpass-q4_k_m.gguf", folder)
shutil.copy("outputs/results.json", folder)
shutil.copytree("outputs/adapter", folder / "adapter", dirs_exist_ok=True)
(folder / "adapter" / "README.md").unlink(missing_ok=True)
(folder / "README.md").write_text(card, encoding="utf-8")
api.create_repo(repo, exist_ok=True)
api.upload_folder(repo_id=repo, folder_path=str(folder))
print("published: https://huggingface.co/" + repo)
