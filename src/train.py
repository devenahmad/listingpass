"""Base evaluation, LoRA fine-tuning, tuned evaluation and merged export. Runs on a free Colab T4."""
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

import gpsr

MODEL = "Qwen/Qwen3-1.7B"
EPOCHS, BATCH, ACCUM, LR, RANK, SEED = 2, 8, 1, 2e-4, 16, 7
OUT = Path("outputs")


def read(name):
    with open(f"data/{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def encode(tok, ex):
    prompt = tok(gpsr.build_prompt(ex["listing"]), add_special_tokens=False).input_ids
    answer = tok(json.dumps(ex["gold"], ensure_ascii=False) + "<|im_end|>", add_special_tokens=False).input_ids
    return prompt + answer, [-100] * len(prompt) + answer


def batches(tok, rows, rng):
    encoded = [encode(tok, r) for r in rows]
    rng.shuffle(encoded)
    for i in range(0, len(encoded), BATCH):
        chunk = encoded[i:i + BATCH]
        width = max(len(x) for x, _ in chunk)
        ids = torch.tensor([x + [tok.pad_token_id] * (width - len(x)) for x, _ in chunk])
        mask = torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x, _ in chunk])
        labels = torch.tensor([y + [-100] * (width - len(y)) for _, y in chunk])
        yield ids.cuda(), mask.cuda(), labels.cuda()


@torch.no_grad()
def generate(model, tok, rows, size=16):
    model.eval()
    tok.padding_side = "left"
    outputs = []
    for i in range(0, len(rows), size):
        prompts = [gpsr.build_prompt(r["listing"]) for r in rows[i:i + size]]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            out = model.generate(**enc, max_new_tokens=320, do_sample=False, use_cache=True,
                                 eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"),
                                 pad_token_id=tok.pad_token_id)
        outputs += tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        print(f"  generated {len(outputs)}/{len(rows)}", end="\r")
    print()
    return outputs


def evaluate(label, model, tok, sets, results):
    for name, rows in sets.items():
        cache = OUT / f"{label}_{name}_outputs.json"
        if label == "base" and cache.exists():  # reuse base replies from an earlier run
            outputs = json.loads(cache.read_text(encoding="utf-8"))
        else:
            outputs = generate(model, tok, rows)
        metrics = gpsr.score(rows, outputs)
        results.setdefault(name, {})[label] = metrics
        (OUT / f"{label}_{name}_outputs.json").write_text(
            json.dumps(outputs, ensure_ascii=False, indent=1), encoding="utf-8")
        print(label, name, json.dumps({k: v for k, v in metrics.items() if k != "per_field_accuracy_pct"}))


def main():
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    OUT.mkdir(exist_ok=True)
    train_rows = read("train")
    sets = {"test": read("test"), "challenge": read("challenge")}
    results = {}
    for name, rows in sets.items():
        results[name] = {"rules": gpsr.score(rows, [gpsr.rules_check(r["listing"]) for r in rows])}

    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token_id is None:
        tok.pad_token = "<|endoftext|>"
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).cuda()
    revision = getattr(model.config, "_commit_hash", None)

    print("== base model, before training")
    evaluate("base", model, tok, sets, results)

    model = get_peft_model(model, LoraConfig(
        r=RANK, lora_alpha=2 * RANK, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    # recompute activations in the backward pass so training fits in a 16 GB T4
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    model.print_trainable_parameters()

    steps = math.ceil(len(train_rows) / BATCH) * EPOCHS
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, steps // 20, steps)
    scaler = torch.amp.GradScaler("cuda")
    model.config.use_cache = False
    model.train()
    torch.cuda.reset_peak_memory_stats()
    start, step = time.time(), 0
    for epoch in range(EPOCHS):
        for ids, mask, labels in batches(tok, train_rows, rng):
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            scaler.scale(loss / ACCUM).backward()
            step += 1
            if step % ACCUM == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
            if step % 25 == 0:
                print(f"epoch {epoch + 1} step {step}/{steps} loss {loss.item():.4f} {time.time() - start:.0f}s")
    results["training"] = {
        "base_model": MODEL, "revision": revision, "method": "LoRA", "rank": RANK, "alpha": 2 * RANK,
        "epochs": EPOCHS, "batch_size": BATCH, "learning_rate": LR, "seed": SEED,
        "train_examples": len(train_rows), "seconds": round(time.time() - start),
        "gpu": torch.cuda.get_device_name(0),
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }
    model.config.use_cache = True
    model.save_pretrained(OUT / "adapter")

    print("== fine-tuned model, after training")
    evaluate("finetuned", model, tok, sets, results)
    (OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    merged = model.merge_and_unload().half()
    merged.save_pretrained("merged")
    tok.save_pretrained("merged")
    print("done: outputs/results.json, outputs/adapter, merged/")


if __name__ == "__main__":
    main()
