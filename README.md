<img src="assets/logo.svg" alt="ListingPass" width="300">

# ListingPass

A GPSR pre-check for English product listings, built on a fine-tuned Qwen3-1.7B that runs locally.

Built for the Qwen Local Hackathon 2026 by [Muhammad Ahmad Ali](https://github.com/devenahmad) and [Bareera Joiya](https://github.com/Bareerajoiya).

## What it does
A seller pastes a product listing. ListingPass quotes the information EU GPSR Article 19 expects an online offer
to show, marks what is missing, and lets the seller add it and check again.

| Checked | Required when |
|---|---|
| Manufacturer name, postal address, email or website | Always |
| EU responsible person name, postal address, contact | The manufacturer is outside the EU or unknown |
| Product identifier (model, batch, SKU and similar) | Always |
| Warning or safety information | Flagged when none is found; the seller confirms whether any applies |

## Why we built it
Small sellers can leave out a manufacturer address, an EU responsible person or a safety note. The information is
written in many different ways, so fixed rules miss it. A small local model keeps listings on the seller's machine.

## How it works
```
listing text -> fine-tuned Qwen3-1.7B (Q4, Ollama) -> JSON of exact quotes or null
             -> grounding check (quote must be in the listing) -> report -> seller adds details -> re-check
```
- The model returns a quote for each item it finds, and `null` for what is not there.
- The app never accepts a quote that is not in the listing; it asks for a manual check.
- Unfilled `[ADD ...]` placeholders still count as missing.
- Checks are saved in a local SQLite file. The app has light and dark themes.

## Dataset
All data is synthetic or authored for this project, with invented companies. No real seller or personal data.

| Split | Examples | How it was made |
|---|---:|---|
| Train | 1600 | Generator, 12 product types, 6 manufacturer label wordings |
| Test | 200 | Generator, 6 other product types, partly new label wordings and new name parts |
| Challenge | 12 | Written separately from the generator templates |

The data includes traps on purpose: seller and distributor addresses, returns addresses, "Made in ..." with no
manufacturer, marketplace-message contacts and marketing lines that start with "Warning".

## Training
LoRA fine-tune of `Qwen/Qwen3-1.7B` (rank 16, 2 epochs, batch 8, learning rate 2e-4, gradient checkpointing) on a free
Colab T4, then merged and quantized to Q4_K_M. See `src/train.py`.

## Status
Training and local evaluation are in progress. Results will be added once measured.

## Limitations
English only. Product pictures are not checked. Evaluation data is synthetic or authored, not real marketplace
listings. The required-field list was compiled from secondary sources about Article 19. Not legal advice.

## Project structure
| Path | Purpose |
|---|---|
| `src/gpsr.py` | Task definition, prompt, rules baseline, metrics |
| `src/make_data.py`, `src/challenge.py` | Datasets |
| `src/train.py`, `src/publish.py`, `ListingPass_Colab.ipynb` | Training, evaluation, publishing |
| `src/app.py`, `src/index.html`, `src/history.py` | Local web app with SQLite history |
| `src/ollama_client.py`, `src/eval_local.py`, `Modelfile` | Local inference and laptop evaluation |
| `data/` | Train, test and challenge sets |

---

> **Note:** this project was fully vibe coded. We directed the work and followed what was happening at each step.
