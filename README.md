<img src="assets/logo.svg" alt="ListingPass" width="300">

# ListingPass

A GPSR pre-check for English product listings, built on a small fine-tuned Qwen model that runs locally.

Built for the Qwen Local Hackathon 2026 by [Muhammad Ahmad Ali](https://github.com/devenahmad) and [Bareera Joiya](https://github.com/Bareerajoiya).

## The problem

Online offers in the EU are expected to show who made a product, how to reach them, an EU responsible
person for non-EU manufacturers, a product identifier and safety information (Regulation (EU) 2023/988,
Article 19). Small sellers can easily leave one of these out.

ListingPass reads a listing, quotes what it finds, flags what is missing and lets the seller fix it and check again.
It is **not legal advice** and it cannot check the product picture.

## How it works

1. A LoRA fine-tune of `Qwen/Qwen3-1.7B` returns JSON with exact quotes from the listing, or `null`.
2. The app rejects any quote that does not appear in the listing.
3. The merged model is quantized to 4-bit GGUF and runs in Ollama.

## Data

All data is synthetic or authored for this project, with invented companies. No real seller or personal data.
The test split uses products, label wording and name parts that do not appear in training.

## Status

Training and local evaluation are in progress. Results will be added once measured.
