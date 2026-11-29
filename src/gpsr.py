"""Shared logic: task definition, prompt, rules baseline and metrics (standard library only)."""
import json
import re

# Information an online offer must show under Article 19 of Regulation (EU) 2023/988.
# The product picture (also required) cannot be checked from text.
FIELDS = [
    "manufacturer_name", "manufacturer_postal", "manufacturer_contact",
    "rp_name", "rp_postal", "rp_contact",
    "product_id", "safety_warning",
]
RP_FIELDS = ["rp_name", "rp_postal", "rp_contact"]
KEYS = ["manufacturer_in_eu"] + FIELDS

SYSTEM = (
    "You check an online product listing for the information required by EU GPSR Article 19. "
    "Reply with only one JSON object with these keys in this order: " + ", ".join(KEYS) + ". "
    "Every value except manufacturer_in_eu is an exact quote copied from the listing, or null if the listing does not give it. "
    "The manufacturer is who makes the product, not the seller, distributor or returns address. "
    "rp is the EU responsible person (authorised representative or EU importer). "
    "contact is an email or web address. A country alone is not a postal address. "
    "manufacturer_in_eu is true or false based on the manufacturer's postal address, or null if there is none."
)


def build_prompt(listing):
    """Qwen3 chat format with thinking switched off. Training and local inference share it."""
    return (
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
        f"<|im_start|>user\n{listing}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def parse(text):
    """Return the first JSON object in the model output, or None."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start = text.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or not any(k in obj for k in FIELDS):
        return None
    return obj


def norm(s):
    return " ".join(str(s).lower().split()).strip(" .,;:")


def grounded(quote, listing):
    return norm(quote) in " ".join(listing.lower().split())


def statuses(obj):
    out = {}
    for f in FIELDS:
        if f in RP_FIELDS and obj.get("manufacturer_in_eu") is True:
            out[f] = "not_required"
        else:
            out[f] = "present" if obj.get(f) else "missing"
    return out


def score(examples, outputs):
    """examples: [{listing, gold}], outputs: raw model strings or dicts."""
    n = len(examples)
    valid = field_ok = exact = tp = pred_missing = gold_missing = 0
    quotes = fake = value_ok = value_total = 0
    per_field = {f: 0 for f in FIELDS}
    for ex, out in zip(examples, outputs):
        pred = out if isinstance(out, dict) else parse(out)
        gold_s = statuses(ex["gold"])
        gold_missing += sum(v == "missing" for v in gold_s.values())
        if pred is None:
            continue
        valid += 1
        pred_s = statuses(pred)
        for f in FIELDS:
            ok = pred_s[f] == gold_s[f]
            field_ok += ok
            per_field[f] += ok
            if pred_s[f] == "missing":
                pred_missing += 1
                tp += gold_s[f] == "missing"
            q = pred.get(f)
            if q:
                quotes += 1
                fake += not grounded(q, ex["listing"])
                g = ex["gold"].get(f)
                if g:
                    value_total += 1
                    a, b = norm(q), norm(g)
                    value_ok += bool(a) and (a in b or b in a)
        exact += pred_s == gold_s

    def pct(a, b):
        return round(100 * a / b, 1) if b else 0.0

    precision, recall = pct(tp, pred_missing), pct(tp, gold_missing)
    return {
        "examples": n,
        "valid_json_pct": pct(valid, n),
        "field_accuracy_pct": pct(field_ok, n * len(FIELDS)),
        "exact_listing_pct": pct(exact, n),
        "missing_precision_pct": precision,
        "missing_recall_pct": recall,
        "missing_f1_pct": round(2 * precision * recall / (precision + recall), 1) if precision + recall else 0.0,
        "correct_quote_pct": pct(value_ok, value_total),
        "unverifiable_quote_pct": pct(fake, quotes),
        "per_field_accuracy_pct": {f: pct(c, n) for f, c in per_field.items()},
    }


# ---------------------------------------------------------------- rules baseline
EMAIL_OR_URL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]*\w|(?:https?://|www\.)[^\s,;)]*[^\s,;).]")
MAKER = re.compile(r"\b(?:manufacturer|manufactured by|made by|produced by|producer|maker|mfr\.?)\s*(?:is|:|-)?\s*", re.I)
RESPONSIBLE = re.compile(
    r"\b(?:eu responsible person|responsible person|authori[sz]ed representative|eu representative|"
    r"eu importer|imported into the eu by|importer|responsible in the eu)\s*(?:\([^)]*\))?\s*(?:is|:|-)?\s*", re.I)
PRODUCT_ID = re.compile(
    r"\b(?:model(?: no\.?| number)?|sku|art(?:icle)?\.? ?(?:no\.?|number)|item (?:no\.?|code|number)|"
    r"batch(?: no\.?)?|ref(?:erence)?\.?|type|serial(?: no\.?)?)\s*[:#]?\s*([A-Z0-9][A-Z0-9/-]*\d[A-Z0-9/-]*)", re.I)
WARNING = re.compile(r"warning|caution|keep (?:away|out)|not suitable|choking|do not |hazard|supervision", re.I)
EU_COUNTRIES = re.compile(
    r"\b(austria|belgium|bulgaria|croatia|cyprus|czechia|czech republic|denmark|estonia|finland|france|germany|"
    r"greece|hungary|ireland|italy|latvia|lithuania|luxembourg|malta|netherlands|poland|portugal|romania|slovakia|"
    r"slovenia|spain|sweden)\b", re.I)


def _party(lines, pattern):
    for i, line in enumerate(lines):
        m = pattern.search(line)
        if not m or not line[m.end():].strip():
            continue
        rest = line[m.end():].strip()
        email = EMAIL_OR_URL.search(rest)
        contact = email.group(0) if email else None
        if not contact and i + 1 < len(lines):
            nxt = lines[i + 1]
            if not MAKER.search(nxt) and not RESPONSIBLE.search(nxt):
                e = EMAIL_OR_URL.search(nxt)
                contact = e.group(0) if e else None
        if email:
            rest = rest[:email.start()]
        rest = re.split(r"\b(?:e-?mail|web|website|contact)\b", rest, flags=re.I)[0].strip(" ,;|.-")
        parts = re.split(r"\s*(?:,|\||;| at )\s*", rest, maxsplit=1)
        name = parts[0].strip() or None
        postal = parts[1].strip() if len(parts) > 1 and re.search(r"\d", parts[1]) else None
        return name, postal, contact
    return None, None, None


def rules_check(listing):
    lines = [l.strip() for l in re.split(r"\n|(?<=[a-z0-9)]\.)\s+(?=[A-Z])", listing) if l.strip()]
    mn, mp, mc = _party(lines, MAKER)
    rn, rp, rc = _party(lines, RESPONSIBLE)
    pid = PRODUCT_ID.search(listing)
    warn = next((l for l in lines if WARNING.search(l)), None)
    return {
        "manufacturer_in_eu": bool(EU_COUNTRIES.search(mp)) if mp else None,
        "manufacturer_name": mn, "manufacturer_postal": mp, "manufacturer_contact": mc,
        "rp_name": rn, "rp_postal": rp, "rp_contact": rc,
        "product_id": pid.group(1) if pid else None, "safety_warning": warn,
    }
