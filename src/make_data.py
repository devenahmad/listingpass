"""Generate synthetic listings. All companies, addresses and contacts are invented.

The test split uses products, labels, sentence patterns and name parts that never appear in training.
"""
import json
import random
from pathlib import Path

from gpsr import KEYS

# product -> (descriptions, real safety warnings)
TRAIN_PRODUCTS = {
    "LED desk lamp": (["Dimmable lamp with three colour modes.", "Flexible neck and USB charging port."],
                      ["Do not use in damp rooms.", "Warning: risk of electric shock if the casing is opened."]),
    "wooden building blocks": (["50 smooth blocks in bright colours.", "Solid beech wood set for creative play."],
                               ["Warning: not suitable for children under 3 years, small parts, choking hazard."]),
    "scented soy candle": (["Hand poured with lavender oil.", "Burns for about 40 hours."],
                           ["Never leave a burning candle unattended.", "Keep out of reach of children and pets."]),
    "stainless steel water bottle": (["Keeps drinks cold for 24 hours.", "750 ml, leak proof lid."],
                                     ["Caution: do not fill with carbonated drinks."]),
    "yoga mat": (["Non slip surface, 6 mm thick.", "Light and easy to roll."],
                 ["Keep away from open flames."]),
    "phone charger": (["20 W fast charging adapter.", "Compact wall plug."],
                      ["For indoor use only. Do not cover during charging."]),
    "kitchen knife": (["20 cm forged blade.", "Comfortable full tang handle."],
                      ["Caution: very sharp blade, keep away from children."]),
    "baby blanket": (["Soft cotton blanket, 90 x 90 cm.", "Machine washable."],
                     ["Keep away from fire. Do not use as a sleeping bag."]),
    "garden hose": (["20 m hose with spray nozzle.", "Kink resistant."],
                    ["Do not use for drinking water."]),
    "ceramic mug": (["Glazed mug, 330 ml.", "Hand painted pattern."],
                    ["Caution: handle gets hot after microwave use."]),
    "bike helmet": (["Adjustable fit with 18 vents.", "Weighs only 280 g."],
                    ["Replace the helmet after any impact."]),
    "electric kettle": (["1.7 L kettle with auto shut off.", "Brushed steel finish."],
                        ["Warning: hot surface and steam. Do not immerse in water."]),
}
TEST_PRODUCTS = {
    "leather football": (["Hand stitched size 5 match ball.", "Training ball with durable cover."],
                         ["Inflate only with a suitable pump and do not over inflate."]),
    "plush teddy bear": (["35 cm soft toy with embroidered face.", "A cuddly friend for bedtime."],
                         ["Warning: not suitable for children under 36 months due to small parts."]),
    "cordless drill": (["18 V drill with two batteries.", "Two speed gearbox."],
                       ["Wear eye protection. Keep batteries away from heat."]),
    "surgical style scissors": (["Stainless steel craft scissors from Sialkot style forging.", "Fine tips for detail work."],
                                ["Sharp points: keep out of reach of children."]),
    "hair straightener": (["Ceramic plates heat in 30 seconds.", "Auto off after one hour."],
                          ["Caution: plates reach 220 C. Do not use near water."]),
    "camping stove": (["Compact gas stove for hiking.", "Folds flat into a small pouch."],
                      ["Danger: use outdoors only, risk of carbon monoxide poisoning."]),
}

NAME_A = {"train": ["Bright", "Nova", "Green", "Urban", "Blue", "Prime", "Silver", "Cedar", "Luma", "Orbit", "Maple", "Zen"],
          "test": ["Harbor", "Falcon", "Indus", "Cobalt", "Meadow", "Summit", "Quartz", "Ember"]}
NAME_B = {"train": ["Home", "Works", "Craft", "Living", "Gear", "Line", "Goods", "Tech"],
          "test": ["Forge", "Supply", "Industries", "Makers"]}
SUFFIX = {"China": ["Co., Ltd."], "Pakistan": ["(Pvt) Ltd"], "Turkey": ["A.S."], "USA": ["LLC", "Inc."],
          "India": ["Pvt Ltd"], "United Kingdom": ["Ltd"], "Germany": ["GmbH"], "Italy": ["S.r.l."],
          "Poland": ["Sp. z o.o."], "Netherlands": ["B.V."], "Spain": ["S.L."], "France": ["SARL"]}
CITIES = {"China": ["Shenzhen", "Ningbo", "Yiwu"], "Pakistan": ["Sialkot", "Faisalabad", "Lahore"],
          "Turkey": ["Izmir", "Bursa"], "USA": ["Austin", "Denver"], "India": ["Jaipur", "Pune"],
          "United Kingdom": ["Leeds", "Bristol"], "Germany": ["Hamburg", "Cologne", "Leipzig"],
          "Italy": ["Bologna", "Verona"], "Poland": ["Lodz", "Gdansk"], "Netherlands": ["Utrecht", "Breda"],
          "Spain": ["Valencia", "Bilbao"], "France": ["Lyon", "Nantes"]}
NON_EU = ["China", "Pakistan", "Turkey", "USA", "India", "United Kingdom"]
EU = ["Germany", "Italy", "Poland", "Netherlands", "Spain", "France"]
STREETS = ["Industrial Road", "Station Street", "Market Lane", "Mill Way", "Harbour Avenue", "Canal Street", "Park Road"]

LABELS = {
    "train": {
        "maker": ["Manufacturer:", "Manufactured by", "Made by", "Producer:", "Manufacturer -", "This product is made by"],
        "rp": ["EU Responsible Person:", "Authorised Representative:", "EU importer:", "Responsible person in the EU:",
               "EU representative:", "Imported into the EU by"],
        "id": ["Model:", "SKU:", "Article number:", "Item code:", "Batch:", "Model number"],
    },
    "test": {
        "maker": ["Mfr.:", "Produced by", "Our factory partner and legal manufacturer:", "Who makes it:", "Manufacturer:"],
        "rp": ["EC REP:", "For EU compliance please contact our appointed representative", "EU Responsible Person -",
               "Responsible economic operator (EU):", "EU importer:"],
        "id": ["Ref.", "Type:", "Product code", "Serial no.", "MPN:"],
    },
}
FILLER = {
    "train": ["Free shipping on orders over 30 euros.", "30 day returns.", "Great gift idea!", "Limited stock, order today.",
              "Rated 4.8 by our customers.", "Available in several colours."],
    "test": ["Ships within 24 hours.", "Loved by thousands.", "Two year guarantee included.", "New season design."],
}
FAKE_WARNINGS = {
    "train": ["Warning: you will not want to give it back!", "Caution: prices may rise soon."],
    "test": ["Warning: seriously addictive style!", "Do not miss this deal."],
}


def company(rng, split, countries):
    country = rng.choice(countries)
    a, b = rng.choice(NAME_A[split]), rng.choice(NAME_B[split])
    name = f"{a}{rng.choice([' ', ''])}{b} {rng.choice(SUFFIX[country])}"
    postal = f"{rng.randint(1, 240)} {rng.choice(STREETS)}, {rng.randint(10000, 99999)} {rng.choice(CITIES[country])}, {country}"
    domain = f"{a}{b}".lower() + ".example"
    contact = rng.choice([f"info@{domain}", f"safety@{domain}", f"support@{domain}", f"www.{domain}"])
    return name, postal, contact


def party_text(rng, split, label, name, postal, contact):
    """Join the parts that exist, in one of several layouts."""
    parts = [p for p in (name, postal, contact) if p]
    if not name:
        if postal and contact:
            return f"{label} {postal}. {contact}"
        return f"{label} {parts[0]}"
    style = rng.randrange(4)
    if split == "test" and style == 0:
        return f"{label} {name}" + (f" | {postal}" if postal else "") + (f"\nReach them: {contact}" if contact else "")
    if style == 1:
        return f"{label} {name}" + (f", {postal}" if postal else "") + (f"\nEmail: {contact}" if contact else "")
    if style == 2:
        return f"{label} {name}" + (f" at {postal}" if postal else "") + (f" (contact: {contact})" if contact else "")
    return f"{label} " + ", ".join(parts)


def make_example(rng, split):
    products = TRAIN_PRODUCTS if split == "train" else TEST_PRODUCTS
    product = rng.choice(list(products))
    descriptions, warnings = products[product]
    gold = {k: None for k in KEYS}
    blocks = []
    keep_all = rng.random() < 0.15  # some listings are complete

    def has(p):
        return keep_all or rng.random() < p

    # manufacturer
    in_eu = rng.random() < 0.3
    m_name, m_postal, m_contact = company(rng, split, EU if in_eu else NON_EU)
    if has(0.85):
        postal = m_postal if has(0.75) else None
        contact = m_contact if has(0.7) else None
        blocks.append(party_text(rng, split, rng.choice(LABELS[split]["maker"]), m_name, postal, contact))
        gold.update(manufacturer_name=m_name, manufacturer_postal=postal, manufacturer_contact=contact,
                    manufacturer_in_eu=in_eu if postal else None)
    elif rng.random() < 0.6:
        blocks.append(f"Made in {m_postal.rsplit(', ', 1)[1]}.")  # origin only, not a manufacturer

    # EU responsible person
    if (not in_eu and has(0.65)) or (in_eu and rng.random() < 0.08):
        r_name, r_postal, r_contact = company(rng, split, EU)
        postal = r_postal if has(0.8) else None
        contact = r_contact if has(0.75) else None
        blocks.append(party_text(rng, split, rng.choice(LABELS[split]["rp"]), r_name, postal, contact))
        gold.update(rp_name=r_name, rp_postal=postal, rp_contact=contact)

    if has(0.7):
        pid = f"{''.join(rng.choice('ABCDEFGHKLMNPRSTVX') for _ in range(rng.randint(2, 3)))}-{rng.randint(100, 99999)}"
        blocks.append(f"{rng.choice(LABELS[split]['id'])} {pid}")
        gold["product_id"] = pid
    if has(0.65):
        w = rng.choice(warnings)
        blocks.append(w)
        gold["safety_warning"] = w

    # distractors: things that look like compliance information but are not
    if rng.random() < 0.3:
        s_name, s_postal, s_contact = company(rng, split, EU + NON_EU)
        blocks.append(rng.choice([f"Sold by {s_name}, {s_postal}.", f"Seller: {s_name}, {s_contact}",
                                  f"Distributed by {s_name}, {s_postal}"]))
    if rng.random() < 0.25:
        _, s_postal, _ = company(rng, split, EU)
        blocks.append(rng.choice([f"Returns address: {s_postal}", f"Ships from our warehouse at {s_postal}."]))
    if rng.random() < 0.2:
        blocks.append("Questions? Send us a message through the marketplace.")
    if rng.random() < 0.2:
        blocks.append(rng.choice(FAKE_WARNINGS[split]))

    blocks += rng.sample(FILLER[split], rng.randint(0, 2))
    rng.shuffle(blocks)
    title = f"{rng.choice(['New', 'Premium', 'Classic', 'Handy', ''])} {product}".strip()
    title = title[0].upper() + title[1:]
    sep = "\n" if rng.random() < 0.75 else " "
    if sep == " ":
        blocks = [b if b.endswith((".", "!", "?")) else b + "." for b in blocks]
    listing = f"{title}\n{rng.choice(descriptions)}\n" + sep.join(blocks)
    return {"listing": listing, "gold": gold}


def generate(out_dir, n_train=1600, n_test=200, seed=7):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split, n, offset in (("train", n_train, 0), ("test", n_test, 1)):
        rng = random.Random(seed + offset)
        rows, seen = [], set()
        while len(rows) < n:
            ex = make_example(rng, split)
            if ex["listing"] not in seen:
                seen.add(ex["listing"])
                rows.append(ex)
        with open(out / f"{split}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"{split}: {len(rows)} examples")


if __name__ == "__main__":
    generate(Path(__file__).resolve().parent.parent / "data")
