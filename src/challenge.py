"""A small authored challenge set, written outside the generator's templates. All parties are invented."""
import json
from pathlib import Path

from gpsr import KEYS

CASES = [
    ("""Ceramic plant pot set of 3
Matte glaze, drainage holes included.
We are Terra Nova Keramik GmbH and we fire every pot ourselves at Töpferweg 4, 50667 Cologne, Germany. Write to hallo@terranova.example
Ref TN-3381. Fragile: broken pieces have sharp edges, keep away from small children.""",
     dict(manufacturer_in_eu=True, manufacturer_name="Terra Nova Keramik GmbH",
          manufacturer_postal="Töpferweg 4, 50667 Cologne, Germany", manufacturer_contact="hallo@terranova.example",
          product_id="TN-3381", safety_warning="Fragile: broken pieces have sharp edges, keep away from small children.")),
    ("""Boxing gloves 12 oz
Genuine leather, stitched in Sialkot. Great for sparring!
Questions? Use the marketplace chat.""", {}),
    ("""Kids scooter, foldable
Product built by Hangzhou Rolling Toys Co., Ltd., No. 88 Wenyi Road, 310000 Hangzhou, China.
Our person responsible for the EU market is Klein Compliance B.V., Havenstraat 12, 3511 Utrecht, Netherlands, gpsr@kleincompliance.example
Always wear a helmet. Max load 50 kg.""",
     dict(manufacturer_in_eu=False, manufacturer_name="Hangzhou Rolling Toys Co., Ltd.",
          manufacturer_postal="No. 88 Wenyi Road, 310000 Hangzhou, China",
          rp_name="Klein Compliance B.V.", rp_postal="Havenstraat 12, 3511 Utrecht, Netherlands",
          rp_contact="gpsr@kleincompliance.example", safety_warning="Always wear a helmet.")),
    ("""Wireless earbuds
30 hour battery. Model AX-900.
Seller: TopDeals Store, 5 Rue Verte, 69001 Lyon, France, sales@topdeals.example
Made in China.""", dict(product_id="AX-900")),
    ("""Cast iron skillet 26 cm
Brand owner and manufacturer: Anatolia Dokum A.S. - web: www.anatoliadokum.example
The handle becomes very hot, always use a cloth.
Item no. ADK-2601""",
     dict(manufacturer_name="Anatolia Dokum A.S.", manufacturer_contact="www.anatoliadokum.example",
          product_id="ADK-2601", safety_warning="The handle becomes very hot, always use a cloth.")),
    ("""Hand knitted wool scarf
Warm, soft and 180 cm long. Warning: may cause compliments!
Maker: Lahore Loom House, 14 Canal Bank Road, 54000 Lahore, Pakistan, orders@loomhouse.example""",
     dict(manufacturer_in_eu=False, manufacturer_name="Lahore Loom House",
          manufacturer_postal="14 Canal Bank Road, 54000 Lahore, Pakistan", manufacturer_contact="orders@loomhouse.example")),
    ("""Aroma diffuser 300 ml
Quiet ultrasonic mist. Unplug before cleaning or refilling.
Manufactured by PureAir Devices LLC, 410 Pine Street, 78701 Austin, USA
EU rep: Nordlicht Handels GmbH, contact eu@nordlicht.example
SKU PAD-300W""",
     dict(manufacturer_in_eu=False, manufacturer_name="PureAir Devices LLC",
          manufacturer_postal="410 Pine Street, 78701 Austin, USA", rp_name="Nordlicht Handels GmbH",
          rp_contact="eu@nordlicht.example", product_id="PAD-300W",
          safety_warning="Unplug before cleaning or refilling.")),
    ("""Wooden chopping board
Olive wood, each one unique.
Returns: send to Lagerweg 9, 04109 Leipzig, Germany.
Producer Falegnameria Ulivo S.r.l., Via dei Mastri 3, 37121 Verona, Italy.""",
     dict(manufacturer_in_eu=True, manufacturer_name="Falegnameria Ulivo S.r.l.",
          manufacturer_postal="Via dei Mastri 3, 37121 Verona, Italy")),
    ("""USB desk fan
Three speeds, very quiet. Order now!
Art. No. FN-55
Imported to the EU by Iberia Import S.L., Calle Sol 21, 46001 Valencia, Spain, legal@iberiaimport.example""",
     dict(product_id="FN-55", rp_name="Iberia Import S.L.", rp_postal="Calle Sol 21, 46001 Valencia, Spain",
          rp_contact="legal@iberiaimport.example")),
    ("""Inflatable pool 2 m
Fun for the whole family. Children must be supervised by an adult at all times.
Yiwu Splash Products Co., Ltd. manufactures this pool (service@yiwusplash.example).""",
     dict(manufacturer_name="Yiwu Splash Products Co., Ltd.", manufacturer_contact="service@yiwusplash.example",
          safety_warning="Children must be supervised by an adult at all times.")),
    ("""Soy wax melts, vanilla
Pack of 8. Distributed by HappyHome Ltd, 2 King Road, Leeds, United Kingdom.
Batch 2026-114""", dict(product_id="2026-114")),
    ("""Resistance band set
Five strengths with carry bag.
Manufacturer: FlexFit Sports Pvt Ltd, 7 MIDC Area, 411019 Pune, India, care@flexfit.example
EU Responsible Person: Polska Zgodność Sp. z o.o., ul. Długa 5, 80-001 Gdansk, Poland, rp@zgodnosc.example
Model FF-5B
Inspect bands before each use; a snapped band can cause eye injury.""",
     dict(manufacturer_in_eu=False, manufacturer_name="FlexFit Sports Pvt Ltd",
          manufacturer_postal="7 MIDC Area, 411019 Pune, India", manufacturer_contact="care@flexfit.example",
          rp_name="Polska Zgodność Sp. z o.o.", rp_postal="ul. Długa 5, 80-001 Gdansk, Poland",
          rp_contact="rp@zgodnosc.example", product_id="FF-5B",
          safety_warning="Inspect bands before each use; a snapped band can cause eye injury.")),
]


def examples():
    rows = []
    for listing, partial in CASES:
        gold = {k: partial.get(k) for k in KEYS}
        for key, value in gold.items():
            if isinstance(value, str):
                assert value in listing, f"gold quote not in listing: {key}={value!r}"
        rows.append({"listing": listing, "gold": gold})
    return rows


if __name__ == "__main__":
    path = Path(__file__).resolve().parent.parent / "data" / "challenge.jsonl"
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in examples())
    print(f"challenge: {len(CASES)} examples")
