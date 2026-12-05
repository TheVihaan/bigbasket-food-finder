"""Hand check of the 15 saved food answers in test_results.csv -> answer_check.csv.

For every product an answer recommends:
- fits: does it fit the question? (judged by reading the source, marked with AI help)
- claims_ok: is every claim on that line in the source? Checked here by code: the product name,
  brand, price and any quoted "Product text says" words must appear in the cited product's data.
"""
import csv
import re

import rag

# Judgement for each (question, Excel row). Anything not listed is marked "yes".
NOT_A_CLEAN_FIT = {
    ("snack for kids without maida", 4788):
        "partly: a kids' breakfast cereal (sub-category Kids Cereal), not sold as a snack",
}
REASONS = {
    "cooking oil for daily use": "an edible cooking oil",
    "green tea under Rs 300": "green tea below Rs 300",
    "masala for chicken curry": "a masala whose text mentions chicken curry",
    "healthy breakfast with oats": "an oat breakfast item",
    "fruit juice with no added sugar": "juice whose name or text says no added sugar",
    "basmati rice": "basmati rice",
    "dark chocolate gift under 500": "dark chocolate below Rs 500, sold as a gift pack or in the gifts aisle",
    "snack for kids without maida": "a snack whose text says no maida",
    "paneer": "paneer itself",
    "atta for soft rotis": "whole wheat atta for rotis",
    "ghee for making sweets": "ghee itself; its text says it is used to make sweets",
    "gluten free flour": "flour that says gluten free",
    "sugar free biscuits": "a biscuit that says sugar free",
    "eggless cake mix": "an eggless cake mix",
    "something spicy to eat with tea": "a spicy snack whose text says tea-time snack",
}

catalogue = {}
with open(rag.DATA_FILE, encoding="utf-8-sig", newline="") as f:
    for row_number, row in enumerate(csv.DictReader(f), start=2):
        catalogue[row_number] = row


def squash(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


out = []
with open(rag.HERE / "test_results.csv", encoding="utf-8-sig") as f:
    for result in csv.DictReader(f):
        if result["type"] != "supported":
            continue
        q = result["question"]
        source_rows = [int(x) for x in re.findall(r"row (\d+):", result["sources"])]
        for line in result["answer"].splitlines():
            cited = re.findall(r"\[(\d+)\]", line)
            if not cited:
                continue
            row = source_rows[int(cited[0]) - 1]
            p = catalogue[row]
            everything = squash(" ".join(p[k] for k in ("product", "brand", "description")))
            problems = []
            if squash(p["product"]) not in squash(line):
                problems.append("name differs")
            prices = [float(x.replace(",", "")) for x in re.findall(r"Rs\.?\s*(\d[\d,]*(?:\.\d+)?)", line)]
            if any(abs(x - float(p["sale_price"])) > 0.5 for x in prices):
                problems.append("price differs")
            for quote in re.findall(r'"([^"]+)"', line):
                if squash(quote) not in everything:
                    problems.append(f'quote "{quote}" not found')
            extra = squash(re.sub(r"\[\d+\]|Rs\.?\s*[\d,.]+|Product text says:?|\"[^\"]*\"|Brand:", " ", line))
            for word in set(extra.split()) - set(everything.split()):  # words not from the source
                problems.append(f'word "{word}" not in source')
            fit = NOT_A_CLEAN_FIT.get((q, row), f"yes: {REASONS[q]}")
            out.append({"question": q, "excel_row": row, "product": p["product"], "brand": p["brand"],
                        "price": p["sale_price"], "answer_line": line.strip(), "fits": fit,
                        "claims_ok": "yes" if not problems else "no: " + "; ".join(problems)})

with open(rag.HERE / "answer_check.csv", "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=out[0].keys())
    writer.writeheader()
    writer.writerows(out)

fits = sum(r["fits"].startswith("yes") for r in out)
claims = sum(r["claims_ok"] == "yes" for r in out)
print(f"{len(out)} recommended products in {len({r['question'] for r in out})} answers")
print(f"fit the question: {fits} of {len(out)}")
print(f"every claim found in the source: {claims} of {len(out)}")
for r in out:
    if not r["fits"].startswith("yes") or r["claims_ok"] != "yes":
        print("-", r["question"], "| row", r["excel_row"], "|", r["fits"], "|", r["claims_ok"])
