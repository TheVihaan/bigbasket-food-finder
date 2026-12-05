"""Compare top 3, 5 and 8: is each retrieved product a fit for the question? -> topk_results.csv

Run once to see the top 8 for the 15 food questions. Every result is then marked by hand in
topk_marks.csv (fits yes/no and a short reason, marked with AI help), and the scores are printed.
"""
import csv
import sys

import rag

QUESTIONS = {  # question: what counts as a fit
    "cooking oil for daily use": "an edible cooking oil",
    "green tea under Rs 300": "green tea below Rs 300",
    "masala for chicken curry": "a masala meant for chicken curry",
    "healthy breakfast with oats": "an oat breakfast item",
    "fruit juice with no added sugar": "juice whose text says no added sugar",
    "basmati rice": "basmati rice",
    "dark chocolate gift under 500": "dark chocolate below Rs 500",
    "snack for kids without maida": "a snack whose text says no maida",
    "paneer": "paneer itself, not paneer masala",
    "atta for soft rotis": "a roti flour",
    "ghee for making sweets": "ghee itself",
    "gluten free flour": "flour that says gluten free",
    "sugar free biscuits": "biscuit or cookie that says sugar free",
    "eggless cake mix": "eggless cake mix",
    "something spicy to eat with tea": "a spicy snack, not a tea",
}
MARKS = rag.HERE / "topk_marks.csv"

marks = {}
if MARKS.exists():
    with open(MARKS, encoding="utf-8-sig") as f:
        marks = {(r["question"], int(r["rank"])): r for r in csv.DictReader(f)}

if "--marked" not in sys.argv:  # collect the top 8 again and check nothing changed
    retriever = rag.build_retriever()
    rows = []
    for q, rule in QUESTIONS.items():
        results, similarity = retriever.retrieve(q, k=8)
        for rank, c in enumerate(results, start=1):
            p = c["product"]
            old = marks.get((q, rank), {})
            if old and int(old["excel_row"]) != p["row"]:
                old = {}  # the result changed, so it needs marking again
            rows.append({"question": q, "rule": rule, "rank": rank, "excel_row": p["row"],
                         "product": p["product"], "brand": p["brand"], "price": f"{p['price']:g}",
                         "sub_category": p["sub_category"], "fits": old.get("fits", ""),
                         "reason": old.get("reason", "")})
    with open(MARKS, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    marks = {(r["question"], r["rank"]): r for r in rows}

todo = [m for m in marks.values() if m["fits"] not in ("yes", "no")]
if todo:
    print(f"{len(todo)} results still need marking in {MARKS.name}")
    for m in todo:
        print(m["question"], "|", m["rank"], "|", m["excel_row"], "|", m["product"], "|", m["brand"],
              "| Rs", m["price"], "|", m["sub_category"])
    sys.exit()

summary = []
for k in (3, 5, 8):
    picked = [m for m in marks.values() if int(m["rank"]) <= k]
    fit = sum(m["fits"] == "yes" for m in picked)
    any_fit = sum(any(m["fits"] == "yes" and int(m["rank"]) <= k for m in marks.values() if m["question"] == q)
                  for q in QUESTIONS)
    all_fit = sum(all(m["fits"] == "yes" for m in picked if m["question"] == q) for q in QUESTIONS)
    summary.append({"top_k": k, "results": len(picked), "fitting": fit, "share_fitting": f"{fit / len(picked):.0%}",
                    "questions_with_a_fit": f"{any_fit} of {len(QUESTIONS)}",
                    "questions_all_fit": f"{all_fit} of {len(QUESTIONS)}",
                    "fitting_per_question": f"{fit / len(QUESTIONS):.1f}"})
    print(summary[-1])
with open(rag.HERE / "topk_results.csv", "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)
