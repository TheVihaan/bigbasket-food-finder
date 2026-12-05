"""Shows the top 3 products from keyword search, meaning search and the two combined."""
import rag

QUERIES = ["snack for kids without maida", "something to drink to cool down in summer",
           "quick dinner when too tired to cook", "ghee for making sweets", "something spicy to eat with tea"]

r = rag.build_retriever()
for q in QUERIES:
    print("\n##", q)
    words = [r.chunks[i]["product"]["product"] for i in r.keywords.search(q, 3)]
    meaning = [r.chunks[r.position[i]]["product"]["product"] for i, _ in r.store.search(q, 3)]
    both = [c["product"]["product"] for c in r.retrieve(q, 3)[0]]
    for label, names in (("keyword", words), ("meaning", meaning), ("hybrid", both)):
        print(f"{label:8}", " | ".join(n[:55] for n in names))
