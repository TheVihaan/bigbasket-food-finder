"""Checks the logic with made-up rows and a fake vector store. No downloads needed: python test_rag.py"""
import csv
import tempfile
from pathlib import Path

import rag


class FakeStore:
    def __init__(self, chunks, similarity=0.9):
        self.chunks, self.similarity = chunks, similarity

    def search(self, query, k, max_price=None):
        return [(c["id"], self.similarity) for c in self.chunks
                if max_price is None or c["product"]["price"] <= max_price][:k]


rows = [
    ["Test Oats", "Snacks & Branded Foods", "Cereal", "A", "150", "Oats for breakfast"],
    ["Test Oats", "Snacks & Branded Foods", "Cereal", "A", "150", "Oats for breakfast"],  # repeat
    ["Test Tea", "Beverages", "Tea", "B", "450", "green tea leaves " * 150],
    ["No Description", "Snacks & Branded Foods", "Chips", "C", "20", ""],
    ["Test Shampoo", "Beauty & Hygiene", "Hair", "D", "90", "not food"],
]
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "sample.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([rag.COLUMNS] + rows)
    products = rag.load_products(path)

assert [p["product"] for p in products] == ["Test Oats", "Test Tea"]
assert [p["row"] for p in products] == [2, 4]

parts = rag.split_words(" ".join(map(str, range(400))), size=180, overlap=30)
assert parts[0].split()[-30:] == parts[1].split()[:30]
assert parts[-1].split()[-1] == "399"
assert rag.split_words("short text") == ["short text"]

assert rag.price_limit("shampoo under Rs 300") == 300
assert rag.price_limit("rice below ₹1,000") == 1000
assert rag.price_limit("packs under 500 g") is None
assert rag.price_limit("snacks under 200 calories") is None
assert rag.price_limit("tea under 300 gift pack") == 300
assert rag.price_limit("green tea") is None

chunks = rag.make_chunks(products)
retriever = rag.Retriever(chunks, FakeStore(chunks))
found, _ = retriever.retrieve("green tea")
assert found[0]["product"]["product"] == "Test Tea"
assert len({c["product"]["row"] for c in found}) == len(found)
found, _ = retriever.retrieve("green tea under Rs 200")
assert all(c["product"]["price"] <= 200 for c in found)

assert rag.free_from("snack without maida") == ["maida"]
assert rag.free_from("juice with no added sugar") == ["sugar"]
assert rag.free_from("gluten free atta") == ["gluten"]
assert rag.free_from("eggless cake without maida or sugar") == ["egg", "maida", "sugar"]
assert rag.free_from("green tea under 300") == []
assert rag.label_claim("It does not have any maida or preservative", "maida")
assert rag.label_claim("no added maida, and no trans fat", "maida")
assert rag.label_claim("no colours or maida", "maida")
assert rag.label_claim("A maida-free biscuit", "maida")
assert rag.label_claim("Less than 5% Maida", "maida") is None
assert rag.label_claim("crunchy carrot crackers", "maida") is None
assert rag.label_claim("no preservatives, maida based", "maida") is None
assert rag.label_claim("this is not gluten free", "gluten") is None
silent = rag.make_chunks([{**products[0], "row": 9, "product": "Silent Crackers", "description": "crunchy snack"},
                          {**products[0], "row": 10, "product": "Clear Bites", "description": "snack with no maida"}])
found, _ = rag.Retriever(silent, FakeStore(silent)).retrieve("snack without maida")
assert [c["product"]["product"] for c in found] == ["Clear Bites"] and "Product text says" in found[0]["text"]

assert "Test Oats" not in [c["product"]["product"] for c in retriever.retrieve("oats under 150")[0]]
assert "Test Oats" in [c["product"]["product"] for c in retriever.retrieve("oats up to 150")[0]]

ok = lambda q, r: "Try Test Oats [1]"
assert rag.answer("  ", retriever, ok)["status"] == "empty"
assert rag.answer("oats", retriever, ok)["status"] == "answered"
assert rag.answer("oats", rag.Retriever(chunks, FakeStore(chunks, 0.1)), ok)["status"] == "declined"
assert rag.answer("oats", retriever, lambda q, r: rag.DECLINE)["status"] == "declined"


def broken(q, r):
    raise RuntimeError("no internet")


reply = rag.answer("oats", retriever, broken)
assert reply["status"] == "error" and reply["sources"]
print("All logic checks passed")
