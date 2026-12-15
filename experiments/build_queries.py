"""Builds the labelled test queries for the search experiments.

Run from the finder folder:  python -m experiments.build_queries
Reads  data/processed/catalogue.json and data/queries/concepts.json
Writes data/queries/queries.csv

Query types (200 in all):
  exact        50  a product name typed in full
  typo         50  a different product name with one spelling mistake
  synonym      40  everyday or generic terms ("cookies", "fizzy drink")
  translation  60  30 products named in French and in Spanish

A product counts as correct for a query when:
  exact / typo   its name is the same as the queried name (ignoring case)
  synonym / translation   its name has one of the words listed for that concept at the
                          start of a word
The word lists are in concepts.json so they can be read and corrected by hand.
"""
import csv
import json
import random
import re

CATALOGUE = "data/processed/catalogue.json"
CONCEPTS = "data/queries/concepts.json"
OUTPUT = "data/queries/queries.csv"
SEED = 2027

EXACT_COUNT = 50
TYPO_COUNT = 50


def clean(name):
    return re.sub(r"\s+", " ", name.strip().lower())


def add_typo(name, rng):
    """One mistake inside a word of five or more letters: swap, drop or double a letter."""
    words = name.split(" ")
    long_words = [i for i, w in enumerate(words) if len(w) >= 5 and w.isalpha()]
    if not long_words:
        return None
    i = rng.choice(long_words)
    word = words[i]
    pos = rng.randint(1, len(word) - 2)
    kind = rng.choice(["swap", "drop", "double"])
    if kind == "swap":
        word = word[:pos] + word[pos + 1] + word[pos] + word[pos + 2:]
    elif kind == "drop":
        word = word[:pos] + word[pos + 1:]
    else:
        word = word[:pos] + word[pos] + word[pos:]
    words[i] = word
    typo = " ".join(words)
    return typo if typo != name else None


def matching(products, words):
    """Codes of products whose name has a listed word at the start of a word.

    Matching from the start of a word stops "cola" matching "chocolate" and
    "apple" matching "pineapple".
    """
    patterns = [re.compile(r"(?<![a-z])" + re.escape(w)) for w in words]
    found = []
    for p in products:
        padded = " " + p["name"].lower() + " "
        if any(pattern.search(padded) for pattern in patterns):
            found.append(p["code"])
    return found


def main():
    rng = random.Random(SEED)
    with open(CATALOGUE, encoding="utf-8") as f:
        products = json.load(f)
    with open(CONCEPTS, encoding="utf-8") as f:
        concepts = json.load(f)

    by_name = {}
    for p in products:
        by_name.setdefault(clean(p["name"]), []).append(p["code"])
    usable = sorted(n for n in by_name if len(n.split()) >= 2 and len(n) >= 8 and n.isascii())
    rng.shuffle(usable)

    rows = []
    for name in usable[:EXACT_COUNT]:
        rows.append(("exact", "English", name, by_name[name]))

    typo_rows = []
    for name in usable[EXACT_COUNT:]:
        typo = add_typo(name, rng)
        if typo:
            typo_rows.append(("typo", "English", typo, by_name[name]))
        if len(typo_rows) == TYPO_COUNT:
            break
    rows.extend(typo_rows)

    for concept in concepts["synonym"]:
        rows.append(("synonym", "English", concept["query"], matching(products, concept["words"])))
    for concept in concepts["translation"]:
        codes = matching(products, concept["words"])
        rows.append(("translation", "French", concept["fr"], codes))
        rows.append(("translation", "Spanish", concept["es"], codes))

    with open(OUTPUT, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "query", "type", "language", "n_relevant", "relevant_codes"])
        for number, (kind, language, query, codes) in enumerate(rows, start=1):
            writer.writerow([number, query, kind, language, len(codes), "|".join(codes)])

    print(f"Saved {len(rows)} queries to {OUTPUT}")
    for kind in ("exact", "typo", "synonym", "translation"):
        count = sum(1 for r in rows if r[0] == kind)
        print(f"  {kind}: {count}")
    empty = [r[2] for r in rows if not r[3]]
    if empty:
        print("Queries with no correct product:", empty)


if __name__ == "__main__":
    main()
