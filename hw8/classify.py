"""
HW8: Document classifier using an open local LLM (Ollama).

Loops over every .txt file in a folder (the HW6 Gutenberg books), sends an
excerpt of each one to a local model served by Ollama, and asks it to pick
exactly one category from a fixed list.  The result is written as JSON:

    [{"path": "data/gutenberg/100.txt", "category": "drama"}, ...]

Input sent to the model: the first 800 characters (title page, author,
table of contents) plus 500 characters from the middle of the document
(a sample of the actual text).  Whole books would not fit in a small
model's context and would be very slow on a CPU.

Setup (Linux):
    curl -fsSL https://ollama.com/install.sh | sh     # install Ollama
    ollama pull qwen2.5:3b                            # download the model (~2 GB)
    # (qwen2.5:1.5b is ~3x faster on a CPU but less accurate: --model qwen2.5:1.5b)
    ollama serve                                      # if not already running

Run:
    python3 classify.py --data ../data/gutenberg --out classifications.json
    python3 classify.py --limit 20                    # quick test on 20 docs

The output file is rewritten after every document, and documents already in
it are skipped, so an interrupted run can be resumed.
"""

import argparse
import json
import os
import re
import time
import urllib.request
from collections import Counter

CATEGORIES = {
    "fiction": "novels, short stories, adventure, romance, mystery",
    "children": "fairy tales, fables, books written for children",
    "poetry": "poems, verse, epic poems",
    "drama": "plays, theatre scripts",
    "history": "history, biography, memoirs, letters, historical documents, travel",
    "philosophy_religion": "philosophy, religion, scripture, ethics, essays",
    "science_reference": "science, mathematics, medicine, technology, dictionaries, "
                         "encyclopedias, manuals, statistics",
    "politics_economics": "politics, government, law, economics, speeches",
}

PROMPT = """You are a librarian classifying books.
Choose exactly ONE category for the document below.

Categories:
{categories}

Answer with JSON only, in the form {{"category": "<one of: {names}>"}}

--- DOCUMENT START ---
{beginning}
[...]
{middle}
--- DOCUMENT END ---"""


def excerpt(path, head=800, mid=500):
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    text = re.sub(r"\n{3,}", "\n\n", text)          # collapse big blank gaps
    beginning = text[:head]
    m = len(text) // 2
    middle = text[m:m + mid] if len(text) > head + mid else ""
    return beginning, middle


def ask_llm(prompt, model, host):
    body = json.dumps({
        "model": model,
        "prompt": prompt,
        # JSON schema: Ollama constrains decoding so "category" must be one of the names
        "format": {
            "type": "object",
            "properties": {"category": {"type": "string", "enum": list(CATEGORIES)}},
            "required": ["category"],
        },
        "stream": False,
        "options": {"temperature": 0, "num_ctx": 2048},
    }).encode()
    req = urllib.request.Request(f"{host}/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read())["response"]


def parse_category(reply):
    """Map the model's reply onto one of CATEGORIES ('unknown' if impossible)."""
    try:
        cat = str(json.loads(reply).get("category", ""))
    except (json.JSONDecodeError, AttributeError):
        cat = reply
    cat = cat.strip().lower().replace(" ", "_").replace("/", "_")
    if cat in CATEGORIES:
        return cat
    for name in CATEGORIES:                    # e.g. "science" -> science_reference
        if cat and (cat in name or name.split("_")[0] in cat):
            return name
    return "unknown"


def doc_sort_key(name):
    stem = os.path.splitext(name)[0]
    return (0, int(stem), "") if stem.isdigit() else (1, 0, stem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/gutenberg")
    ap.add_argument("--out", default="classifications.json")
    ap.add_argument("--model", default="qwen2.5:3b")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--limit", type=int, default=0, help="only classify the first N docs")
    args = ap.parse_args()

    files = sorted((f for f in os.listdir(args.data) if f.endswith(".txt")), key=doc_sort_key)
    if args.limit:
        files = files[:args.limit]
    paths = [os.path.normpath(os.path.join(args.data, f)) for f in files]

    results = []
    if os.path.exists(args.out):
        with open(args.out) as f:
            results = json.load(f)
    done = {r["path"] for r in results}

    categories = "\n".join(f"- {k}: {v}" for k, v in CATEGORIES.items())
    names = ", ".join(CATEGORIES)
    print(f"model={args.model}  documents={len(paths)}  already done={len(done)}")

    start = time.time()
    for i, path in enumerate(paths, 1):
        if path in done:
            continue
        beginning, middle = excerpt(path)
        prompt = PROMPT.format(categories=categories, names=names,
                               beginning=beginning, middle=middle)
        t = time.time()
        try:
            category = parse_category(ask_llm(prompt, args.model, args.host))
        except OSError as e:
            print(f"[{i}/{len(paths)}] {path}: request failed ({e})")
            continue
        results.append({"path": path, "category": category})
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        first_line = next((l.strip() for l in beginning.splitlines() if l.strip()), "")
        print(f"[{i}/{len(paths)}] {path:<28} {category:<20} {time.time() - t:5.1f}s  "
              f"| {first_line[:50]}", flush=True)

    print(f"\nDone in {time.time() - start:.0f}s -> {args.out}")
    print("Category counts:")
    for cat, n in Counter(r["category"] for r in results).most_common():
        print(f"  {cat:<20} {n}")


if __name__ == "__main__":
    main()
