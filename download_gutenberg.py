"""
Download plain-text books from Project Gutenberg (used by HW5 and HW6).

Usage:
    python download_gutenberg.py [N_BOOKS] [OUT_DIR] [WORKERS]
    python download_gutenberg.py 15000 data/gutenberg 4

Books are fetched from a Project Gutenberg mirror (the main site rate-limits
bulk downloads) using the standard mirror layout, e.g. id 1342 ->
<MIRROR>/1/3/4/1342/1342-0.txt  (also tries 1342.txt and 1342-8.txt).
The Gutenberg license header/footer is stripped. Missing IDs (audio books,
removed items, etc.) are skipped, so we keep going until N_BOOKS are saved.
Already-downloaded books are skipped, so the script can be resumed.

For the full 15,000-book corpus it is kinder (and faster) to use a mirror:
    rsync -av --include='*/' --include='*.txt' --exclude='*' \
          aleph.gutenberg.org::gutenberg data/gutenberg_mirror
"""

import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

MIRRORS = ["https://mirrors.xmission.com/gutenberg",
           "http://mirror.csclub.uwaterloo.ca/gutenberg"]
# (suffix, encoding): -0 = UTF-8, plain = ASCII, -8 = Latin-1
VARIANTS = [("-0", "utf-8"), ("", "utf-8"), ("-8", "latin-1")]


def mirror_path(book_id):
    s = str(book_id)
    dirs = "0" if len(s) == 1 else "/".join(s[:-1])
    return f"{dirs}/{s}"


START_RE = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S)
END_RE = re.compile(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK", re.I)


def strip_boilerplate(text):
    m = START_RE.search(text)
    if m:
        text = text[m.end():]
    m = END_RE.search(text)
    if m:
        text = text[:m.start()]
    return text.strip()


def fetch(book_id, out_dir):
    path = os.path.join(out_dir, f"{book_id}.txt")
    if os.path.exists(path):
        return True
    mirror = MIRRORS[book_id % len(MIRRORS)]
    text = None
    for suffix, enc in VARIANTS:
        url = f"{mirror}/{mirror_path(book_id)}/{book_id}{suffix}.txt"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "class-homework-downloader"})
            with urllib.request.urlopen(req, timeout=20) as r:
                text = r.read().decode(enc, errors="replace")
            break
        except Exception:
            continue
    if text is None:
        return False
    text = strip_boilerplate(text)
    if len(text) < 2000:
        return False
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    time.sleep(0.2)  # be polite
    return True


def main():
    n_books = int(sys.argv[1]) if len(sys.argv) > 1 else 15000
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "data/gutenberg"
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    os.makedirs(out_dir, exist_ok=True)

    saved, next_id, batch = 0, 1, workers * 4
    with ThreadPoolExecutor(workers) as pool:
        while saved < n_books and next_id < 80000:
            ids = range(next_id, next_id + batch)
            next_id += batch
            saved += sum(pool.map(lambda i: fetch(i, out_dir), ids))
            print(f"\rsaved {saved} books (last id tried {next_id - 1})", end="", flush=True)
    print(f"\nDone: {saved} books in {out_dir}")


if __name__ == "__main__":
    main()
