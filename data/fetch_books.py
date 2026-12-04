"""Download, clean, and assemble 20 Project Gutenberg books into data/corpus.txt."""

from __future__ import annotations

import argparse
import random
import re
import sys
import time
from pathlib import Path

import requests
import tiktoken
from tqdm import tqdm

BOOKS: list[tuple[int, str, str]] = [
    # Jane Austen
    (1342, "Jane Austen", "Pride and Prejudice"),
    (158, "Jane Austen", "Emma"),
    (161, "Jane Austen", "Sense and Sensibility"),
    (105, "Jane Austen", "Persuasion"),
    (141, "Jane Austen", "Mansfield Park"),
    # Arthur Conan Doyle
    (1661, "Arthur Conan Doyle", "The Adventures of Sherlock Holmes"),
    (2852, "Arthur Conan Doyle", "The Hound of the Baskervilles"),
    (244, "Arthur Conan Doyle", "A Study in Scarlet"),
    (2097, "Arthur Conan Doyle", "The Sign of the Four"),
    # Charles Dickens
    (1400, "Charles Dickens", "Great Expectations"),
    (730, "Charles Dickens", "Oliver Twist"),
    (766, "Charles Dickens", "David Copperfield"),
    (98, "Charles Dickens", "A Tale of Two Cities"),
    (46, "Charles Dickens", "A Christmas Carol"),
    # Mary Shelley
    (84, "Mary Shelley", "Frankenstein"),
    # H. G. Wells
    (35, "H. G. Wells", "The Time Machine"),
    (36, "H. G. Wells", "The War of the Worlds"),
    (5230, "H. G. Wells", "The Invisible Man"),
    # Edith Wharton
    (541, "Edith Wharton", "The Age of Innocence"),
    (4517, "Edith Wharton", "Ethan Frome"),
]

_START_RE = re.compile(
    r"\*\*\*\s*START OF (?:(?:THE|THIS)\s+)?PROJECT GUTENBERG EBOOK[^\n]*\*\*\*",
    re.IGNORECASE,
)
_END_RE = re.compile(
    r"\*\*\*\s*END OF (?:(?:THE|THIS)\s+)?PROJECT GUTENBERG EBOOK[^\n]*\*\*\*",
    re.IGNORECASE,
)
_HEADERS = {
    "User-Agent": "GPT2-From-Scratch-CorpusBuilder/1.0 (educational-use; python-requests)"
}


def get_project_root() -> Path:
    """Resolve the repository root both from script files and notebook sessions."""
    if "__file__" in globals():
        return Path(__file__).resolve().parents[1]
    return Path.cwd()


def slugify(title: str) -> str:
    """Convert a book title to a safe lowercase underscore filename slug."""
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
    return slug


def candidate_urls(gutenberg_id: int) -> list[str]:
    """Return Project Gutenberg plain-text URL patterns in priority order."""
    id_str = str(gutenberg_id)
    # PGLAF mirror organizes /files/{id} by leading digits (e.g. 1342 -> 1/3/4/1342).
    shard = "/".join(id_str[:-1]) if len(id_str) > 1 else "0"
    return [
        f"https://www.gutenberg.org/cache/epub/{gutenberg_id}/pg{gutenberg_id}.txt",
        f"https://www.gutenberg.org/files/{gutenberg_id}/{gutenberg_id}-0.txt",
        f"https://www.gutenberg.org/files/{gutenberg_id}/{gutenberg_id}.txt",
        f"https://gutenberg.pglaf.org/cache/epub/{gutenberg_id}/pg{gutenberg_id}.txt",
        f"https://gutenberg.pglaf.org/{shard}/{gutenberg_id}/{gutenberg_id}-0.txt",
        f"https://gutenberg.pglaf.org/{shard}/{gutenberg_id}/{gutenberg_id}.txt",
    ]


def decode_text(raw_bytes: bytes) -> str:
    """Decode downloaded bytes as UTF-8 (stripping BOM), falling back to latin-1."""
    try:
        return raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw_bytes.decode("latin-1")


def clean_gutenberg_text(text: str, title: str) -> str:
    """Strip Gutenberg header/footer boilerplate and normalize line breaks."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")

    start_match = _START_RE.search(normalized)
    end_match = _END_RE.search(normalized)

    if start_match and end_match and start_match.end() < end_match.start():
        body = normalized[start_match.end() : end_match.start()]
    elif start_match:
        print(f"Warning: END marker missing for '{title}'; keeping text after START.")
        body = normalized[start_match.end() :]
    elif end_match:
        print(f"Warning: START marker missing for '{title}'; keeping text before END.")
        body = normalized[: end_match.start()]
    else:
        print(f"Warning: Gutenberg markers missing for '{title}'; keeping full text.")
        body = normalized

    # Strip trailing whitespace on lines and collapse runs of 3+ blank lines into 2.
    body = re.sub(r"[ \t]+\n", "\n", body)
    body = re.sub(r"\n{4,}", "\n\n\n", body)
    return body.strip() + "\n"


def download_book(
    session: requests.Session,
    gutenberg_id: int,
    title: str,
    timeout: int = 20,
    max_retries: int = 3,
) -> str | None:
    """Try candidate Gutenberg URLs with retries and backoff until one succeeds."""
    for url in candidate_urls(gutenberg_id):
        for attempt in range(1, max_retries + 1):
            try:
                resp = session.get(url, headers=_HEADERS, timeout=timeout)
                if resp.status_code == 200 and len(resp.content) > 1000:
                    text = decode_text(resp.content)
                    # Guard against HTML error pages served with 200 OK.
                    if "<html" not in text[:500].lower():
                        return clean_gutenberg_text(text, title)
                break
            except requests.RequestException:
                if attempt < max_retries:
                    time.sleep(2 ** (attempt - 1))
    return None


def fetch_books(force: bool = False, min_books: int = 15) -> Path:
    """Download/load books into data/raw_books/ and build shuffled data/corpus.txt."""
    root = get_project_root()
    raw_dir = root / "data" / "raw_books"
    raw_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = root / "data" / "corpus.txt"

    loaded_books: list[tuple[int, str, str, str]] = []
    session = requests.Session()

    for idx, (book_id, author, title) in enumerate(
        tqdm(BOOKS, desc="Fetching Project Gutenberg books", unit="book")
    ):
        out_path = raw_dir / f"{book_id}_{slugify(title)}.txt"
        if out_path.exists() and not force:
            text = out_path.read_text(encoding="utf-8")
            if text.strip():
                loaded_books.append((book_id, author, title, text))
                continue

        downloaded = download_book(session, book_id, title)
        if downloaded is not None:
            out_path.write_text(downloaded, encoding="utf-8")
            loaded_books.append((book_id, author, title, downloaded))
            if idx < len(BOOKS) - 1:
                time.sleep(1.0)
        elif out_path.exists():
            # Fallback to pre-existing local file if network fails under --force.
            text = out_path.read_text(encoding="utf-8")
            if text.strip():
                loaded_books.append((book_id, author, title, text))
        else:
            print(f"Warning: Failed to download [{book_id}] {title} by {author}.")

    # Also include any additional valid .txt files already placed in raw_books if offline.
    if len(loaded_books) < min_books:
        seen_ids = {b[0] for b in loaded_books}
        for book_id, author, title in BOOKS:
            if book_id in seen_ids:
                continue
            out_path = raw_dir / f"{book_id}_{slugify(title)}.txt"
            if out_path.exists():
                text = out_path.read_text(encoding="utf-8")
                if text.strip():
                    loaded_books.append((book_id, author, title, text))

    if len(loaded_books) < min_books:
        print(
            f"Error: Only {len(loaded_books)} books obtained (minimum required: {min_books}). "
            "Check network connectivity or place cleaned .txt files in data/raw_books/.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    tokenizer = tiktoken.get_encoding("gpt2")

    # Shuffle book order deterministically so the 10% validation split spans multiple authors.
    shuffled = list(loaded_books)
    random.Random(123).shuffle(shuffled)

    print("\nPer-book summary:")
    print(f"{'ID':>6}  {'Title':<38}  {'Chars':>10}  {'Tokens':>10}")
    print("-" * 72)
    book_texts: list[str] = []
    for book_id, _author, title, text in shuffled:
        tokens = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
        print(f"{book_id:>6}  {title[:38]:<38}  {len(text):>10,}  {len(tokens):>10,}")
        book_texts.append(text.strip())

    corpus_text = "\n<|endoftext|>\n".join(book_texts) + "\n"
    corpus_path.write_text(corpus_text, encoding="utf-8")

    total_tokens = len(
        tokenizer.encode(corpus_text, allowed_special={"<|endoftext|>"})
    )
    print("-" * 72)
    print(
        f"Books included: {len(shuffled)}/{len(BOOKS)} | "
        f"Corpus chars: {len(corpus_text):,} | Total GPT-2 tokens: {total_tokens:,}"
    )
    print(f"Saved corpus to {corpus_path}")
    return corpus_path


def main() -> None:
    """CLI entrypoint for downloading books and building data/corpus.txt."""
    parser = argparse.ArgumentParser(
        description="Fetch 20 Project Gutenberg books and build data/corpus.txt."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download books even if already present in data/raw_books/.",
    )
    args = parser.parse_args()
    fetch_books(force=args.force)


if __name__ == "__main__":
    main()
