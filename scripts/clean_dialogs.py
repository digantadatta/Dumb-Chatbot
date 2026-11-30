"""One-off, repeatable cleanup of dialogs.txt (safe to run again on its own output)."""
import re
import sys
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent / "dialogs.txt"

# Grammar fixes for the hand-written rows about the bot itself.
REWRITES = {
    "sir diganta datta, has given me birth": "Sir Diganta Datta brought me into this world. They have been apologising ever since.",
    "i prefer to be called as dumb chatbot": "I prefer to be called Dumb Chatbot.",
    "yes he has created me": "Yes, Diganta created me. On purpose, allegedly.",
    "diganta datta from west bengal": "Diganta Datta from West Bengal.",
    "my name is dumb chatbot": "My name is Dumb Chatbot.",
}

# Lines that make fun of someone's body: not the kind of dumb we want.
UNKIND = re.compile(r"fat and ugly|she's just fat|she's not ugly|she's not fat|ugly men singers|am i getting fat|i'm getting fat", re.I)

PROPER = ["California", "English", "Spanish", "French", "Chinese", "Mexican", "American", "America", "Los Angeles",
          "New York", "Hollywood", "Christmas", "Thanksgiving", "Halloween", "Monday", "Tuesday", "Wednesday",
          "Thursday", "Friday", "Saturday", "Sunday", "January", "February", "April", "June", "July", "August",
          "September", "October", "November", "December", "Beatles", "Pasadena", "Diganta", "Datta"]
ACRONYMS = {"pcc": "PCC", "tv": "TV", "dvd": "DVD", "ok": "OK", "usa": "USA", "dmv": "DMV"}


def tidy(text: str) -> str:
    # cp1252 punctuation that was saved as raw control characters
    text = text.replace("\x85", "... ").replace("\x97", " - ").replace("\x92", "'").replace("\x93", '"').replace("\x94", '"')
    text = re.sub(r"\s+", " ", text).strip()
    text = REWRITES.get(text.lower().rstrip("."), text)
    text = re.sub(r"\bi\b(?!\.e)", "I", text)
    for word in PROPER:
        text = re.sub(rf"\b{word}\b", word, text, flags=re.I)
    for low, up in ACRONYMS.items():
        text = re.sub(rf"\b{low}\b", up, text, flags=re.I)
    # Capitalise the first letter, and the first letter after . ! ?
    text = re.sub(r'(^["\'(]*|(?<!\.)[.!?]["\')]*\s+["\'(]*)([a-z])', lambda m: m[1] + m[2].upper(), text)
    return text


def clean(raw: str):
    raw = raw.replace("\r\n", "\n")
    rows, seen, dropped = [], set(), []
    # Split on "\n" only: splitlines() would also break on \x85 and friends.
    for line in raw.split("\n"):
        if not line.strip():
            continue
        cells = line.split("\t")
        if len(cells) != 2 or not all(c.strip() for c in cells) or UNKIND.search(line):
            dropped.append(line)
            continue
        row = tuple(tidy(c) for c in cells)
        if row in seen:
            dropped.append(line)
            continue
        seen.add(row)
        rows.append(row)
    return rows, dropped


if __name__ == "__main__":
    rows, dropped = clean(PATH.read_text(encoding="utf-8"))
    PATH.write_text("".join(f"{q}\t{r}\n" for q, r in rows), encoding="utf-8", newline="\n")
    print(f"kept {len(rows)} rows, dropped {len(dropped)}")
    for line in dropped:
        sys.stdout.buffer.write(f"  - {line!r}\n".encode())
