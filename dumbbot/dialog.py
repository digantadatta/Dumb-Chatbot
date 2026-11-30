"""Dialogue memory: the original TF-IDF retrieval brain, without the heavy dependencies."""
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


def resource(name: str) -> Path:
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    return root / name


_IRREGULAR = {"won't": "will not", "can't": "can not", "shan't": "shall not", "ain't": "is not",
              "let's": "let us", "what's": "what is", "who's": "who is", "whats": "what is", "whos": "who is"}
_SUFFIX = [("n't", " not"), ("'re", " are"), ("'ve", " have"), ("'ll", " will"), ("'m", " am"), ("'d", " would"),
           ("'s", " is")]
_SLANG = {"u": "you", "ur": "your", "r": "are", "hw": "how", "wat": "what", "wht": "what", "pls": "please",
          "thx": "thanks", "im": "i am", "hii": "hi", "hey": "hi", "hello": "hi"}


def tokens(text: str) -> list:
    """Same cleanup for stored questions and for what the user types (the original only cleaned one side)."""
    out = []
    for word in re.findall(r"[a-z0-9']+", text.lower().replace("’", "'")):
        word = _IRREGULAR.get(word, word)
        for suffix, full in _SUFFIX:
            if " " not in word and word.endswith(suffix):
                word = word[:-len(suffix)] + full
        for part in word.replace("'", "").split():
            out.extend(_SLANG.get(part, part).split())
    return out


def key(text: str) -> str:
    return " ".join(tokens(text))


class DialogMemory:
    def __init__(self, path=None, rng=None):
        self.rng = rng or random.Random()
        self.replies = defaultdict(list)
        path = Path(path) if path else resource("dialogs.txt")
        for line in path.read_text(encoding="utf-8").split("\n"):
            cells = line.split("\t")
            if len(cells) == 2 and key(cells[0]):
                self.replies[key(cells[0])].append(cells[1])
        self.keys = list(self.replies)
        docs = [Counter(k.split()) for k in self.keys]
        df = Counter(w for d in docs for w in d)
        self.idf = {w: math.log((1 + len(docs)) / (1 + n)) + 1 for w, n in df.items()}
        self.index = defaultdict(list)
        for i, doc in enumerate(docs):
            vec = self._unit(doc)
            for word, weight in vec.items():
                self.index[word].append((i, weight))
        self._last = {}

    def _unit(self, counts):
        vec = {w: c * self.idf[w] for w, c in counts.items() if w in self.idf}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {w: v / norm for w, v in vec.items()}

    def lookup(self, text: str):
        """Return (reply, score). Score 0 means nothing in memory looks similar."""
        words = tokens(text)
        k = " ".join(words)
        if k in self.replies:
            return self._pick(k), 1.0
        scores = defaultdict(float)
        for word, weight in self._unit(Counter(words)).items():
            for i, w in self.index[word]:
                scores[i] += weight * w
        if not scores:
            return "", 0.0
        # Unknown words must lower confidence, otherwise "zzz you" is a perfect match for "you?".
        known = sum(w in self.idf for w in words) / len(words)
        best = max(scores, key=lambda i: (scores[i], -i))
        return self._pick(self.keys[best]), scores[best] * known

    def _pick(self, k):
        options = list(dict.fromkeys(self.replies[k]))
        fresh = [o for o in options if o != self._last.get(k)] or options
        self._last[k] = self.rng.choice(fresh)
        return self._last[k]
