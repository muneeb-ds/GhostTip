"""Word / string inventory for the synthetic handwriting generator.

Exports
-------
``WORDS``          -- >=200 common English words, 2..10 letters, lowercase.
``PANGRAMS``       -- pangrams used to exercise long multi-character strings.
``sensitive_strings(rng, n)`` -- random sensitive-format strings: 14-char
    passwords (mixed case + digits + symbols), 10-digit phone numbers,
    9-digit SSNs and ISO dates.  All characters come from ``hh.schema.CHARSET``
    so every emitted character is recognisable by the pipeline.
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Common English words (2..10 letters, lowercase).  >= 200 entries.
# ---------------------------------------------------------------------------
WORDS: list[str] = [
    # function words
    "the", "of", "and", "to", "in", "is", "you", "that", "he", "for",
    "it", "with", "as", "was", "on", "be", "at", "this", "have", "from",
    "or", "one", "had", "by", "hot", "word", "but", "what", "all", "were",
    "we", "when", "your", "can", "said", "there", "use", "each", "which",
    "she", "do", "how", "their", "if", "will", "up", "other", "about",
    "out", "many", "then", "them", "these", "so", "some", "her", "would",
    "make", "like", "him", "into", "time", "has", "look", "more", "two",
    "write", "go", "see", "number", "no", "way", "could", "people", "my",
    "than", "first", "water", "been", "call", "who", "oil", "its", "now",
    "find", "long", "down", "day", "did", "get", "come", "made", "may",
    "part",
    # everyday nouns / verbs
    "house", "world", "school", "birth", "live", "year", "start", "city",
    "tree", "farm", "snow", "sea", "draw", "left", "late", "run", "while",
    "press", "create", "myself", "light", "open", "seem", "together",
    "next", "white", "children", "step", "book", "letters", "mile", "road",
    "map", "science", "giraffe", "break", "point", "animal", "seat", "place",
    "special", "when", "watch", "small", "plant", "spring", "atom", "equation",
    "seven", "father", "answer", "school", "space", "user", "week", "at",
    "along", "again", "play", "feel", "put", "cool", "design", "great",
    "language", "left", "same", "follow", "feel", "big", "teach", "provide",
    "energy", "pupil", "voice", "power", "town", "fine", "certain", "fly",
    "fall", "lead", "cry", "dark", "machine", "branch", "old", "night",
    "often", "little", "know", "think", "best", "current", "ask", "need",
    "field", "air", "idea", "pilot", "song", "land", "car", "body", "state",
    "family", "face", "wood", "music", "river", "book", "ability", "woman",
    "alarm", "hour", "hope", "ground", "full", "express", "off", "former",
    "apple", "software", "shape", "device", "plain", "follow", "measure",
    "store", "estimate", "exchange", "while", "press", "third", "should",
    "administer", "observe", "cool", "blue", "science", "invent", "laugh",
    "stick", "six", "cover", "five", "say", "easy", "far", "indicate", "boy",
    "about", "market", "push", "hear", "every", "weight", "drama", "capital",
    "legislation", "string", "game", "try", "warm", "common", "piece", "sheet",
    "system", "eleven", "three", "sixteen", "twenty", "thirty", "forty",
    "fifty", "eighty", "ninety", "hundred", "thousand", "million",
    "morning", "evening", "night", "today", "tomorrow", "yesterday",
    "summer", "winter", "autumn", "spring", "month", "weekend", "holiday",
    "travel", "island", "mountain", "valley", "forest", "garden", "flower",
    "green", "yellow", "purple", "orange", "brown", "black", "white",
    "happy", "sad", "angry", "quiet", "loud", "slow", "quick", "strong",
    "weak", "heavy", "light", "clean", "dirty", "fresh", "sweet", "sour",
    "bread", "milk", "water", "juice", "coffee", "tea", "sugar", "salt",
    "pepper", "knife", "spoon", "plate", "bowl", "cup", "glass", "bottle",
    "chair", "table", "door", "window", "wall", "floor", "roof", "room",
    "kitchen", "bedroom", "bathroom", "garage", "bridge", "street", "avenue",
    "village", "country", "villager", "teacher", "student", "doctor",
    "nurse", "farmer", "driver", "pilot", "artist", "writer", "singer",
    "friend", "family", "brother", "sister", "mother", "father", "parent",
    "baby", "child", "people", "person", "man", "woman", "boy", "girl",
    "hand", "foot", "head", "eye", "ear", "nose", "mouth", "hair", "heart",
    "song", "dance", "story", "movie", "music", "radio", "phone", "camera",
    "computer", "keyboard", "screen", "mouse", "printer", "cable", "wire",
    "engine", "motor", "wheel", "tire", "brake", "rocket", "jet", "plane",
    "train", "truck", "bus", "bike", "boat", "ship", "harbor", "port",
    "money", "price", "cost", "store", "shop", "market", "cash", "coin",
    "bank", "bill", "ticket", "receipt", "change", "wallet", "pocket",
    "letter", "stamp", "envelope", "package", "parcel", "box", "case",
    "paper", "pencil", "pen", "eraser", "ruler", "notebook", "folder",
    "office", "desk", "file", "report", "memo", "email", "message", "note",
    "question", "answer", "problem", "solution", "reason", "cause", "effect",
    "result", "output", "input", "data", "value", "count", "total",
    "north", "south", "east", "season", "summer", "winter", "seasons",
    "animal", "mother", "father", "sister", "brother", "children", "person",
    "system", "party", "history", "matter", "money", "model", "program",
    "problem", "right", "study", "still", "learn", "change", "agency",
    "reason", "action", "moment", "force", "course", "trade", "river",
]

# Clean the inventory: lowercase, letters only, 2..10 chars, deduplicated.
def _clean(words: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for w in words:
        w = w.strip().lower()
        if 2 <= len(w) <= 10 and w.isalpha() and w not in seen:
            seen.add(w)
            out.append(w)
    return out


WORDS = _clean(WORDS)

# ---------------------------------------------------------------------------
# Pangrams (long multi-character strings for segmentation stress).
# ---------------------------------------------------------------------------
PANGRAMS: list[str] = [
    "the quick brown fox jumps over the lazy dog",
    "pack my box with five dozen liquor jugs",
    "how vexingly quick daft zebras jump",
    "sphinx of black quartz judge my vow",
]

# ---------------------------------------------------------------------------
# Sensitive-format strings.
# ---------------------------------------------------------------------------
_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_LOWER = "abcdefghijklmnopqrstuvwxyz"
_DIGITS = "0123456789"
# Symbols restricted to the 10 symbols of hh.schema.CHARSET so that every
# emitted character has a valid char_at index.
_SYMBOLS = "-.?!*@#$%&"

_PASSWORD_LEN = 14
_PHONE_LEN = 10
_SSN_LEN = 9


def _password(rng: np.random.Generator) -> str:
    """14-char password: at least one upper, lower, digit and symbol."""
    alphabet = _UPPER + _LOWER + _DIGITS + _SYMBOLS
    chars = [
        rng.choice(list(_UPPER)),
        rng.choice(list(_LOWER)),
        rng.choice(list(_DIGITS)),
        rng.choice(list(_SYMBOLS)),
    ]
    while len(chars) < _PASSWORD_LEN:
        chars.append(alphabet[rng.integers(len(alphabet))])
    # Fisher-Yates shuffle.
    for i in range(len(chars) - 1, 0, -1):
        j = rng.integers(i + 1)
        chars[i], chars[j] = chars[j], chars[i]
    return "".join(chars)


def _phone(rng: np.random.Generator) -> str:
    return "".join(str(int(d)) for d in rng.integers(0, 10, _PHONE_LEN))


def _ssn(rng: np.random.Generator) -> str:
    return "".join(str(int(d)) for d in rng.integers(0, 10, _SSN_LEN))


def _date(rng: np.random.Generator) -> str:
    year = int(rng.integers(1950, 2006))
    month = int(rng.integers(1, 13))
    day = int(rng.integers(1, 29))
    return f"{year:04d}-{month:02d}-{day:02d}"


_SENSITIVE_KINDS = {
    "password": _password,
    "phone": _phone,
    "ssn": _ssn,
    "date": _date,
}


def sensitive_strings(rng: np.random.Generator, n: int) -> list[str]:
    """Return ``n`` random sensitive-format strings (passwords / phones /
    SSNs / dates), each restricted so the rendered length stays reasonable
    (<= 14 characters)."""
    kinds = list(_SENSITIVE_KINDS)
    out: list[str] = []
    for _ in range(n):
        kind = kinds[int(rng.integers(len(kinds)))]
        out.append(_SENSITIVE_KINDS[kind](rng))
    return out