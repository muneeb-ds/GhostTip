"""Lightweight spell corrector for decoded handwriting candidates.

Uses ``/usr/share/dict/words`` when available, otherwise an embedded list of
~500 common English words, or a user-supplied wordlist file (one word per
line). Suggestions are limited to Levenshtein distance <= 2; inputs with no
close match are returned unchanged so unique words / passwords are never
mangled. Case style (ALL-CAPS / Capitalized) of the input is preserved on the
suggestion.
"""
from __future__ import annotations

import os
from collections import defaultdict

__all__ = ["SpellCorrector"]

_DEFAULT_DICT_PATH = "/usr/share/dict/words"

# Embedded fallback (~500 common English words), used when no system
# dictionary and no explicit wordlist are available.
_FALLBACK_WORDS = """
a able about above across act add after again against age ago air all allow
almost alone along already also although always am among an and animal another
answer any anything appear are area arm around as ask at away
back bad ball be because become been before began begin behind being below
best better between big bird bit black box boy break bright bring brother
build buy by
call came can cannot car carry case cat child children clear close cold color
come common cool country cut
dad deep did different do does done door down during
each early east easy eat either else end enough even evening ever every
far father feel final fine first five foot for form found four free fresh
friend from front full
game get girl give go gone good got great green ground
had hand hard has have he head hear heart held help her here herself high him
himself his hold home house how however human
i if important in inside into is it its
just
keep knew know known
language large last late later lay lead learn leave left less let letter level
light like line list listen little live long look lose love low
made make man many may maybe me mean might mine moment money month more
morning most mother mountain move much music must my myself
name near neck need neighbor neither never new news next nice night no noise
none north not nothing notice now number
off often old on once one only open or order other our out outside over own
page paper part people per perhaps person picture piece place plain plant play
please point problem public
question quick quiet quite
race read real reason receive red remember return right rise river road rock
room round run
said same saw say school science sea season seat second see seed seem seen
sell send sense serve set seven short should show side sign simple since
single sister sit sky sleep slow small smile so social soft some son song soon
sorry sort sound south space speak special stand star start state stay step
still stone stood stop store storm story street strong study such sugar summer
sun sure surface surprise sweet swim system
table take talk tall teach team tell ten than thank that the their them then
there these they thick thin thing think third this those though thought
thousand three through throw thus tie time tiny to today together told
tomorrow tone too top toward town tree true try turn twelve twenty two type
under until up upon us use usual
value very
wait walk wall want war warm watch water way we wear weather week well went
were west wet what wheel when where whether which while white who whole whom
whose why wide wife wild will win wind window wish with within woman wonder
wood word work world worry worth would write wrong
year yellow yes yesterday yet you young your zero zoo
hello helm
""".split()


class SpellCorrector:
    """Nearest-word corrector over a wordlist (Levenshtein distance <= 2).

    Parameters
    ----------
    wordlist_path : str or None
        Path to a wordlist file (one word per line). When None, loads
        ``/usr/share/dict/words`` if it exists, else the embedded fallback
        list. An explicit missing path raises ``FileNotFoundError``.
    max_word_len : int
        Words longer than this are ignored (this also keeps very long queries
        cheap: no dictionary word can be within distance 2 by length alone).
    """

    def __init__(self, wordlist_path: str | None = None, max_word_len: int = 24):
        self.max_word_len = int(max_word_len)
        raw = self._load_raw(wordlist_path)
        words: set[str] = set()
        for token in raw:
            w = token.strip().lower()
            if not w or len(w) > self.max_word_len or not w.isalpha():
                continue
            words.add(w)
        self._words: list[str] = sorted(words)
        self._word_set: set[str] = set(self._words)
        self._by_len: dict[int, list[str]] = defaultdict(list)
        for w in self._words:
            self._by_len[len(w)].append(w)

    # ------------------------------------------------------------------ load

    @staticmethod
    def _load_raw(wordlist_path: str | None) -> list[str]:
        if wordlist_path is not None:
            if not os.path.exists(wordlist_path):
                raise FileNotFoundError(wordlist_path)
            path: str | None = wordlist_path
        elif os.path.exists(_DEFAULT_DICT_PATH):
            path = _DEFAULT_DICT_PATH
        else:
            return list(_FALLBACK_WORDS)
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            return [line for line in fh]

    # ------------------------------------------------------------- distance

    @staticmethod
    def _levenshtein_le(a: str, b: str, cap: int = 2) -> int:
        """Levenshtein distance, capped: returns ``cap + 1`` when > ``cap``."""
        la, lb = len(a), len(b)
        if abs(la - lb) > cap:
            return cap + 1
        if la < lb:  # keep the row dimension on the shorter string
            a, b = b, a
            la, lb = lb, la
        prev = list(range(lb + 1))
        for i in range(1, la + 1):
            cur = [i] + [0] * lb
            row_min = i
            ca = a[i - 1]
            for j in range(1, lb + 1):
                cost = 0 if ca == b[j - 1] else 1
                v = prev[j] + 1
                left = cur[j - 1] + 1
                if left < v:
                    v = left
                diag = prev[j - 1] + cost
                if diag < v:
                    v = diag
                cur[j] = v
                if v < row_min:
                    row_min = v
            if row_min > cap:
                return cap + 1
            prev = cur
        return prev[lb]

    # --------------------------------------------------------------- public

    def candidates(self, word: str, topk: int = 5) -> list[str]:
        """Up to ``topk`` wordlist words within Levenshtein distance 2 of ``word``.

        Exact case-insensitive match short-circuits to ``[word.lower()]``.
        Ordering: distance first, then length similarity, then alphabetical
        (deterministic). Empty list when nothing is within distance 2 (e.g. a
        40-char query against a dictionary capped at 24 chars).
        """
        if not word or topk <= 0:
            return []
        q = word.lower()
        if q in self._word_set:
            return [q]
        found: list[tuple[int, str]] = []
        for L in range(max(1, len(q) - 2), len(q) + 3):
            for w in self._by_len.get(L, ()):
                d = self._levenshtein_le(w, q, 2)
                if d <= 2:
                    found.append((d, w))
        found.sort(key=lambda dw: (dw[0], abs(len(dw[1]) - len(q)), dw[1]))
        return [w for _, w in found[:topk]]

    def correct(self, word: str) -> str:
        """Case-preserving nearest wordlist word, or ``word`` unchanged.

        Priority: lowest edit distance, then suggestion sharing the input's
        first letter, then alphabetical. Inputs with no candidate within
        distance 2 are returned as-is. ALL-CAPS input yields an upper-cased
        suggestion; Capitalized input yields a title-cased one.
        """
        if not isinstance(word, str) or word == "":
            return word
        q = word.lower()
        if q in self._word_set:
            return word
        cands = self.candidates(q, topk=16)
        if not cands:
            return word
        best = min(
            cands,
            key=lambda w: (
                self._levenshtein_le(w, q, 2),
                0 if w[:1] == q[:1] else 1,
                w,
            ),
        )
        return self._match_case(best, word)

    @staticmethod
    def _match_case(suggestion: str, original: str) -> str:
        if original.isupper():
            return suggestion.upper()
        if len(original) > 1 and original[0].isupper() and original[1:].islower():
            return suggestion[:1].upper() + suggestion[1:]
        return suggestion