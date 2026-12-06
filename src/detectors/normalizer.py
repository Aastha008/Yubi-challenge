"""ASR text cleanup for homophones, split digits, and Hinglish phrases."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from rapidfuzz import fuzz

_DIGIT_WORDS: dict[str, str] = {
    "zero": "0",
    "oh": "0",
    "o": "0",
    "one": "1",
    "won": "1",
    "two": "2",
    "too": "2",
    "three": "3",
    "tree": "3",
    "four": "4",
    "for": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "ate": "8",
    "nine": "9",
    "niner": "9",
    # Hindi spoken digit words
    "shunya": "0",
    "ek": "1",
    "aik": "1",
    "do": "2",
    "teen": "3",
    "chaar": "4",
    "char": "4",
    "paanch": "5",
    "panch": "5",
    "chhe": "6",
    "che": "6",
    "saat": "7",
    "aath": "8",
    "aat": "8",
    "nau": "9",
    "no": "9",
}

# Unambiguous spoken digit words safe to start a digit run (excludes "do"/"no"/"for"/"to"/"ate"/"won"/"oh")
_STRICT_DIGIT_WORDS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "niner": "9",
    "shunya": "0",
    "ek": "1",
    "aik": "1",
    "teen": "3",
    "chaar": "4",
    "char": "4",
    "paanch": "5",
    "panch": "5",
    "chhe": "6",
    "che": "6",
    "saat": "7",
    "aath": "8",
    "aat": "8",
    "nau": "9",
}

_HINDI_DIGIT_KEYS: frozenset[str] = frozenset(
    {"shunya", "ek", "aik", "do", "teen", "chaar", "char", "paanch", "panch", "chhe", "che", "saat", "aath", "aat", "nau"}
)

_MULTIPLIER_WORDS: dict[str, int] = {
    "double": 2,
    "triple": 3,
}

# Ordered phonetic / ASR homophone replacements (lowercased)
_HOMOPHONE_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\boh\s+tea\s+pea\b"), "otp"),
    (re.compile(r"\bo\s+t\s+p\b"), "otp"),
    (re.compile(r"\bp\s+a\s+n\b"), "pan"),
    (re.compile(r"\bpen\s+card\b"), "pan card"),
    (re.compile(r"\bother\s+card\b"), "aadhaar card"),
    (re.compile(r"\badh?aa?r\b"), "aadhaar"),
    (re.compile(r"\bway\s+off\b"), "waive off"),
    (re.compile(r"\bwave\s+off\b"), "waive off"),
    (re.compile(r"\bwave\s+the\s+fee\b"), "waive the fee"),
    (re.compile(r"\bin\s+trust\s+rate\b"), "interest rate"),
    (re.compile(r"\blee\s+gull\b"), "legal"),
    (re.compile(r"\bfor\s+close\b"), "foreclose"),
    (re.compile(r"\bre\s+cord(?:ed|ing)\b"), "recorded"),
    (re.compile(r"\bdis\s+cloz?ure\b"), "disclosure"),
    (re.compile(r"\bsee\s+vee\s+vee\b"), "cvv"),
    (re.compile(r"\bc\s+v\s+v\b"), "cvv"),
    (re.compile(r"\bk\s+y\s+c\b"), "kyc"),
    (re.compile(r"\be\s+m\s+i\b"), "emi"),
)

# Hinglish / code-switched compliance lexicon -> canonical English tag appended for detectors
_HINGLISH_CANONICAL_MAP: dict[str, str] = {
    "kist": "emi",
    "byaj": "interest",
    "vyaj": "interest",
    "maaf": "waiver",
    "chhoot": "waiver",
    "choot": "waiver",
    "karza": "loan",
    "udhaar": "loan",
    "dhamki": "threat",
    "ghar pe": "home visit",
    "ghar aake": "home visit",
    "police bhej": "send police threat",
    "thana": "police station",
    "jail": "jail threat",
    "kurki": "asset seizure",
    "seal kar": "seize property",
    "abhi ke abhi": "immediate deadline",
    "aaj hi": "today deadline",
    "manager se bina": "without manager approval",
    "record ho rahi": "call is recorded",
    "recording chal": "call is recorded",
    "pahchan": "identity verification",
    "satyapan": "verification",
    "bakaya": "outstanding balance",
}

_SPOKEN_PAN_RE = re.compile(
    r"\b([a-z])\s+([a-z])\s+([a-z])\s+([a-z])\s+([a-z])\s+"
    r"((?:zero|one|two|three|four|five|six|seven|eight|nine|shunya|ek|do|teen|chaar|char|paanch|panch|chhe|che|saat|aath|nau|\d)\s*){4}"
    r"([a-z])\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class NormalizedText:
    """Cleaned text forms produced from raw ASR output."""

    original: str
    normalized_text: str
    digits_collapsed_text: str
    hinglish_augmented_text: str
    phonetic_key: str


@lru_cache(maxsize=8192)
def phonetic_key(text: str) -> str:
    """Build a compact consonant key for fuzzy ASR matching."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    tokens: list[str] = []
    for tok in cleaned.split():
        if tok.isdigit():
            tokens.append(tok)
            continue
        collapsed = re.sub(r"(.)\1+", r"\1", tok)
        if len(collapsed) <= 2:
            tokens.append(collapsed)
        else:
            tokens.append(collapsed[0] + re.sub(r"[aeiou]", "", collapsed[1:]))
    return " ".join(tokens)


def collapse_spoken_digits(text: str) -> str:
    """Join spoken English/Hindi digit words and spaced digits back into plain numbers."""
    def _pan_repl(match: re.Match[str]) -> str:
        prefix = "".join(match.group(i).upper() for i in range(1, 6))
        mid_raw = match.group(0)[len(" ".join(match.group(i) for i in range(1, 6))):].strip()
        parts = mid_raw.split()
        digits = "".join(_DIGIT_WORDS.get(p.lower(), p) for p in parts[:-1])
        suffix = parts[-1].upper()
        if len(digits) == 4 and digits.isdigit():
            return f"{prefix}{digits}{suffix}"
        return match.group(0)

    working = _SPOKEN_PAN_RE.sub(_pan_repl, text)

    tokens = re.findall(r"[A-Za-z0-9]+(?:[.,][0-9]+)*|[^\w\s]", working)
    out: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok_lower = tokens[i].lower()
        # Handle "double five", "triple zero"
        if tok_lower in _MULTIPLIER_WORDS and i + 1 < n:
            nxt = tokens[i + 1].lower()
            digit = _DIGIT_WORDS.get(nxt) or (nxt if nxt.isdigit() and len(nxt) == 1 else None)
            if digit is not None:
                repeat = _MULTIPLIER_WORDS[tok_lower]
                if out and out[-1].isdigit():
                    out[-1] = out[-1] + (digit * repeat)
                else:
                    out.append(digit * repeat)
                i += 2
                continue

        # Detect contiguous run of strict digit words / single digits (length >= 2)
        if tok_lower in _STRICT_DIGIT_WORDS or (tokens[i].isdigit() and len(tokens[i]) <= 4):
            run_digits: list[str] = []
            j = i
            has_spoken_word = False
            has_hindi_word = False
            while j < n:
                tj = tokens[j].lower()
                if tj in _MULTIPLIER_WORDS and j + 1 < n:
                    nxt = tokens[j + 1].lower()
                    d = _DIGIT_WORDS.get(nxt) or (nxt if nxt.isdigit() and len(nxt) == 1 else None)
                    if d is not None:
                        run_digits.append(d * _MULTIPLIER_WORDS[tj])
                        has_spoken_word = True
                        j += 2
                        continue
                if tj in _STRICT_DIGIT_WORDS:
                    run_digits.append(_STRICT_DIGIT_WORDS[tj])
                    has_spoken_word = True
                    if tj in _HINDI_DIGIT_KEYS:
                        has_hindi_word = True
                    j += 1
                elif run_digits and tj in {"oh", "o", "won", "too", "for", "ate", "do", "no"}:
                    # Only treat ambiguous "do"/"for"/etc. as digits if already in a multi-digit run,
                    # and for "do"/"no" only when the run looks Hindi or continues immediately with digits.
                    if tj in {"do", "no"}:
                        nxt_is_hindi = (j + 1 < n) and (tokens[j + 1].lower() in _STRICT_DIGIT_WORDS or tokens[j + 1].isdigit())
                        if not (has_hindi_word or nxt_is_hindi):
                            break
                        has_hindi_word = True
                    run_digits.append(_DIGIT_WORDS[tj])
                    has_spoken_word = True
                    j += 1
                elif tokens[j].isdigit() and len(tokens[j]) <= 4:
                    run_digits.append(tokens[j])
                    j += 1
                elif tokens[j] in {"-", " "} and j + 1 < n:
                    j += 1
                else:
                    break

            collapsed = "".join(run_digits)
            min_len = 3 if has_hindi_word else 2
            if len(run_digits) >= min_len and (has_spoken_word or len(collapsed) >= 4):
                out.append(collapsed)
                i = j
                continue

        out.append(tokens[i])
        i += 1

    rejoined = ""
    for idx, tok in enumerate(out):
        if idx == 0:
            rejoined = tok
        elif tok in {".", ",", "?", "!", ":", ";", "%"}:
            rejoined += tok
        else:
            rejoined += " " + tok
    return rejoined


def has_fuzzy_phrase(text: str, phrase: str, threshold: int = 82) -> bool:
    """Check whether phrase appears in text, allowing for ASR typos."""
    norm_text = text.lower()
    norm_phrase = phrase.lower()
    if norm_phrase in norm_text:
        return True
    if fuzz.partial_ratio(norm_phrase, norm_text) >= threshold:
        return True
    skel_text = phonetic_key(norm_text)
    skel_phrase = phonetic_key(norm_phrase)
    if skel_phrase and len(skel_phrase) >= 4 and fuzz.partial_ratio(skel_phrase, skel_text) >= threshold:
        return True
    return False


@lru_cache(maxsize=8192)
def clean_asr_text(text: str) -> NormalizedText:
    """Clean up ASR homophones, split digits, and Hinglish terms."""
    lowered = re.sub(r"\s+", " ", text.strip().lower())
    for pattern, repl in _HOMOPHONE_REPLACEMENTS:
        lowered = pattern.sub(repl, lowered)

    digits_collapsed = collapse_spoken_digits(lowered)

    # Join spaced single letters in spoken PAN patterns like "a b c d e 1234 f"
    digits_collapsed = re.sub(
        r"\b([a-z])\s+([a-z])\s+([a-z])\s+([a-z])\s+([a-z])\s+(\d{4})\s+([a-z])\b",
        lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}{m.group(4)}{m.group(5)}{m.group(6)}{m.group(7)}".upper(),
        digits_collapsed,
        flags=re.IGNORECASE,
    )

    hinglish_cues: list[str] = []
    for h_phrase, en_equiv in _HINGLISH_CANONICAL_MAP.items():
        if h_phrase in digits_collapsed:
            hinglish_cues.append(en_equiv)

    augmented = digits_collapsed
    if hinglish_cues:
        augmented = f"{digits_collapsed} {' '.join(hinglish_cues)}"

    return NormalizedText(
        original=text,
        normalized_text=lowered,
        digits_collapsed_text=digits_collapsed,
        hinglish_augmented_text=augmented,
        phonetic_key=phonetic_key(augmented),
    )
