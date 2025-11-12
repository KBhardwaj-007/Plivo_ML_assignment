import re
from typing import List
from rapidfuzz import process, fuzz

EMAIL_TOKEN_PATTERNS = [
    (r'\b\(?(at|@)\)?\b', '@'),
    (r'\b(dot)\b', '.'),
    (r'\s*@\s*', '@'),
    (r'\s*\.\s*', '.')
]

def collapse_spelled_letters(s: str) -> str:
    # Collapse sequences like 'g m a i l' -> 'gmail'
    # (No changes to this function)
    tokens = s.split()
    out = []
    i = 0
    while i < len(tokens):
        if all(len(t)==1 for t in tokens[i:i+5]) and i+4 <= len(tokens):
            out.append(''.join(tokens[i:i+5]))
            i += 5
        else:
            out.append(tokens[i])
            i += 1
    return ' '.join(out)

def normalize_email_tokens(s: str) -> str:
    # (No changes to this function)
    s2 = s
    s2 = collapse_spelled_letters(s2)
    for pat, rep in EMAIL_TOKEN_PATTERNS:
        s2 = re.sub(pat, rep, s2, flags=re.IGNORECASE)
    s2 = re.sub(r'\s*([@\.])\s*', r'\1', s2)
    return s2

# Numbers: handle 'double nine', 'triple zero', 'oh' for zero
NUM_WORD = {
    'zero':'0','oh':'0','one':'1','two':'2','three':'3','four':'4','five':'5',
    'six':'6','seven':'7','eight':'8','nine':'9'
}

def words_to_digits(seq: List[str]) -> str:
    # --- START OF CHANGE ---
    # Added logic for 'double' and 'triple' modifiers.
    out = []
    i = 0
    while i < len(seq):
        tok = seq[i].lower()
        if tok in ('double','triple') and i+1 < len(seq):
            times = 2 if tok=='double' else 3
            nxt = seq[i+1].lower()
            if nxt in NUM_WORD:
                out.append(NUM_WORD[nxt] * times)
                i += 2 # Skip the next token
                continue
        if tok in NUM_WORD:
            out.append(NUM_WORD[tok])
        else:
            # stop on first non-number word to avoid over-matching
            break 
        i += 1
    return ''.join(out)
    # --- END OF CHANGE ---


def normalize_numbers_spoken(s: str) -> str:
    # (No changes to this function, but it's now more powerful due to words_to_digits)
    tokens = s.split()
    out = []
    i = 0
    while i < len(tokens):
        # greedy take up to 8 tokens for number
        # A longer window might be better for phone numbers.
        for j in range(min(8, len(tokens) - i), 1, -1):
            window = tokens[i:i+j]
            wd = words_to_digits(window)
            if len(wd) >= 2: # Heuristic: treat as a number if it produces multiple digits
                out.append(wd)
                i += j
                break
        else: # no number sequence found
            out.append(tokens[i])
            i += 1
    return ' '.join(out)


def normalize_currency(s: str) -> str:
    # --- START OF CHANGE ---
    # Replaced placeholder with full implementation for Indian currency format.
    # Replace 'rupees ...' preceding digits with ₹
    s = re.sub(r'\b(rupees|rs)\s+', '₹', s, flags=re.IGNORECASE)

    def indian_group(num_str: str) -> str:
        """Formats a number string with Indian grouping, e.g., 50000 -> 50,000"""
        if not num_str.isdigit(): return num_str
        x = str(num_str)
        if len(x) <= 3: return x
        last3 = x[-3:]
        rest = x[:-3]
        parts = []
        while len(rest) > 2:
            parts.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest: parts.insert(0, rest)
        return ','.join(parts + [last3])

    def repl(m):
        # Extracts digits, formats them, and adds the currency symbol back.
        raw_digits = re.sub(r'[^0-9]', '', m.group(0))
        if not raw_digits: return m.group(0)
        return '₹' + indian_group(raw_digits)

    # Apply the formatting to patterns like ₹50000 or ₹ 50000
    s = re.sub(r'₹\s*[0-9,]+', repl, s)
    return s
    # --- END OF CHANGE ---


def correct_names_with_lexicon(s: str, names_lex: List[str], threshold: int = 90) -> str:
    # --- START OF CHANGE ---
    # Minor tweak: process the lowercased token for better matching.
    tokens = s.split()
    out = []
    for t in tokens:
        # Use lowercased token for matching to handle capitalization variants.
        best = process.extractOne(t.lower(), names_lex, scorer=fuzz.ratio)
        if best and best[1] >= threshold:
            # Append the correct lexicon entry, preserving its capitalization.
            out.append(best[0])
        else:
            out.append(t)
    return ' '.join(out)
    # --- END OF CHANGE ---

def generate_candidates(text: str, names_lex: List[str]) -> List[str]:
    # (No changes to this function)
    cands = set()
    t = text
    # Base clean-ups
    t1 = normalize_email_tokens(t)
    t1 = normalize_numbers_spoken(t1)
    t1 = normalize_currency(t1)
    t1 = correct_names_with_lexicon(t1, names_lex)
    cands.add(t1)

    # Variants
    t2 = correct_names_with_lexicon(normalize_email_tokens(text), names_lex)
    cands.add(t2)
    t3 = normalize_currency(normalize_numbers_spoken(text))
    cands.add(t3)
    t4 = correct_names_with_lexicon(text, names_lex)
    cands.add(t4)
    cands.add(text)

    out = list(cands)
    out = sorted(out, key=lambda x: len(x))[:5]
    return out