"""Plain-text math and phrase-aware English SRT cue boundaries."""
import re
from collections import Counter


TARGET_WORDS = 15
MAX_WORDS = 18
WORD = re.compile(r"[^\W_]+(?:['’.\-][^\W_]+)*")
SINGLE_DOLLAR = re.compile(r"(?<![\\$])\$(?![\s$])([^$\n]*?)(?<!\s)\$(?![\d$])")
SPOKEN_F = re.compile(r"(?<![A-Za-z0-9_])(small|big)\s+f(?![A-Za-z0-9_])", re.I)
LETTER_F = re.compile(r"(?<![A-Za-z0-9_])[fF](?![A-Za-z0-9_])")
HAN = re.compile(r"[\u3400-\u9fff]")
INLINE_EXPR = re.compile(r"[A-Za-z0-9\u0370-\u03ff_(){}\[\]^=+*/<>|×÷≤≥≠≈√∑∞−%\- ]+")
DEPENDENT = set("a an the of to by for with from at in into is are was were and or".split())
CLAUSE = set("and but because while whereas although when if then so which where".split())


def space_expression(match):
    expr = match[0]
    if not re.search(r"[A-Za-z\u0370-\u03ff=^×÷≤≥≠≈√∑∞]", expr):
        return expr
    before = match.string[max(0, match.start() - 1):match.start()]
    after = match.string[match.end():match.end() + 1]
    return (" " if HAN.fullmatch(before) else "") + expr + (" " if HAN.fullmatch(after) else "")


def plain_math(text):
    text = text.replace("$$", " ")
    text = SINGLE_DOLLAR.sub(r" \1 ", text)
    for delimiter in (r"\(", r"\)", r"\[", r"\]"):
        text = text.replace(delimiter, " ")
    text = SPOKEN_F.sub(lambda m: "f" if m[1].lower() == "small" else "F", text)
    text = re.sub(r"([大小])写(?:的)?(?:字母)?\s*[fF](?![A-Za-z0-9_])",
                  lambda m: " F " if m[1] == "大" else " f ", text)
    text = INLINE_EXPR.sub(space_expression, text)
    text = re.sub(r"\s+([,.;:!?，。；：！？、])", r"\1", text)
    return " ".join(text.split())


def check_letters(english, chinese):
    expected = Counter(LETTER_F.findall(english))
    if expected and Counter(LETTER_F.findall(chinese)) != expected:
        raise ValueError("Variable f/F missing, repeated or changed case")


def check_english(text):
    if not text or text != plain_math(text) or len(WORD.findall(text)) > MAX_WORDS:
        raise ValueError("English cue must use plain text and contain at most 18 words")


def phrase_breaks(text, words, acoustic, protected=()):
    """Minimize the cost of all breaks together, including the final fragment."""
    size = len(words)
    costs = [float("inf")] * size + [0]
    term_cuts = [size + 1] * size + [0]
    following = [size] * size
    for first in reversed(range(size)):
        for stop in range(first + 1, min(size, first + MAX_WORDS) + 1):
            length = stop - first
            cost = 8 + (length - TARGET_WORDS) ** 2 * .10 + max(0, 5 - length) ** 2
            if stop < size:
                gap = text[words[stop - 1].end():words[stop].start()]
                left, right = words[stop - 1][0].lower(), words[stop][0].lower()
                if re.search(r"[.!?;]", gap):
                    cost -= 16
                elif "," in gap or ":" in gap:
                    cost -= 11
                elif right in CLAUSE:
                    cost -= 7
                elif left in DEPENDENT:
                    cost += 12
                if not gap.isspace() and not re.search(r"[.!?;,:]", gap):
                    cost += 20  # Inside a formula, identifier or parenthetical.
                boundary = words[stop - 1].end() + len(gap.rstrip())
                pause = acoustic.get(boundary, (0, 0))[1]
                cost -= min(8, max(0, pause - .15) * 14)
            cost += costs[stop]
            cuts = term_cuts[stop] + (stop in protected)
            if (cuts, cost) < (term_cuts[first], costs[first]):
                term_cuts[first], costs[first], following[first] = cuts, cost, stop
    stops = []
    first = 0
    while following[first] < size:
        first = following[first]
        # Keep closing punctuation on the left and opening brackets on the right.
        gap = text[words[first - 1].end():words[first].start()]
        opening = re.search(r"""[(\[{"“‘]+$""", gap)
        stops.append(words[first].start() - len(opening[0]) if opening else words[first].start())
    return stops


def split_cue(cue, timed_words=(), offset=0, *, protected=(), boundaries=None):
    text = plain_math(cue["text"])
    if not text:
        raise ValueError("Empty subtitle after math formatting")
    words = list(WORD.finditer(text))
    if len(words) <= MAX_WORDS:
        return [{**cue, "text": text}]
    # Whisper words may tokenize a contraction or a spoken variable differently.
    # Accept an acoustic boundary only if its normalized text prefix matches exactly.
    acoustic = {} if boundaries is None else boundaries
    raw = ""
    for word, next_word in zip(timed_words, timed_words[1:]):
        raw += word["word"]
        prefix = plain_math(raw)
        if prefix and text.startswith(prefix):
            next_start = next_word["start"]
            acoustic[len(prefix)] = (round((offset + next_start) * 1000),
                                     next_start - word.get("end", next_start))
    stops = phrase_breaks(text, words, acoustic, protected)
    pieces = [text[a:b].strip() for a, b in zip([0] + stops, stops + [len(text)])]
    start, end = round(cue["start"] * 1000), round(cue["end"] * 1000)
    if end - start < len(pieces):
        raise ValueError("Segment is too short for distinct millisecond cue times")
    result = []
    begin = start
    for i, piece in enumerate(pieces):
        if i == len(stops):
            finish = end
        else:
            estimate = start + round((end - start) * stops[i] / len(text))
            boundary = acoustic.get(len(text[:stops[i]].rstrip()), (estimate, 0))[0]
            latest = end - (len(pieces) - i - 1)
            if not begin < boundary <= latest:
                boundary = estimate
            finish = max(begin + 1, min(latest, boundary))
        result.append({"start": begin / 1000, "end": finish / 1000, "text": piece})
        begin = finish
    return result
