"""Keep terms together and check display intervals against time-aligned speech."""
from bisect import bisect_left, bisect_right
import math
import re

from caption_format import WORD, plain_math, split_cue


COMMON_TERMS = (
    "conditional probability", "maximum likelihood estimation", "maximum likelihood estimator",
    "probability density function", "cumulative distribution function", "standard deviation",
    "confidence interval", "random variable", "expected value", "linear regression",
    "gradient descent", "learning rate", "support vector machine", "neural network",
)


def course_terms(glossary):
    names = set(COMMON_TERMS)
    for line in glossary.splitlines():
        term = re.split(r"\s*(?:=>|=|：|:|\t)\s*", line.strip(), maxsplit=1)[0]
        if term and not term.startswith("#") and not re.search(r"[\u3400-\u9fff]", term):
            names.add(term)
    patterns = []
    for term in sorted(names):
        words = re.split(r"[\s‐‑-]+", term.strip())
        if len(words) > 1:
            body = r"[\s‐‑-]+".join(re.escape(w) for w in words)
            patterns.append(re.compile(r"(?<!\w)" + body + r"(?!\w)", re.I))
    return patterns


def interior_breaks(text, terms):
    starts = [w.start() for w in WORD.finditer(text)]
    protected = set()
    for term in terms:
        for m in term.finditer(text):
            protected.update(range(bisect_right(starts, m.start()), bisect_left(starts, m.end())))
    return protected


def timed_tokens(words):
    tokens = []
    for w in words:
        a, b = w.get("start"), w.get("end")
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (a, b)) or not 0 <= a <= b:
            return []
        for token in WORD.findall(w.get("word", "").casefold()):
            if token == "f" and tokens and tokens[-1][0] in ("small", "big"):
                _, a0, _, prob = tokens.pop()
                tokens.append(("f", a0, b, min(prob, w.get("probability", 1))))
            else:
                tokens.append((token, a, b, w.get("probability", 1)))
    return tokens


def matching_span(text, words):
    """Locate the complete phrase once in an independent, timestamped transcription."""
    expected = WORD.findall(plain_math(text).casefold())
    tokens = timed_tokens(words)
    if not expected:
        return None
    names = [t[0] for t in tokens]
    matches = [i for i in range(len(names) - len(expected) + 1) if names[i:i + len(expected)] == expected]
    if len(matches) != 1:
        return None
    window = tokens[matches[0]:matches[0] + len(expected)]
    if (sum(t[3] for t in window) / len(window) < .75
            or any(p[1] > q[1] or p[2] > q[2] for p, q in zip(window, window[1:]))
            or window[0][1] >= window[-1][2]):
        return None
    return window[0][1], window[-1][2]


def arrange_group(group, terms):
    text = " ".join(s["text"] for s in group)
    cue = {"text": text, "start": group[0]["start"], "end": group[-1]["end"]}
    clocks, measured, low_confidence = [], [], []
    for source in group:
        words = list(WORD.finditer(source["text"]))
        times = timed_tokens(source.get("words", []))
        aligned = (bool(times) and [t[0] for t in times] == [w[0].casefold() for w in words]
                   and all(p[1] <= q[1] and p[2] <= q[2] for p, q in zip(times, times[1:])))
        for i, word in enumerate(words):
            if aligned:
                a, b = times[i][1:3]
            else:
                duration = source["end"] - source["start"]
                a, b = (source["start"] + duration * pos / len(source["text"])
                        for pos in (word.start(), word.end()))
            clocks.append((a, b))
            measured.append(aligned)
            low_confidence.append(source.get("low_confidence", False))
    tokens = list(WORD.finditer(text))
    boundaries = {}
    for i in range(1, len(tokens)):
        pos = tokens[i - 1].end()
        gap = text[pos:tokens[i].start()]
        a = clocks[i][0]
        boundaries[pos + len(gap.rstrip())] = round(a * 1000), max(0, a - clocks[i-1][1])
    parts = split_cue(cue, protected=interior_breaks(text, terms), boundaries=boundaries)
    i = 0
    for part in parts:
        stop = i + len(WORD.findall(part["text"]))
        if stop > i and all(measured[i:stop]):
            part["spoken"] = clocks[i][0], clocks[stop - 1][1]
        if any(low_confidence[i:stop]):
            part["low_confidence"] = True
        i = stop
    return parts


def arrange_cues(sources, terms):
    """Rejoin an existing boundary only when a term crosses adjacent speech."""
    sources = [{**s, "text": plain_math(s["text"])} for s in sources]
    protected = interior_breaks(" ".join(s["text"] for s in sources), terms)
    result, group = [], []
    count = 0
    for source in sources:
        if group and (count not in protected or not 0 <= source["start"] - group[-1]["end"] <= .6):
            result.extend(arrange_group(group, terms))
            group = []
        group.append(source)
        count += len(WORD.findall(source["text"]))
    if group:
        result.extend(arrange_group(group, terms))
    return result


def verify_times(cues, lower, upper, listen, trim_silence=None):
    """Consult nearby audio for dense cues. Rate alone never changes or flags a cue."""
    for i, cue in enumerate(cues):
        start, end = cue["start"], cue["end"]
        span = cue.pop("spoken", None)
        count = len(WORD.findall(cue["text"]))
        if count >= 5 and count > 6 * (end - start):
            a, b = max(lower, start - 4), min(upper, end + 4)
            found = matching_span(cue["text"], listen(a, b))
            if found and 0 <= found[0] < found[1] <= b - a + .001:
                span = a + found[0], a + found[1]
        if not span or span[0] >= span[1]:
            continue
        # Ignore small quantization differences. If speech was clipped, use both
        # measured endpoints so a shifted cue is moved rather than stretched.
        if span[0] >= start - .08 and span[1] <= end + .08:
            continue
        if trim_silence and lower <= span[0] < span[1] <= upper + .001:
            span = trim_silence(*span)
            if not span or (span[0] >= start - .08 and span[1] <= end + .08):
                continue
        a, b = (round(v, 3) for v in span)
        if a >= b:
            continue
        left = max(lower, cues[i-1]["end"]) if i else lower
        right = min(upper, cues[i+1]["start"]) if i+1 < len(cues) else upper
        if round(left, 3) <= a < b <= round(right, 3):
            cue.update(start=a, end=b)
        else:
            cue["timing_review"] = (
                f"字幕区间 {start:.3f}–{end:.3f} 秒，词级对齐为 {span[0]:.3f}–{span[1]:.3f} 秒。"
                "请回听相邻字幕，确认交界处。")
