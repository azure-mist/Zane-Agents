"""Freeze per-recording, time-local vocabulary selected from course materials."""
import json
import math
from pathlib import Path
import re


def load_context(path, media, duration):
    path = Path(path).resolve()
    plan = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(plan, dict) or not isinstance(plan.get("media"), str):
        raise ValueError("Course context requires a media path")
    if (path.parent / plan["media"]).resolve() != media.resolve():
        raise ValueError("Course context belongs to a different recording")
    sources = plan.get("sources")
    if not isinstance(sources, dict) or not sources:
        raise ValueError("List the source files and their intended uses")
    for key, src in sources.items():
        if not isinstance(src, dict) or not all(isinstance(src.get(k), str) and src[k].strip()
                                               for k in ("path", "use")):
            raise ValueError(f"Missing source path or usage for {key}")
        source = (path.parent / src["path"]).resolve()
        if not source.is_file():
            raise ValueError(f"Missing course material: {source}")
        src["path"] = str(source)
    spans = plan.get("spans")
    if not isinstance(spans, list):
        raise ValueError("Course context requires a spans list")
    previous = 0
    for span in spans:
        if not isinstance(span, dict):
            raise ValueError("Invalid course context span")
        start, end = span.get("start"), span.get("end")
        if not all(type(t) in (int, float) and math.isfinite(t) for t in (start, end)):
            raise ValueError("Context times must be finite seconds")
        if not previous <= start < end <= duration + .001 or round(start * 1000) >= round(end * 1000):
            raise ValueError("Course context spans must be ordered, disjoint and inside the recording")
        previous = end
        terms = span.get("terms")
        if not isinstance(terms, list) or not terms or not all(isinstance(t, str) and t.strip() for t in terms):
            raise ValueError("Each matched span needs a short list of spoken-language terms")
        if len(", ".join(terms)) > 400:
            raise ValueError("Keep each span's vocabulary within 400 characters")
        if not isinstance(span.get("source"), str) or span["source"] not in sources:
            raise ValueError("Unknown source for course context span")
    context = {"media": str(media), "sources": sources, "spans": spans}
    if "compare_draft" in plan:
        draft = plan["compare_draft"]
        if not isinstance(draft, str) or draft not in sources:
            raise ValueError("compare_draft must name the English SRT source to compare")
        context["compare_draft"] = draft
    return context


def context_window(spans, cursor, rate, total):
    """Return the next change in context (PCM frames) and optional ASR prompt."""
    for span in spans:
        start, end = (round(span[k] * rate) for k in ("start", "end"))
        if cursor < start:
            return min(total, start), None
        if cursor < end:
            return min(total, end), ", ".join(span["terms"])
    return total, None


def unmatched_terms(cues, comparison, spans):
    """Compare a term where it occurs against all overlapping comparison cues."""
    first = 0
    span_index = 0
    for index, cue in enumerate(cues):
        start, end = cue["start"], cue["end"]
        while first < len(comparison) and comparison[first]["end"] <= start:
            first += 1
        while span_index < len(spans) and spans[span_index]["end"] <= start:
            span_index += 1
        terms = set()
        for i in range(span_index, len(spans)):
            span = spans[i]
            if span["start"] >= end:
                break
            terms.update(span["terms"])
        if not terms:
            continue
        nearby = []
        for i in range(first, len(comparison)):
            other = comparison[i]
            if other["start"] >= end:
                break
            overlap = min(end, other["end"]) - max(start, other["start"])
            if overlap > 0:
                nearby.append((i, overlap, other["text"]))
        if not nearby:
            continue
        nearby_text = " ".join(text for _, _, text in nearby)
        for term in sorted(terms):
            pattern = re.compile(r"(?<!\w)" + re.escape(term.strip()) + r"(?!\w)", re.I)
            if pattern.search(cue["text"]) and not pattern.search(nearby_text):
                yield index, max(nearby, key=lambda match: match[1])[0], term


def term_differences(cues, draft, spans, video_id):
    """Flag both added and dropped terms against the new subtitle timeline."""
    changes = {}
    for index, _, term in unmatched_terms(cues, draft, spans):
        changes.setdefault(index, set()).add(term)
    for _, index, term in unmatched_terms(draft, cues, spans):
        changes.setdefault(index, set()).add(term)
    return [{**cues[index], "kind": "course_terms", "cue": index + 1, "video_id": video_id,
             "blocking": False, "error": "与同时段粗稿的术语差异：" + ", ".join(sorted(terms))}
            for index, terms in sorted(changes.items())]
