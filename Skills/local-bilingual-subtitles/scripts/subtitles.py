"""Offline English ASR + loopback Ollama translation. No automatic downloads."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave
import zipfile
from review_checklist import workspace_for, update_checklists
from caption_format import check_english, check_letters, plain_math, split_cue
from speech_cues import arrange_cues, course_terms, verify_times
from course_context import context_window, load_context, term_differences

VERSION = "1.5.0"
SUBTITLE_SUFFIXES = {"chinese": ".zh.srt", "english": ".en.srt", "bilingual": ".zh-en.srt"}
MEDIA_SUFFIXES = {".mp4", ".m4v", ".mkv", ".mov", ".webm", ".avi", ".wav", ".flac",
                  ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".wma"}
KIND = "local-bilingual-subtitles/v1"
SKILL = Path(__file__).resolve().parents[1]
PROMPT = (
    "Translate one English subtitle fragment into Simplified Chinese. Return JSON {\"zh\":\"...\"}. "
    "Translate only the supplied fragment, even if incomplete. No explanations or invented context. "
    "Preserve negation, numeric values and their signs, units, variables and formulas. "
    "Keep numbers as Arabic digits, including repeated numbers; retain model names. "
    "For an unintelligible word keep it and append 听辨待核对."
)
MATH_PROMPT = (
    " Write math as plain subtitle text, with spaces between prose and formulas. "
    "Use f and F exactly as supplied, including case, without spelling out their case or size. "
    "Use readable notation like x^2 or α. Use no Markdown or LaTeX delimiters."
)


def translation_prompt(job):
    return PROMPT + (MATH_PROMPT if job.get("short_cues") else "")


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def flat(text):
    return " ".join(str(text).split()).strip()


def save(job):
    job["updated"] = now()
    atomic_json(job["job"], job)


def emit(value):
    print(json.dumps(value, ensure_ascii=False), flush=True)


def log(job, message):
    # Detailed progress goes to the local log, never a transcript dump.
    with Path(job["log"]).open("a", encoding="utf-8") as f:
        f.write(f"[{now()}] {message}\n")


def checked_config(args=None):
    config = read_json(SKILL / "config.local.json")
    source = Path(config.get("whisper_config", ""))
    existing = read_json(source) if source.is_file() else {}
    config["ffmpeg"] = config.get("ffmpeg") or existing.get("ffmpeg") or shutil.which("ffmpeg")
    config["model_path"] = config.get("model_path") or str(
        Path(existing.get("model_dir", "")) / "large-v3-turbo.pt")
    config["python"] = config.get("python") or sys.executable
    for key in ("ollama_model", "device", "chunk_seconds"):
        if args and getattr(args, key, None) is not None:
            config[key] = getattr(args, key)
    if args and getattr(args, "workers", None) is not None:
        config["translation_workers"] = args.workers
    config.setdefault("chunk_seconds", 600)
    config.setdefault("translation_workers", 2)
    config.setdefault("request_timeout", 180)
    config.setdefault("translation_attempts", 3)
    config.setdefault("num_ctx", 4096)
    config.setdefault("keep_alive", "5m")
    if not 30 <= config["chunk_seconds"] <= 1800:
        raise ValueError("chunk_seconds must be between 30 and 1800")
    if not 1 <= config["translation_workers"] <= 8:
        raise ValueError("workers must be between 1 and 8")
    if not 1 <= config["translation_attempts"] <= 3:
        raise ValueError("translation_attempts must be between 1 and 3")
    url = urllib.parse.urlsplit(config["ollama_url"])
    if url.scheme != "http" or url.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Only loopback http Ollama URLs are allowed")
    if url.username or url.password or url.query or url.fragment or url.path not in {"", "/"}:
        raise ValueError("Ollama URL must be a plain loopback origin")
    config["ollama_url"] = config["ollama_url"].rstrip("/")
    return config


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Ollama HTTP redirects are disabled")


def api(config, endpoint, payload=None):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(config["ollama_url"] + endpoint, data=body,
                                     headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with opener.open(request, timeout=config["request_timeout"]) as response:
        return json.load(response)


def local_model(config):
    models = api(config, "/api/tags").get("models", [])
    name = config["ollama_model"]
    model = next((m for m in models if name in {m.get("name"), m.get("model")}), None)
    if not model:
        raise ValueError(f"Ollama model is not installed locally: {name}; no download attempted")
    details = api(config, "/api/show", {"model": name})
    if ("cloud" in name.lower() or model.get("remote_host") or model.get("remote_model")
            or details.get("remote_host") or details.get("remote_model")
            or model.get("size", 0) < 10_000_000):
        raise ValueError("A local model with local weights is required")
    return model


def command(arguments):
    result = subprocess.run([str(a) for a in arguments], capture_output=True,
                            encoding="utf-8", errors="replace", check=False,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        raise RuntimeError(f"{Path(str(arguments[0])).name} exited {result.returncode}: "
                           + result.stderr[-1800:])
    return result.stdout


def doctor(config):
    info = {"version": VERSION, "python": sys.executable, "checks": {}, "errors": []}
    for package in ("openai-whisper", "torch", "numpy"):
        try:
            info["checks"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            info["errors"].append(f"Missing package: {package}")
    for key in ("python", "model_path"):
        info["checks"][key] = config[key]
        if not Path(config[key]).is_file():
            info["errors"].append(f"Missing file: {key}")
    try:
        ffmpeg = Path(config["ffmpeg"] or "")
        probe = ffmpeg.with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
        info["checks"]["ffmpeg"] = command([ffmpeg, "-version"]).splitlines()[0]
        info["checks"]["ffprobe"] = command([probe, "-version"]).splitlines()[0]
    except Exception as e:
        info["errors"].append(str(e))
    try:
        m = local_model(config)
        info["checks"]["ollama"] = {"url": config["ollama_url"], "model": m["name"],
                                     "digest": m.get("digest"), "size": m.get("size")}
    except Exception as e:
        info["errors"].append(str(e))
    info["ok"] = not info["errors"]
    return info


def probe_video(config, path):
    ffprobe = Path(config["ffmpeg"]).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
    result = json.loads(command([ffprobe, "-v", "error", "-show_entries",
                                 "format=duration:stream=codec_type,duration", "-of", "json", path]))
    if not any(s["codec_type"] == "audio" for s in result.get("streams", [])):
        raise ValueError(f"No audio stream: {path}")
    duration = float(result["format"]["duration"])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Invalid video duration: {path}")
    return duration


def stamp(seconds):
    ms = round(seconds * 1000)
    whole, millis = divmod(ms, 1000)
    minute, second = divmod(whole, 60)
    hour, minute = divmod(minute, 60)
    return f"{hour:02d}:{minute:02d}:{second:02d},{millis:03d}"


def parse_srt(path):
    text = Path(path).read_text(encoding="utf-8-sig").strip()
    if not text or "\ufffd" in text:
        raise ValueError(f"Empty or invalid UTF-8 subtitles: {path}")
    cues = []
    for index, block in enumerate(re.split(r"\r?\n\s*\r?\n", text), 1):
        lines = block.splitlines()
        if len(lines) < 3 or lines[0] != str(index):
            raise ValueError(f"Invalid subtitle index {index}: {path}")
        match = re.fullmatch(r"(\d{2,}:\d{2}:\d{2},\d{3}) --> (\d{2,}:\d{2}:\d{2},\d{3})", lines[1])
        if not match:
            raise ValueError(f"Invalid timestamp {index}: {path}")
        times = []
        for s in match.groups():
            h, m, sec, ms = map(int, re.split(r"[:,]", s))
            if m >= 60 or sec >= 60:
                raise ValueError("Invalid timestamp components")
            times.append(((h * 3600 + m * 60 + sec) * 1000 + ms) / 1000)
        cues.append({"start": times[0], "end": times[1], "lines": lines[2:]})
    return cues


def validate_cues(cues, duration):
    previous = -1.0
    if not cues:
        raise ValueError("No speech captions found")
    for c in cues:
        start, end = c["start"], c["end"]
        if not (math.isfinite(start) and math.isfinite(end)
                and 0 <= start < end <= duration + .001 and start >= previous):
            raise ValueError(f"Invalid subtitle time range: {start}, {end}")
        if round(end * 1000) <= round(start * 1000) or not flat(c["text"]):
            raise ValueError("Zero-duration or empty caption")
        previous = start


def render(cues, translations=None):
    if translations is not None and len(cues) != len(translations):
        raise ValueError("Caption/translation count mismatch")
    blocks = []
    for i, c in enumerate(cues, 1):
        lines = [str(i), f'{stamp(c["start"])} --> {stamp(c["end"])}']
        if translations is not None:
            lines.append(flat(translations[i - 1]))
        lines.append(flat(c["text"]))
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


CN_DIGITS = dict(zip("零〇一二两三四五六七八九", (0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9)))
CN_PATTERN = r"[零〇一二两三四五六七八九十百千万亿点]+"


def chinese_number(text):
    if "点" in text:
        whole, fraction = text.split("点", 1)
        return chinese_number(whole or "零") + float("0." + "".join(str(CN_DIGITS[c]) for c in fraction))
    if all(c in CN_DIGITS for c in text):
        return float("".join(str(CN_DIGITS[c]) for c in text))
    total = section = number = 0
    for c in text:
        if c in CN_DIGITS:
            number = CN_DIGITS[c]
        elif c in "十百千":
            section += (number or 1) * {"十": 10, "百": 100, "千": 1000}[c]
            number = 0
        elif c == "万":
            section = (section + number or 1) * 10000
            number = 0
        elif c == "亿":
            total = (total + section + number or 1) * 100000000
            section = number = 0
    return total + section + number


def quantities(text, english):
    text = text.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉−－％", "0123456789--%"))
    text = re.sub(r"(?<=\d)[,，](?=\d{3}(?:\D|$))", "", text)
    text = re.sub(r"(?<=\d)[xX](?=\d)", "×", text)
    text = re.sub(r"负\s*(?=\d)", "-", text)
    text = re.sub(r"\bnegative\s+(?=\d)", "-", text, flags=re.I)
    text = re.sub(r"百分之\s*(\d+(?:\.\d+)?)", r"\1%", text)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*[dD]\b", r"\1维", text) if english else text
    # Evaluate explicit numeric fractions before scanning standalone values.
    text = re.sub(r"(?<!\w)(-?\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)",
                  lambda m: str(float(m[1]) / float(m[2])) if float(m[2]) else m[0], text)
    result = []
    for m in re.finditer(r"(?<![A-Za-z0-9_.])-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", text):
        value = float(m[0])
        suffix = text[m.end():].lstrip().lower()
        for unit, scale in (("trillion", 1e12), ("billion", 1e9), ("million", 1e6), ("thousand", 1e3),
                            ("万亿", 1e12), ("千万", 1e7), ("百万", 1e6), ("亿", 1e8), ("万", 1e4), ("千", 1e3), ("百", 1e2)):
            if suffix.startswith(unit):
                value *= scale
                break
        if suffix.startswith(("%", "percent")):
            value /= 100
        result.append(value)
    if not english:
        # Arabic numerals are requested; these equivalents reduce false review flags.
        for m in re.finditer(r"负?" + CN_PATTERN, text):
            # Skip a unit attached to an Arabic digit (already scaled above).
            if m.start() and text[m.start() - 1].isdigit():
                continue
            try:
                result.append((-1 if m[0].startswith("负") else 1) * chinese_number(m[0].lstrip("负")))
            except (KeyError, ValueError):
                pass
        for den, num in re.findall("(" + CN_PATTERN + r")分之(" + CN_PATTERN + ")", text):
            if chinese_number(den):
                result.append(chinese_number(num) / chinese_number(den))
        for century, decade in re.findall(r"(\d+)\s*世纪\s*(\d+)\s*年代", text):
            result.append((int(century) - 1) * 100 + int(decade))
        if "一半" in text:
            result.append(.5)
    return result


def numeric_ok(english, chinese):
    available = quantities(chinese, False)
    for value in quantities(english, True):
        index = next((i for i, z in enumerate(available)
                      if math.isclose(value, z, rel_tol=1e-8, abs_tol=1e-8)), None)
        if index is None:
            return False
        available.pop(index)
    return True


def symbolic_text(text):
    functions = {"relu", "softmax", "sigmoid", "tanh", "log", "exp", "sqrt", "max", "min",
                 "argmax", "argmin", "sin", "cos", "pytorch", "numpy", "cuda"}
    prose = {"so", "we", "if", "to", "in", "or", "be", "as", "of", "it", "is", "at", "on", "by", "he", "do", "an", "am", "no", "ok", "i"}
    return (bool(re.search(r"[A-Za-z0-9\u0370-\u03ff]", text))
            and all((len(w) <= 2 and w.lower() not in prose) or w.lower() in functions
                    for w in re.findall(r"[A-Za-z]+", text)))


def check_translation(english, chinese, short_cues=True):
    if not isinstance(chinese, str) or not flat(chinese):
        raise ValueError("Empty translation")
    chinese = flat(chinese)
    if short_cues:
        chinese = plain_math(chinese)
        if not chinese:
            raise ValueError("Empty translation after math formatting")
        check_letters(english, chinese)
    if re.search(r"无法翻译|请提供更多|不能翻译|无法提供翻译", chinese):
        raise ValueError("Translation refused")
    if (re.search(r"[A-Za-z]{3}", english) and not re.search(r"[\u3400-\u9fff]", chinese)
            and not (symbolic_text(english) and symbolic_text(chinese))):
        raise ValueError("English prose was not translated to Chinese")
    if not numeric_ok(english, chinese):
        raise ValueError("Numeric value/sign/count mismatch")
    return chinese


def no_reparse(path):
    path = Path(path).absolute()
    for p in (path, *path.parents):
        if p.exists() and (p.is_symlink() or getattr(p.lstat(), "st_file_attributes", 0) & 0x400):
            raise ValueError(f"Symbolic links/reparse points are not allowed for task work: {p}")


def load_job(path):
    path = Path(path).resolve()
    job = read_json(path)
    if job.get("kind") != KIND or not re.fullmatch(r"run-\d{8}-\d{6}-[a-f0-9]{8}", job.get("id", "")):
        raise ValueError("Not a subtitle job created by this script")
    if Path(job["job"]).resolve() != path:
        raise ValueError("Job was moved; retain its original record location")
    expected = path.parent / ".work" / job["id"]
    if Path(job["work"]).absolute() != expected:
        raise ValueError("Unexpected work directory in job")
    no_reparse(expected)
    return job


def lock_path(job):
    return Path(job["job"]).with_suffix(".lock")


def lock_file(f, unlock=False):
    f.seek(0)
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK if unlock else msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(f, fcntl.LOCK_UN if unlock else fcntl.LOCK_EX | fcntl.LOCK_NB)


@contextmanager
def job_lock(job):
    path = lock_path(job)
    with path.open("a+b") as f:
        if path.stat().st_size == 0:
            f.write(b"0")
            f.flush()
        try:
            lock_file(f)
        except OSError as e:
            raise RuntimeError("This job already has an active worker") from e
        try:
            yield
        finally:
            lock_file(f, unlock=True)


def is_active(job):
    path = lock_path(job)
    if not path.exists():
        return False
    with path.open("r+b") as f:
        try:
            lock_file(f)
        except OSError:
            return True
        lock_file(f, unlock=True)
    return False


def summary(job):
    fields = ("id", "state", "stage", "updated", "job", "report", "archive", "cleanup", "error", "workspace", "checklists")
    data = {k: job[k] for k in fields if k in job}
    data["worker_active"] = is_active(job)
    data["worker_pid"] = job.get("worker", {}).get("pid")
    data["videos"] = [{k: item[k] for k in ("video_id", "name", "state", "cues", "asr_progress",
                                          "translation_done", "translation_total", "review_count", "error")
                       if k in item} for item in job["items"]]
    data["duration_hours"] = round(sum(i["duration"] for i in job["items"]) / 3600, 3)
    data["output_directories"] = sorted({str(Path(i["english"]).parent) for i in job["items"]})
    data["skipped_count"] = len(job.get("skipped", []))
    data["skipped_preview"] = [{"name": i["name"], "reason": i["reason"]} for i in job.get("skipped", [])[:12]]
    return data


def existing_subtitles(video, output_directory, tag=""):
    """Match same-basename sidecars in source/output folders, case-insensitively."""
    prefix = (video.stem + tag + ".").casefold()
    suffixes = {".srt", ".ass", ".ssa", ".vtt", ".sub", ".idx"}
    found = {}
    for directory in {video.parent, output_directory}:
        if directory.is_dir():
            for p in directory.iterdir():
                if p.is_file() and p.suffix.casefold() in suffixes and p.name.casefold().startswith(prefix):
                    found[str(p.resolve()).casefold()] = p.resolve()
    return sorted(found.values(), key=lambda p: str(p).casefold())


def english_input(path, duration, short_cues, terms=None):
    cues = [{"start": c["start"], "end": c["end"], "text": flat(" ".join(c["lines"]))}
            for c in parse_srt(path)]
    validate_cues(cues, duration)
    if short_cues:
        cues = (arrange_cues(cues, terms) if terms is not None else
                [part for cue in cues for part in split_cue(cue)])
        validate_cues(cues, duration)
    return cues


def prepare(args):
    config = checked_config(args)
    context_path = getattr(args, "course_context", None)
    if context_path and args.reuse_english:
        raise ValueError("--course-context requires fresh ASR and cannot use --reuse-english")
    extensions = {s.lower() if s.startswith(".") else "." + s.lower()
                  for s in (args.extensions or ".mp4").split(",") if s}
    selected = {}
    roots = []
    for raw in args.input:
        path = Path(raw).absolute()
        if not path.exists():
            raise ValueError(f"Input does not exist: {path}")
        no_reparse(path)
        roots.append(path if path.is_dir() else path.parent)
        files = (path.rglob("*") if args.recursive else path.glob("*")) if path.is_dir() else [path]
        for p in files:
            if p.is_file() and (p.suffix.lower() in extensions or
                                (path.is_file() and args.extensions is None and p.suffix.lower() in MEDIA_SUFFIXES)):
                no_reparse(p)
                selected[str(p.resolve()).casefold()] = p.resolve()
    if not selected:
        raise ValueError("No matching videos selected")
    if context_path and len(selected) != 1:
        raise ValueError("Each course context must target one recording")
    output_tag = args.output_tag or ("courseware" if context_path else "")
    if output_tag and not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", output_tag):
        raise ValueError("output-tag must contain only 1–40 letters, digits, underscores or hyphens")
    tag = "." + output_tag if output_tag else ""
    items = []
    skipped = []
    candidates = []
    outputs = set()
    for p in sorted(selected.values(), key=lambda p: str(p).casefold()):
        directory = Path(args.output_dir).absolute() if args.output_dir else p.parent
        no_reparse(directory)
        tracks = {key: directory / (p.stem + tag + suffix) for key, suffix in SUBTITLE_SUFFIXES.items()}
        en = tracks["english"]
        reuse = args.reuse_english and en.is_file()
        related = existing_subtitles(p, directory, tag)
        # Explicit English reuse permits only that particular English sidecar.
        protected = [q for q in related if not (reuse and q == en.resolve())]
        if protected:
            skipped.append({"video": str(p), "name": p.name, "reason": "existing_subtitle",
                            "subtitles": [str(q) for q in protected]})
            continue
        if any(path.exists() and not (reuse and path == en) for path in tracks.values()):
            raise ValueError(f"Existing non-file output path preserved: {p.name}")
        for output in tracks.values():
            key = str(output).casefold()
            if key in outputs:
                raise ValueError(f"Multiple videos would write the same subtitle: {output}")
            outputs.add(key)
        candidates.append((p, tracks, bool(reuse)))
    if not candidates:
        # No model/API checks, video hashing, worker or temporary directory for a no-op.
        return {"state": "SKIPPED", "reason": "All selected videos already have subtitles",
                "selected_count": len(selected), "skipped_count": len(skipped),
                "skipped_preview": skipped[:12], "omitted": max(0, len(skipped) - 12)}
    workspace = workspace_for(config, [p for p, *_ in candidates], args.subject)
    records = Path(args.records_dir).absolute() if args.records_dir else workspace / "runs"
    if not records.is_relative_to(workspace) or any(records.is_relative_to(p.parent) for p, *_ in candidates):
        raise ValueError("records-dir must be inside the course workspace and outside video directories")
    no_reparse(records)
    check = doctor(config)
    if not check["ok"]:
        raise ValueError("Preflight failed: " + "; ".join(check["errors"]))
    glossary = Path(args.glossary).read_text(encoding="utf-8-sig").strip() if args.glossary else ""
    if len(glossary) > 4000:
        raise ValueError("Use a short glossary (at most 4000 characters)")
    terms = course_terms(glossary)
    model = local_model(config)
    config["ollama_digest"] = model["digest"]
    for index, (p, tracks, reuse) in enumerate(candidates, 1):
        en = tracks["english"]
        duration = probe_video(config, p)
        initial = None
        if reuse:
            initial = english_input(en, duration, short_cues=True, terms=terms)
        items.append({"video_id": f"v{index:04d}", "video": str(p), "name": p.name,
                      "duration": duration, "sha256": sha(p), **{k: str(v) for k, v in tracks.items()},
                      "reuse_english": bool(reuse), "input_english_sha256": sha(en) if reuse else None,
                      "state": "PENDING", "initial_cues": initial, "output_sha256": {}})
        if context_path:
            context = load_context(context_path, p, duration)
            items[-1]["course_context"] = context
            if "compare_draft" in context:
                draft = context["sources"][context["compare_draft"]]["path"]
                items[-1]["comparison_cues"] = english_input(draft, duration, short_cues=False)
    if records.is_dir():
        for previous in records.glob("run-*.json"):
            prior = read_json(previous)
            if prior.get("kind") == KIND and prior.get("state") != "COMPLETE":
                prior_outputs = {str(Path(i[k])).casefold() for i in prior["items"] for k in SUBTITLE_SUFFIXES if k in i}
                if outputs & prior_outputs:
                    raise ValueError(f"An unfinished job targets these outputs; resume it instead: {previous}")
    run_id = "run-" + datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
    records.mkdir(parents=True, exist_ok=True)
    work = records / ".work" / run_id
    work.mkdir(parents=True, exist_ok=False)
    no_reparse(work)
    job = {"kind": KIND, "version": VERSION, "short_cues": True, "speech_aligned": True,
           "id": run_id, "created": now(), "state": "PENDING",
           "workspace": str(workspace),
           "job": str(records / (run_id + ".json")), "work": str(work),
           "report": str(records / (run_id + ".md")), "archive": str(records / (run_id + ".zip")),
           "log": str(records / (run_id + ".log")), "config": config, "glossary": glossary,
           "keep_work": args.keep_work, "items": items, "skipped": skipped,
           "script_sha256": sha(__file__), "cleanup": "pending"}
    atomic_json(work / ".owner.json", {"id": run_id, "kind": KIND, "job": job["job"]})
    for item in items:
        d = work / item["video_id"]
        d.mkdir()
        initial = item.pop("initial_cues")
        comparison = item.pop("comparison_cues", None)
        if comparison:
            atomic_json(d / "comparison-draft.json", comparison)
        if initial:
            atomic_json(d / "english-cues.json", initial)
            item.update(state="ENGLISH_READY", cues=len(initial))
    save(job)
    job["checklists"] = update_checklists(job, parse_srt)
    save(job)
    log(job, f"Prepared {len(items)} video(s), script {VERSION}")
    return job


def item_dir(job, item):
    return Path(job["work"]) / item["video_id"]


def verify_inputs(job):
    for item in job["items"]:
        if sha(item["video"]) != item["sha256"]:
            raise ValueError(f'Source video changed: {item["name"]}')
        if item["reuse_english"] and sha(item["english"]) != item["input_english_sha256"]:
            raise ValueError(f'Reused English subtitles changed: {item["name"]}')
        for label, expected in item["output_sha256"].items():
            pending = item.get("pending_outputs", {}).get(label)
            if not Path(item[label]).is_file() or sha(item[label]) not in {expected, pending}:
                raise ValueError(f'Owned output was removed or edited; preserved: {item[label]}')


def publish(job, item, label, text):
    path = Path(item[label])
    if label == "english" and item["reuse_english"]:
        return
    payload = text.encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    known = item["output_sha256"].get(label)
    pending = item.get("pending_outputs", {}).get(label)
    if path.exists():
        current = sha(path)
        if current not in {known, pending}:
            raise ValueError(f"Existing/user-edited file preserved: {path}")
        if current == digest:
            item["output_sha256"][label] = digest
            item.get("pending_outputs", {}).pop(label, None)
            save(job)
            return
    item.setdefault("pending_outputs", {})[label] = digest
    save(job)  # Crash recovery can identify an already-published exact result.
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + job["id"] + ".tmp")
    if temporary.exists():
        if sha(temporary) != digest:
            raise ValueError(f"Unexpected temporary output preserved: {temporary}")
    else:
        with temporary.open("xb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
    if path.exists():
        if sha(path) not in {known, pending}:
            raise ValueError(f"Output changed while publishing: {path}")
        os.replace(temporary, path)
    else:
        os.link(temporary, path)  # Atomic no-clobber publication on the local filesystem.
        temporary.unlink()
    item["output_sha256"][label] = digest
    item["pending_outputs"].pop(label, None)
    save(job)


def repetition_flags(segments):
    flags = []
    normalized = [re.sub(r"[^a-z0-9]+", "", s["text"].lower()) for s in segments]
    run = 1
    for i in range(1, len(segments)):
        run = run + 1 if normalized[i] and normalized[i] == normalized[i - 1] else 1
        if run == 8:
            flags.append({"kind": "repetition", "start": segments[i - 7]["start"],
                          "end": segments[i]["end"], "text": segments[i]["text"]})
    for s in segments:
        words = re.findall(r"[a-z]+", s["text"].lower())
        if len(words) >= 40 and Counter(words).most_common(1)[0][1] / len(words) >= .75:
            flags.append({"kind": "word_dominance", "start": s["start"], "end": s["end"], "text": s["text"][:300]})
    return flags


def pcm_bounds(signal, rate, start):
    """Remove digital silence at the ends of a proposed alignment; keep 20 ms of padding."""
    import numpy as np
    active = np.flatnonzero(np.abs(signal.astype(np.int32)) > 3)
    if not len(active):
        return None
    pad = round(.02 * rate)
    return (start + max(0, int(active[0]) - pad) / rate,
            start + min(len(signal), int(active[-1]) + 1 + pad) / rate)


def check_window_onset(parts, start, read_pcm):
    """Flag a cue pinned to a decode boundary followed by near-silence."""
    import numpy as np
    if not parts:
        return
    cue = parts[0]
    if cue["start"] > start + .08 or cue["end"] - cue["start"] <= .5:
        return
    head = read_pcm(cue["start"], cue["start"] + .5)
    if len(head) and np.max(np.abs(head.astype(np.int32))) < 327:
        cue.setdefault("timing_review", "分段起点后至少半秒音量很低，请核对首词时间。")


def chunk_cues(segments, offset, limit, short_cues, terms, listen, silent, trim_silence=None):
    sources, cues = [], []
    for segment in segments:
        start = round(max(offset, offset + float(segment["start"])), 3)
        end = round(min(limit, offset + float(segment["end"])), 3)
        text = flat(segment["text"])
        if not text or end <= start:
            continue
        cue = {"start": start, "end": end, "text": text}
        low = (segment.get("avg_logprob", 0) < -.65 or segment.get("no_speech_prob", 0) > .55
               or segment.get("compression_ratio", 0) > 2.4)
        words = segment.get("words", [])
        if terms is None:
            if silent(cue):
                continue
            parts = split_cue(cue, words, offset) if short_cues else [cue]
            for part in parts:
                cues.append({**part, "low_confidence": low})
        else:
            absolute_words = [{**w, "start": offset + w["start"], "end": offset + w["end"]}
                              for w in words if "start" in w and "end" in w]
            sources.append({**cue, "words": absolute_words, "low_confidence": low})
    if terms is not None:
        cues = arrange_cues(sources, terms)
        verify_times(cues, offset, limit, listen, trim_silence)
        cues = [c for c in cues if c.get("timing_review") or not silent(c)]
    return cues


def transcribe(job):
    pending = [i for i in job["items"] if not (item_dir(job, i) / "english-cues.json").exists()]
    if not pending:
        return
    import numpy as np
    import torch
    import whisper
    config = job["config"]
    short_cues = job.get("short_cues", False)
    device = config["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    if not Path(config["model_path"]).is_file():
        raise ValueError("Whisper weights are missing; no download attempted")
    model = whisper.load_model(config["model_path"], device=device)
    try:
        for item in pending:
            vocabulary = [job["glossary"]]
            for span in item.get("course_context", {}).get("spans", []):
                vocabulary.extend(span["terms"])
            terms = course_terms("\n".join(vocabulary)) if job.get("speech_aligned") else None
            directory = item_dir(job, item)
            audio_path = directory / "audio.wav"
            item["state"] = "ASR_RUNNING"
            job["stage"] = "asr"
            save(job)
            if not audio_path.exists():
                temporary = directory / "audio.part.wav"
                if temporary.exists():
                    temporary.unlink()  # Known failed extraction inside this owned job only.
                command([config["ffmpeg"], "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
                         "-i", item["video"], "-map", "0:a:0", "-vn", "-sn", "-dn", "-ac", "1",
                         "-ar", "16000", "-c:a", "pcm_s16le", temporary])
                temporary.rename(audio_path)
            cues, reviews, discarded = [], [], []
            with wave.open(str(audio_path), "rb") as audio:
                rate, total = audio.getframerate(), audio.getnframes()
                if (rate, audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
                    raise ValueError("Invalid extracted PCM audio")
                if abs(total / rate - item["duration"]) > max(5, item["duration"] * .01):
                    raise ValueError("Audio/video duration mismatch; inspect stream timing")
                cursor = chunk = 0
                while cursor < total:
                    boundary, prompt = total, None
                    window_seconds = config["chunk_seconds"]
                    if "course_context" in item:
                        boundary, prompt = context_window(item["course_context"]["spans"], cursor, rate, total)
                        window_seconds = min(window_seconds, 27)
                    stop = min(boundary, cursor + window_seconds * rate)
                    if stop < boundary:
                        lo = max(cursor, stop - 3 * rate)
                        audio.setpos(lo)
                        window = np.frombuffer(audio.readframes(min(6 * rate, boundary - lo)), dtype="<i2").astype(np.float32)
                        width = rate // 4
                        count = len(window) // width
                        stop = lo + int(np.argmin(np.mean(window[:count * width].reshape(count, width) ** 2, axis=1))) * width + width // 2
                    checkpoint = directory / f"asr-part-{chunk:04d}.json"
                    if checkpoint.exists():
                        cached = read_json(checkpoint)
                        if (cached["start_frame"], cached["end_frame"]) != (cursor, stop):
                            raise ValueError("ASR checkpoint boundaries differ")
                        if cached.get("prompt") != prompt:
                            raise ValueError("ASR checkpoint context differs")
                        result = cached["result"]
                    else:
                        audio.setpos(cursor)
                        samples = np.frombuffer(audio.readframes(stop - cursor), dtype="<i2").astype(np.float32) / 32768.0
                        result = model.transcribe(samples, language="en", task="transcribe",
                                                  word_timestamps=short_cues,
                                                  condition_on_previous_text=False, initial_prompt=prompt,
                                                  beam_size=5, best_of=5, temperature=(0.0, .2, .4),
                                                  compression_ratio_threshold=2.4, logprob_threshold=-1.0,
                                                  no_speech_threshold=.6, fp16=device == "cuda", verbose=None)
                        if repetition_flags(result["segments"]):
                            atomic_json(directory / f"asr-first-attempt-{chunk:04d}.json", result)
                            result = model.transcribe(samples, language="en", task="transcribe",
                                                      word_timestamps=short_cues,
                                                      condition_on_previous_text=False, initial_prompt=prompt,
                                                      temperature=0.0, beam_size=5, fp16=device == "cuda", verbose=None)
                        atomic_json(checkpoint, {"start_frame": cursor, "end_frame": stop, "prompt": prompt, "result": result})
                    for flag in repetition_flags(result["segments"]):
                        flag.update(start=flag["start"] + cursor / rate, end=flag["end"] + cursor / rate,
                                    blocking=True, video_id=item["video_id"])
                        reviews.append(flag)

                    def read_pcm(start, end):
                        first = min(total, round(start * rate))
                        audio.setpos(first)
                        return np.frombuffer(audio.readframes(max(1, round(end * rate) - first)), dtype="<i2")

                    def listen(start, end):
                        samples = read_pcm(start, end).astype(np.float32) / 32768.0
                        heard = model.transcribe(samples, language="en", task="transcribe", word_timestamps=True,
                                                 condition_on_previous_text=False, temperature=0.0, beam_size=5,
                                                 fp16=device == "cuda", verbose=None)
                        return [w for seg in heard["segments"] for w in seg.get("words", [])]

                    def silent(part):
                        start, end, text = part["start"], part["end"], part["text"]
                        signal = read_pcm(start, end)
                        peak = float(np.max(np.abs(signal.astype(np.float32)))) / 32768 if len(signal) else 0
                        if peak < .0001:
                            discarded.append({"start": start, "end": end, "text": text, "reason": "digital silence"})
                            return True
                        return False

                    def trim_silence(start, end):
                        return pcm_bounds(read_pcm(start, end), rate, start)

                    parts = chunk_cues(result["segments"], cursor / rate, min(item["duration"], stop / rate),
                                       short_cues, terms, listen, silent, trim_silence)
                    if "course_context" in item:
                        check_window_onset(parts, cursor / rate, read_pcm)
                    for part in parts:
                        cue = {k: part[k] for k in ("start", "end", "text")}
                        cues.append(cue)
                        if part.get("low_confidence"):
                            reviews.append({**cue, "kind": "low_confidence", "cue": len(cues),
                                            "blocking": False, "video_id": item["video_id"]})
                        if part.get("timing_review"):
                            reviews.append({**cue, "kind": "timing", "error": part["timing_review"],
                                            "cue": len(cues), "blocking": False, "video_id": item["video_id"]})
                    cursor = stop
                    chunk += 1
                    item["asr_progress"] = round(cursor / total, 4)
                    save(job)
                    log(job, f'ASR {item["name"]}: {cursor / total:.1%}, {len(cues)} cues')
            validate_cues(cues, item["duration"])
            context = item.get("course_context", {})
            if "compare_draft" in context:
                draft = read_json(directory / "comparison-draft.json")
                reviews.extend(term_differences(cues, draft, context["spans"], item["video_id"]))
            atomic_json(directory / "english-cues.json", cues)
            atomic_json(directory / "asr-review.json", reviews)
            atomic_json(directory / "discarded-silence.json", discarded)
            item.update(state="ENGLISH_READY", cues=len(cues), review_count=len(reviews))
            publish(job, item, "english", render(cues))
            save(job)
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def translation_key(job, english):
    config = job["config"]
    material = [KIND, translation_prompt(job), config["ollama_model"], config["ollama_digest"], job["glossary"], english]
    return hashlib.sha256(json.dumps(material, ensure_ascii=False).encode("utf-8")).hexdigest()


def translate_one(job, english):
    config = job["config"]
    if job.get("short_cues") and re.fullmatch(r"[fF][.,;:?!]?", english):
        return {"chinese": english, "attempts": 0, "prompt_tokens": 0, "generated_tokens": 0}
    system = translation_prompt(job) + (" Terminology: " + job["glossary"] if job["glossary"] else "")
    error = "Unknown translation error"
    for attempt in range(config["translation_attempts"]):
        try:
            response = api(config, "/api/chat", {
                "model": config["ollama_model"], "stream": False, "think": False,
                "keep_alive": config["keep_alive"],
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": english}],
                "format": {"type": "object", "properties": {"zh": {"type": "string"}},
                           "required": ["zh"], "additionalProperties": False},
                "options": {"temperature": 0 if attempt == 0 else .2, "num_ctx": config["num_ctx"],
                            "num_predict": min(1024, max(160, len(english) * 3))}})
            chinese = check_translation(english, json.loads(response["message"]["content"])["zh"],
                                        job.get("short_cues", False))
            return {"chinese": chinese, "attempts": attempt + 1,
                    "prompt_tokens": response.get("prompt_eval_count", 0),
                    "generated_tokens": response.get("eval_count", 0)}
        except (ValueError, KeyError, TypeError, OSError, urllib.error.URLError) as e:
            error = flat(str(e))[:400]
            if attempt + 1 < config["translation_attempts"]:
                time.sleep(.5 * (attempt + 1))
    raise ValueError(error)


def apply_corrections(job, path):
    document = read_json(path)
    items = {i["video_id"]: i for i in job["items"]}
    prepared = []
    for patch in document.get("items", []):
        item = items[patch["video_id"]]
        cues = read_json(item_dir(job, item) / "english-cues.json")
        index = int(patch["cue"]) - 1
        if not 0 <= index < len(cues) or not flat(patch.get("reason", "")):
            raise ValueError("Every correction needs a valid cue and a reason")
        english = flat(patch.get("english", cues[index]["text"]))
        if job.get("short_cues"):
            english = plain_math(english)
            check_english(english)
        if not english:
            raise ValueError("A correction cannot empty an English cue")
        if item["reuse_english"] and english != cues[index]["text"]:
            raise ValueError("User-owned English subtitles cannot be edited; use a new output tag")
        chinese = patch.get("chinese")
        if chinese is not None:
            chinese = check_translation(english, chinese, job.get("short_cues", False))
        prepared.append((item, index, english, chinese, flat(patch["reason"])))
    for item, index, english, chinese, reason in prepared:
        path_cues = item_dir(job, item) / "english-cues.json"
        cues = read_json(path_cues)
        before = cues[index]["text"]
        cues[index]["text"] = english
        overrides = item.setdefault("overrides", {})
        if english != before:
            overrides.pop(str(index + 1), None)
        if chinese is not None:
            overrides[str(index + 1)] = {"english": english, "chinese": chinese}
        atomic_json(path_cues, cues)
        item["state"] = "ENGLISH_READY"
        job.setdefault("corrections", []).append({"video_id": item["video_id"], "cue": index + 1,
                                                  "before": before, "english": english,
                                                  "chinese": chinese, "reason": reason, "time": now()})
        publish(job, item, "english", render(cues))
    save(job)


def collect_reviews(job):
    result = []
    for item in job["items"]:
        directory = item_dir(job, item)
        for name in ("asr-review.json", "translation-review.json"):
            path = directory / name
            if path.is_file():
                for flag in read_json(path):
                    if name == "asr-review.json" and job.get("accepted_asr_review") and flag.get("blocking"):
                        flag = {**flag, "blocking": False, "accepted": True}
                    result.append(flag)
    return result


def translate(job):
    current = local_model(job["config"])
    if current["digest"] != job["config"]["ollama_digest"]:
        raise ValueError("Ollama model changed since this job began; preserve this job and start a new output tag")
    db = sqlite3.connect(Path(job["work"]) / "translations.sqlite3", isolation_level=None)
    db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, en TEXT NOT NULL, zh TEXT NOT NULL)")
    try:
        for item in job["items"]:
            directory = item_dir(job, item)
            cues = read_json(directory / "english-cues.json")
            validate_cues(cues, item["duration"])
            if job.get("short_cues"):
                for cue in cues:
                    check_english(cue["text"])
            publish(job, item, "english", render(cues))
            asr_flags = read_json(directory / "asr-review.json") if (directory / "asr-review.json").exists() else []
            if any(f.get("blocking") for f in asr_flags) and not job.get("accepted_asr_review"):
                item["state"] = "NEEDS_REVIEW"
                item["error"] = "Unresolved ASR repetition; inspect review before accepting"
                save(job)
                continue
            if item["state"] == "COMPLETE":
                continue
            item.pop("error", None)
            item["state"] = "TRANSLATING"
            job["stage"] = "translate"
            unique = list(dict.fromkeys(c["text"] for c in cues))
            translated = {}
            for english in unique:
                row = db.execute("SELECT zh FROM cache WHERE key=?", (translation_key(job, english),)).fetchone()
                if row:
                    translated[english] = check_translation(english, row[0], job.get("short_cues", False))
            # A per-cue manual override can avoid requesting a failing source again.
            needed = {c["text"] for index, c in enumerate(cues, 1)
                      if str(index) not in item.get("overrides", {})}
            pending = [s for s in unique if s in needed and s not in translated]
            item.update(translation_total=len(unique), translation_done=len(translated))
            save(job)
            errors = {}
            with ThreadPoolExecutor(max_workers=job["config"]["translation_workers"]) as pool:
                futures = {pool.submit(translate_one, job, s): s for s in pending}
                for future in as_completed(futures):
                    english = futures[future]
                    try:
                        output = future.result()
                        translated[english] = output["chinese"]
                        db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?)",
                                   (translation_key(job, english), english, output["chinese"]))
                        stats = job.setdefault("local_translation_usage", {"requests": 0, "prompt_tokens": 0, "generated_tokens": 0})
                        stats["requests"] += output["attempts"]
                        for key in ("prompt_tokens", "generated_tokens"):
                            stats[key] += output[key]
                    except Exception as e:
                        errors[english] = flat(str(e))[:400]
                    item["translation_done"] = len(translated)
                    save(job)
            values, reviews = [], []
            for index, c in enumerate(cues, 1):
                override = item.get("overrides", {}).get(str(index))
                if override and override["english"] == c["text"]:
                    chinese = check_translation(c["text"], override["chinese"], job.get("short_cues", False))
                else:
                    chinese = translated.get(c["text"])
                if chinese is None:
                    reviews.append({"kind": "translation", "video_id": item["video_id"], "cue": index,
                                    "start": c["start"], "end": c["end"], "english": c["text"],
                                    "error": errors.get(c["text"], "Missing translation"), "blocking": True})
                values.append(chinese)
            atomic_json(directory / "translation-review.json", reviews)
            item["review_count"] = len(reviews) + len(asr_flags)
            if reviews:
                item["state"] = "NEEDS_REVIEW"
                save(job)
                continue
            pairs = [{"cue": index, "start": c["start"], "end": c["end"], "en": c["text"], "zh": z}
                     for index, (c, z) in enumerate(zip(cues, values), 1)]
            atomic_json(directory / "bilingual-cues.json", pairs)
            publish(job, item, "bilingual", render(cues, values))
            if "chinese" in item:
                publish(job, item, "chinese", render({**p, "text": p["zh"]} for p in pairs))
            item.update(state="COMPLETE", completed=now(), translation_done=len(unique))
            save(job)
            log(job, f'Completed {item["name"]}: {len(cues)} bilingual cues')
    finally:
        db.close()


def audit(job):
    verify_inputs(job)
    total = 0
    files = 0
    for item in job["items"]:
        if item["state"] != "COMPLETE":
            raise ValueError("Cannot finalize an incomplete job")
        # Compare the bilingual file against the formatted projection of a read-only
        # input, or exactly against our own published English file.
        terms = course_terms(job["glossary"]) if job.get("speech_aligned") and item["reuse_english"] else None
        en = english_input(item["english"], item["duration"], item["reuse_english"] and job.get("short_cues"), terms)
        bi = parse_srt(item["bilingual"])
        if "chinese" in item:
            zh = parse_srt(item["chinese"])
            if len(zh) != len(bi) or any(
                    z["start"] != b["start"] or z["end"] != b["end"] or z["lines"] != b["lines"][:1]
                    for z, b in zip(zh, bi)):
                raise ValueError("Final Chinese/bilingual cue correspondence failed")
        cues = read_json(item_dir(job, item) / "english-cues.json")
        pairs = read_json(item_dir(job, item) / "bilingual-cues.json")
        validate_cues(cues, item["duration"])
        if not len(en) == len(bi) == len(cues) == len(pairs) == item["cues"]:
            raise ValueError("Final caption counts differ")
        for a, b, c, pair in zip(en, bi, cues, pairs):
            if ((a["start"], a["end"]) != (b["start"], b["end"])
                    or (a["start"], a["end"]) != (round(c["start"], 3), round(c["end"], 3))
                    or a["text"] != pair["en"] or c["text"] != pair["en"]
                    or b["lines"] != [pair["zh"], pair["en"]]):
                raise ValueError("Final English/bilingual cue correspondence failed")
            if job.get("short_cues"):
                check_english(pair["en"])
            if check_translation(pair["en"], pair["zh"], job.get("short_cues", False)) != pair["zh"]:
                raise ValueError("Final Chinese cue is not plain subtitle text")
        total += len(cues)
        files += sum(key in item for key in SUBTITLE_SUFFIXES)
    result = {"status": "PASS", "checked": now(), "videos": len(job["items"]),
              "files": files, "cues": total,
              "note": "Structural/hash checks; not full human transcription or semantic verification"}
    atomic_json(Path(job["work"]) / "audit.json", result)
    job["audit"] = result
    save(job)
    return result


def write_report(job):
    job["checklists"] = update_checklists(job, parse_srt)
    lines = ["# 本地字幕处理记录", "", f'任务：`{job["id"]}`',
             f'状态：**{job["state"]}**；更新：{now()}', "",
             f'Whisper：`{job["config"]["model_path"]}`；Ollama：`{job["config"]["ollama_model"]}`。',
             "英文使用本机 Whisper，中文使用本机 Ollama；源视频保持原样。", "",
             "| 视频 | 时长（分钟） | 状态 | 条数 | 字幕文件 |",
             "| --- | --- | --- | --- | --- |"]
    for item in job["items"]:
        links = " · ".join(f"[{label}](<{Path(item[key]).as_posix()}>)"
                           for key, label in (("chinese", "中文"), ("english", "英文"), ("bilingual", "中英双语"))
                           if key in item)
        name = item["name"].replace("|", "\\|")
        lines.append(f'| {name} | {item["duration"] / 60:.1f} | {item["state"]} | {item.get("cues", "—")} | {links} |')
    if job.get("skipped"):
        lines += ["", f'已有字幕，跳过 {len(job["skipped"])} 个视频（只检查文件名，未评判旧字幕质量）：', ""]
        for skipped in job["skipped"]:
            names = ", ".join(Path(p).name for p in skipped["subtitles"])
            lines.append(f'- {skipped["name"]}：{names}')
    lines += ["", "自动检查包括字幕编号、时间范围、中英对应、数字、输出与源视频 SHA-256；不代表逐句人工听写。",
              "公式、专有名词、英文拼写的数字及听辨不清内容仍需结合课件复核。", "",
              f'复核提示：{len(job.get("reviews", []))} 条；阻断项：{sum(bool(r.get("blocking")) for r in job.get("reviews", []))} 条。',
              f'临时文件清理：`{job.get("cleanup", "pending")}`。',
              f'任务记录：`{job["job"]}`', f'日志：`{job["log"]}`']
    if job.get("archive_sha256"):
        lines += [f'核对归档：[{Path(job["archive"]).name}](<{Path(job["archive"]).name}>)',
                  f'归档 SHA-256：`{job["archive_sha256"]}`']
    if job.get("error"):
        lines += ["", "错误：" + job["error"]]
    path = Path(job["report"])
    text = "\n".join(lines) + "\n"
    known = job.get("report_sha256")
    if path.exists() and sha(path) != known:
        raise ValueError("User-edited task report preserved")
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)
    job["report_sha256"] = sha(path)
    save(job)


def archive_evidence(job):
    work = Path(job["work"])
    path = Path(job["archive"])
    files = [(Path(job["job"]), "job.json"), (work / "audit.json", "audit.json")]
    files += [(p, p.relative_to(work).as_posix()) for p in sorted(work.rglob("*.json"))
              if p.name not in {"audit.json", ".owner.json"}]
    def check(z):
        if z.testzip() is not None or set(z.namelist()) != {name for _, name in files}:
            raise ValueError("Archive CRC or inventory failed")
        for p, name in files:
            # job.json changes after archive creation; validate its original job identity separately.
            if name == "job.json":
                if json.loads(z.read(name))["id"] != job["id"]:
                    raise ValueError("Archive job identity mismatch")
            elif hashlib.sha256(z.read(name)).hexdigest() != sha(p):
                raise ValueError("Archive content checksum failed")
    if path.exists():
        with zipfile.ZipFile(path) as z:
            check(z)
    else:
        temporary = path.with_name(path.name + ".tmp")
        if temporary.exists():
            # A valid completed temporary archive may be left after interruption.
            with zipfile.ZipFile(temporary) as z:
                check(z)
        else:
            with zipfile.ZipFile(temporary, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
                for p, name in files:
                    z.write(p, name)
            with zipfile.ZipFile(temporary) as z:
                check(z)
        os.link(temporary, path)
        temporary.unlink()
    job["archive_sha256"] = sha(path)
    save(job)


def cleanup(job):
    if job["keep_work"]:
        job["cleanup"] = "kept-by-request"
        save(job)
        return
    if job.get("audit", {}).get("status") != "PASS" or sha(job["archive"]) != job.get("archive_sha256"):
        raise ValueError("Cannot clean up without verified outputs and archive")
    verify_inputs(job)
    work = Path(job["work"])
    expected = Path(job["job"]).parent / ".work" / job["id"]
    if work.absolute() != expected.absolute():
        raise ValueError("Cleanup target is not the exact job directory")
    no_reparse(work)
    owner = read_json(work / ".owner.json")
    if owner != {"id": job["id"], "kind": KIND, "job": job["job"]}:
        raise ValueError("Work directory ownership check failed")
    for p in work.rglob("*"):
        no_reparse(p)
    shutil.rmtree(work)
    # Only remove the empty work container; never remove other jobs or final records.
    try:
        work.parent.rmdir()
    except OSError:
        pass
    verify_inputs(job)
    job["cleanup"] = "done"
    save(job)


def work_job(path, patch=None, accept_asr=False):
    job = load_job(path)
    with job_lock(job):
        job = load_job(path)
        if job["state"] == "COMPLETE" and job.get("cleanup") in {"done", "kept-by-request"}:
            if patch or accept_asr:
                raise ValueError("Completed jobs are immutable; use a different output tag")
            return job
        if not Path(job["work"]).is_dir():
            raise ValueError("Incomplete job has lost its checkpoints")
        job.update(state="RUNNING", worker={"pid": os.getpid(), "started": now()})
        job.pop("error", None)
        save(job)
        try:
            verify_inputs(job)
            if accept_asr:
                job["accepted_asr_review"] = {"time": now(), "explicit": True}
            transcribe(job)
            if patch:
                apply_corrections(job, patch)
            translate(job)
            job["reviews"] = collect_reviews(job)
            if not all(i["state"] == "COMPLETE" for i in job["items"]):
                job.update(state="NEEDS_REVIEW", stage="review", cleanup="retained-for-resume")
                save(job)
                write_report(job)
                return job
            job["stage"] = "audit"
            save(job)
            audit(job)
            job.update(state="FINALIZING", stage="archive")
            save(job)
            archive_evidence(job)
            job.update(state="COMPLETE", stage="done", completed=now())
            save(job)
            cleanup(job)
            write_report(job)
            log(job, f'PASS: {job["audit"]["cues"]} cues; cleanup={job["cleanup"]}')
        except Exception as e:
            job.update(state="FAILED", error=flat(str(e))[:600], cleanup="retained-for-resume")
            save(job)
            with Path(job["log"]).open("a", encoding="utf-8") as f:
                traceback.print_exc(file=f)
            try:
                write_report(job)
            except Exception:
                pass
            raise
    return job


def launch(job, patch=None, accept_asr=False):
    if is_active(job):
        raise ValueError("Worker is already running; use status instead")
    args = [job["config"]["python"], str(Path(__file__).resolve()), "_worker", "--job", job["job"]]
    if patch:
        args += ["--patch", str(Path(patch).resolve())]
    if accept_asr:
        args += ["--accept-asr-review"]
    with Path(job["log"]).open("a", encoding="utf-8") as logfile:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=logfile, stderr=logfile,
                                   close_fds=True, creationflags=flags, start_new_session=os.name != "nt")
    return {"job": job["job"], "pid": process.pid, "state": "STARTED", "log": job["log"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("doctor", help="Read-only dependency and local model checks")
    for name in ("run", "start"):
        p = sub.add_parser(name, help="Create a new foreground/background job")
        p.add_argument("--input", action="append", required=True)
        p.add_argument("--recursive", action="store_true")
        p.add_argument("--extensions", help="Directory filter (default .mp4); explicit media files may also be audio")
        p.add_argument("--course-context", metavar="PLAN.json",
                       help="Opt in to full-recording ASR with time-local terms; default output tag: courseware")
        p.add_argument("--output-dir")
        p.add_argument("--output-tag", default="")
        p.add_argument("--records-dir")
        p.add_argument("--subject", help="Course folder name; inferred from ancestor course code when omitted")
        p.add_argument("--reuse-english", action="store_true")
        p.add_argument("--glossary")
        p.add_argument("--ollama-model")
        p.add_argument("--device", choices=("auto", "cuda", "cpu"))
        p.add_argument("--chunk-seconds", type=int)
        p.add_argument("--workers", type=int)
        p.add_argument("--keep-work", action="store_true")
    for name in ("status", "review", "resume", "_worker", "refresh-checklist"):
        p = sub.add_parser(name)
        p.add_argument("--job", required=True)
        if name == "review":
            p.add_argument("--limit", type=int, default=12)
            p.add_argument("--offset", type=int, default=0)
        if name in {"resume", "_worker"}:
            p.add_argument("--patch")
            p.add_argument("--accept-asr-review", action="store_true")
        if name == "resume":
            p.add_argument("--foreground", action="store_true")
    args = parser.parse_args()
    try:
        if args.action == "doctor":
            result = doctor(checked_config())
            emit(result)
            return 0 if result["ok"] else 2
        if args.action in {"start", "run"}:
            job = prepare(args)
            if job["state"] == "SKIPPED":
                emit(job)
                return 0
            if args.action == "start":
                emit(launch(job))
                return 0
            result = work_job(job["job"])
        else:
            job = load_job(args.job)
            if args.action == "refresh-checklist":
                if is_active(job):
                    raise ValueError("Worker is running; wait before refreshing the checklist")
                job["checklists"] = update_checklists(job, parse_srt)
                save(job)
                emit({"checklists": job["checklists"], "state": job["state"]})
                return 0
            if args.action == "status":
                emit(summary(job))
                return 0
            if args.action == "review":
                reviews = collect_reviews(job) if Path(job["work"]).exists() else job.get("reviews", [])
                offset, limit = max(0, args.offset), min(50, max(1, args.limit))
                emit({"job": job["job"], "state": job["state"], "total": len(reviews), "offset": offset,
                      "reviews": reviews[offset:offset + limit]})
                return 0
            if args.action == "resume" and not args.foreground:
                emit(launch(job, args.patch, args.accept_asr_review))
                return 0
            result = work_job(args.job, args.patch, args.accept_asr_review)
        emit(summary(result))
        return 0 if result["state"] == "COMPLETE" else 3
    except Exception as e:
        emit({"error": flat(str(e))[:1200], "action": args.action})
        return 2


if __name__ == "__main__":
    sys.exit(main())
