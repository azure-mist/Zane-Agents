"""One incremental Obsidian checklist per directory; metadata stays in the course workspace."""
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import zipfile

CHECKLIST = "字幕复核清单.md"
BEGIN = "<!-- local-bilingual-subtitles:begin -->"
END = "<!-- local-bilingual-subtitles:end -->"


def workspace_for(config, videos, subject=None):
    if not subject:
        subjects = set()
        for video in videos:
            match = next((p.name for p in Path(video).parents if re.fullmatch(r"[A-Za-z]{2,8}[- ]?\d{3,5}[A-Za-z]?", p.name)), None)
            if not match:
                raise ValueError("Cannot infer course; supply --subject (for example AMA528)")
            subjects.add(match.upper())
        if len(subjects) != 1:
            raise ValueError("Inputs span multiple courses; start one job per course")
        subject = subjects.pop()
    if not re.fullmatch(r"[^<>:\"/\\|?*\x00-\x1f]{1,100}", subject) or subject.strip(" .") != subject or subject in {".", ".."}:
        raise ValueError("subject must be a single safe folder name")
    return Path(config.get("workspace_root", r"D:\AI\Workspaces\local-bilingual-subtitles")).resolve() / subject


def atomic_text(path, text):
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()


@contextmanager
def index_lock(path):
    with path.open("a+b") as f:
        if path.stat().st_size == 0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            f.seek(0)
            if os.name == "nt":
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f, fcntl.LOCK_UN)


def media_target(video):
    video = Path(video).resolve()
    vault = next((p for p in video.parents if (p / ".obsidian").is_dir()), None)
    return video.relative_to(vault).as_posix() if vault else video.name


def clock(value):
    s, ms = divmod(round(value * 1000), 1000)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def snapshot(job, item, parse_srt):
    work = Path(job["work"]) / item["video_id"]
    pairs = []
    if (work / "bilingual-cues.json").is_file():
        pairs = json.loads((work / "bilingual-cues.json").read_text(encoding="utf-8"))
    elif Path(job["archive"]).is_file():
        with zipfile.ZipFile(job["archive"]) as z:
            name = item["video_id"] + "/bilingual-cues.json"
            if name in z.namelist():
                pairs = json.loads(z.read(name))
    by_cue = {p["cue"]: p for p in pairs}
    english = parse_srt(item["english"]) if not pairs and Path(item["english"]).is_file() else []
    rows = []
    for flag in job.get("reviews", []):
        if flag.get("video_id") != item["video_id"]:
            continue
        row = dict(flag)
        pair = by_cue.get(flag.get("cue"), {})
        row["en"] = pair.get("en", flag.get("english", flag.get("text", "")))
        row["zh"] = pair.get("zh", "")
        if not row["en"] and 0 < flag.get("cue", 0) <= len(english):
            row["en"] = " ".join(english[flag["cue"] - 1]["lines"])
        identity = [item["video"], flag.get("kind"), flag.get("start"), flag.get("end"),
                    flag.get("cue"), row["en"], row["zh"]]
        if "course_context" in item:
            identity.append(item["english"])
        row["key"] = hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest()[:20]
        rows.append(row)
    return {"video": item["video"], "name": item["name"], "state": item["state"], "job": job["job"],
            "order": [job.get("created", ""), job["id"]], "rows": rows}


def render(index, checked):
    lines = [BEGIN, "## 工作区与核对方式", "", f'[科目工作区](<{Path(index["workspace"]).as_uri()}>)', "",
             "任务记录、日志、缓存和归档保存在工作区；本目录只新增 SRT 和这一份清单。",
             "点击时间引用可用 Media Extended 播放对应的音频或视频片段。低置信度不等于确认有错；自动检查也不等于逐句人工校对。",
             "核对后可勾选；重复更新保留相同条目的勾选和自动区域外的手写备注。", ""]
    for entry in sorted(index["videos"].values(), key=lambda v: v["video"].casefold()):
        lines += ["## " + entry["name"], "", f'状态：`{entry["state"]}` · [任务记录](<{Path(entry["job"]).as_uri()}>)', ""]
        if not entry["rows"]:
            lines += ["暂无自动标记的复核片段。", ""]
        for row in entry["rows"]:
            start, end = row.get("start"), row.get("end")
            reference = "时间信息缺失，请查看任务记录"
            if (isinstance(start, (int, float)) and isinstance(end, (int, float))
                    and math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
                a, b = (f"{v:.3f}".rstrip("0").rstrip(".") for v in (start, end))
                reference = f'[[{media_target(entry["video"])}#t={a},{b}|{clock(start)}–{clock(end)}]]'
            mark = "x" if row["key"] in checked else " "
            label = "需修复" if row.get("blocking") else "低置信度"
            if row.get("kind") == "timing":
                label = "时间轴待核对"
            if row.get("kind") == "course_terms":
                label = "新旧字幕术语差异"
            lines += [f'- [{mark}] {reference} · 字幕 {row.get("cue", "—")} · {label} <!-- review:{row["key"]} -->',
                      "  - 英文：" + " ".join(row["en"].split()),
                      "  - 中文：" + (" ".join(row["zh"].split()) or "尚未生成，可续跑后更新")]
            if row.get("error"):
                lines.append("  - 检查信息：" + " ".join(row["error"].split()))
            lines.append("")
    return "\n".join(lines + [END])


def update_checklists(job, parse_srt):
    workspace = (Path(job["workspace"]).resolve() if job.get("workspace") else
                 workspace_for(job["config"], [i["video"] for i in job["items"]]))
    indexes = workspace / "reviews"
    indexes.mkdir(parents=True, exist_ok=True)
    paths = []
    for directory in sorted({Path(i["video"]).parent.resolve() for i in job["items"]}):
        key = hashlib.sha256(str(directory).casefold().encode()).hexdigest()[:20]
        path = directory / CHECKLIST
        index_path = indexes / (key + ".json")
        with index_lock(indexes / (key + ".lock")):
            index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {
                "directory": str(directory), "workspace": str(workspace), "videos": {}}
            if Path(index["directory"]).resolve() != directory:
                raise ValueError("Checklist index directory mismatch")
            old = path.read_text(encoding="utf-8") if path.exists() else "# 字幕复核清单\n\n"
            if old.count(BEGIN) != old.count(END) or old.count(BEGIN) > 1:
                raise ValueError("Checklist markers were edited; preserve document and repair markers")
            checked = set(re.findall(r"(?m)^- \[[xX]\].*?<!-- review:([a-f0-9]+) -->", old))
            for item in job["items"]:
                if Path(item["video"]).parent.resolve() != directory:
                    continue
                record = snapshot(job, item, parse_srt)
                video_key = str(Path(item["video"]).resolve()).casefold()
                if "course_context" in item:
                    video_key += "|" + str(Path(item["english"]).resolve()).casefold()
                    record["name"] += " · " + Path(item["english"]).name
                previous = index["videos"].get(video_key)
                if not previous or record["order"] >= previous["order"]:
                    index["videos"][video_key] = record
            block = render(index, checked)
            if BEGIN in old:
                before, rest = old.split(BEGIN)
                _, after = rest.split(END)
                text = before + block + after
            else:
                text = old.rstrip() + "\n\n" + block + "\n\n## 手写备注\n\n"
            atomic_text(index_path, json.dumps(index, ensure_ascii=False, indent=2) + "\n")
            if text != old:
                atomic_text(path, text)
        paths.append(str(path))
    return paths
