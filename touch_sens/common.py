from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Optional

from .models import FileMeta


def log_line(log_fp: Optional[Path], line: str, log_cb: Optional[Callable[[str], None]] = None):
    print(line)
    if log_fp is not None:
        with log_fp.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    if log_cb is not None:
        log_cb(line)


def safe_filename(name: str) -> str:
    bad = '<>:"/\\|?*'
    cleaned = "".join("_" if c in bad else c for c in name)
    return cleaned.strip()


def safe_ascii_title(name: str) -> str:
    return "".join(c if 32 <= ord(c) < 127 else "_" for c in name)


def material_option_from_stem(stem: str) -> str:
    tokens = stem.split("_")
    if len(tokens) < 2:
        return ""
    return "_".join(tokens[1:])


def to_float_size(val) -> float:
    try:
        return float(str(val).strip())
    except Exception:
        return float("nan")


def group_sort_key(group_key: str) -> tuple:
    parts = str(group_key).split("|")
    material = parts[0] if len(parts) > 0 else ""
    size = parts[1] if len(parts) > 1 else ""
    pad = parts[2] if len(parts) > 2 else ""

    is_human = 1 if material.lower().startswith("hu") else 0

    size_s = str(size).strip()
    m = re.search(r"\d+(?:\.\d+)?", size_s)
    if m:
        size_num = float(m.group(0))
        size_is_text = 0
    else:
        size_num = float("inf")
        size_is_text = 1

    pad_is_na = 0 if str(pad) == "Na" else 1

    return (is_human, size_is_text, size_num, material, pad_is_na, str(pad), size_s)


def data_root_tag(path: Path) -> str:
    base = safe_filename(path.name)
    return base if base else "data"


def parse_filename(
    path: Path,
    log_fp: Optional[Path],
    log_cb: Optional[Callable[[str], None]] = None,
) -> Optional[FileMeta]:
    name = path.name
    stem = path.stem
    tokens = stem.split("_")
    if len(tokens) != 4:
        log_line(log_fp, f"[INVALID_NAME] {name}", log_cb)
        return None
    serial, material, size, pad = tokens
    return FileMeta(serial=serial, material=material, size=size, pad=pad)


def extract_replicate_id(stem: str) -> tuple[str, str]:
    s = stem
    m = re.search(r"(.*?)(?:[_-](?:r)?(\d{1,2})|\((\d{1,2})\))$", s, flags=re.IGNORECASE)
    if not m:
        return stem, ""
    base = (m.group(1) or stem).strip()
    rep = m.group(2) or m.group(3) or ""
    return base, rep


def build_sample_id(meta: FileMeta, group_fields: list[str], base_stem: str) -> str:
    parts = [f"serial={meta.serial}"]
    for f in group_fields:
        if f == "serial":
            continue
        if f == "material":
            parts.append(f"material={meta.material}")
        elif f == "size":
            parts.append(f"size={meta.size}")
        elif f == "pad":
            parts.append(f"pad={meta.pad}")
    return "|".join(parts)
