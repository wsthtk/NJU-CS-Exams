#!/usr/bin/env python3
"""Two-layer incremental deduplication index for NJU-CS-Exams.

Layer 1: File-level SHA256 exact matching.
Layer 2: Per-page PDF perceptual image hash (64-bit dHash) + normalized text hash.

Cache is stored locally in `.dedup_cache.json` (gitignored) and updated incrementally
using (size, mtime_ns) so unchanged files are never re-read or re-rendered.

PDF page extraction runs inside an isolated worker subprocess with live memory
(512 MB cap) and per-file timeout (8s) guards so pathological PDFs cannot freeze
the machine or exhaust system RAM.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

try:
    import pymupdf

    try:
        pymupdf.TOOLS.mupdf_display_errors(False)
    except Exception:
        pass
except ImportError:
    pymupdf = None  # type: ignore

try:
    from PIL import Image, ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = True
except ImportError:
    Image = None  # type: ignore

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_PATH = REPO_ROOT / ".dedup_cache.json"
SKIP_DIRS = {".git", "__pycache__"}
SKIP_FILES = {".dedup_cache.json", ".DS_Store", "Thumbs.db", "desktop.ini"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

DEFAULT_MAX_MEM_MB = 512.0
DEFAULT_PDF_TIMEOUT_S = 8.0


def get_pid_mem_mb(pid: int) -> float:
    """Return process working set / private memory in MB (0.0 if unavailable)."""
    if sys.platform == "win32":
        try:
            from ctypes import wintypes

            class _PMC_EX(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            h = k32.OpenProcess(0x1000 | 0x0010, False, pid)
            if not h:
                return 0.0
            try:
                pmc = _PMC_EX()
                pmc.cb = ctypes.sizeof(pmc)
                if psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                    return max(pmc.WorkingSetSize, pmc.PrivateUsage) / (1024 * 1024)
            finally:
                k32.CloseHandle(h)
        except Exception:
            return 0.0
    else:
        try:
            with open(f"/proc/{pid}/statm", "r", encoding="utf-8") as f:
                rss_pages = int(f.read().split()[1])
            return rss_pages * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)
        except Exception:
            return 0.0
    return 0.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash_gray_image(img: "Image.Image") -> str:
    """Compute 64-bit difference hash (16 hex chars); returns '' if nearly blank."""
    small = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    pixels = small.tobytes()
    if max(pixels) - min(pixels) < 12:
        return ""
    bits = 0
    for y in range(8):
        row = y * 9
        for x in range(8):
            if pixels[row + x] > pixels[row + x + 1]:
                bits = (bits << 1) | 1
            else:
                bits <<= 1
    return f"{bits:016x}"


def norm_text_hash(text: str) -> str:
    cleaned = re.sub(r"\s+", "", text)
    if len(cleaned) < 30:
        return ""
    return hashlib.blake2b(cleaned.encode("utf-8"), digest_size=8).hexdigest()


def extract_pdf_pages_direct(path: Path) -> list[list[str]]:
    if pymupdf is None or Image is None:
        return []
    pages: list[list[str]] = []
    try:
        doc = pymupdf.open(str(path))
    except Exception:
        return []
    try:
        for page in doc:
            try:
                thash = norm_text_hash(page.get_text())
                max_dim = max(page.rect.width, page.rect.height, 1.0)
                scale = min(0.5, 36.0 / max_dim)
                pix = page.get_pixmap(
                    matrix=pymupdf.Matrix(scale, scale),
                    colorspace=pymupdf.csGRAY,
                    alpha=False,
                )
                img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
                dhash = dhash_gray_image(img)
                pages.append([dhash, thash])
            except Exception:
                pages.append(["", ""])
    finally:
        doc.close()
        try:
            pymupdf.TOOLS.store_shrink(100)
        except Exception:
            pass
    return pages


class PdfWorker:
    """Persistent isolated subprocess for PDF page extraction with memory/timeout caps."""

    def __init__(
        self,
        max_mem_mb: float = DEFAULT_MAX_MEM_MB,
        timeout_s: float = DEFAULT_PDF_TIMEOUT_S,
    ) -> None:
        self.max_mem_mb = max_mem_mb
        self.timeout_s = timeout_s
        self._proc: subprocess.Popen[str] | None = None
        self._q: queue.Queue[str | None] | None = None

    def __enter__(self) -> "PdfWorker":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _start(self) -> None:
        self.close()
        self._proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        q: queue.Queue[str | None] = queue.Queue()
        self._q = q
        stdout = self._proc.stdout

        def _reader() -> None:
            try:
                assert stdout is not None
                for line in stdout:
                    q.put(line)
            finally:
                q.put(None)

        threading.Thread(target=_reader, daemon=True).start()

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.kill()
                    self._proc.wait(timeout=2)
            except Exception:
                pass
            for pipe in (self._proc.stdin, self._proc.stdout):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
            self._proc = None
            self._q = None

    def extract(self, path: Path) -> list[list[str]]:
        if pymupdf is None or Image is None:
            return []
        if self._proc is None or self._proc.poll() is not None:
            self._start()
        assert self._proc is not None and self._proc.stdin is not None and self._q is not None

        try:
            self._proc.stdin.write(json.dumps({"path": str(path)}, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
        except Exception:
            self.close()
            return []

        t0 = time.monotonic()
        while True:
            try:
                line = self._q.get(timeout=0.2)
            except queue.Empty:
                if self._proc.poll() is not None:
                    self.close()
                    return []
                mem_mb = get_pid_mem_mb(self._proc.pid)
                elapsed = time.monotonic() - t0
                if mem_mb > self.max_mem_mb:
                    self.close()
                    print(
                        f"[WARN] Skipped PDF page fingerprint (memory {mem_mb:.0f}MB > {self.max_mem_mb:.0f}MB limit, SHA256 only): {path}",
                        file=sys.stderr,
                    )
                    return []
                if elapsed > self.timeout_s:
                    self.close()
                    print(
                        f"[WARN] Skipped PDF page fingerprint (timeout > {self.timeout_s:.0f}s, SHA256 only): {path}",
                        file=sys.stderr,
                    )
                    return []
                continue

            if line is None:
                self.close()
                return []
            try:
                res = json.loads(line)
            except Exception:
                self.close()
                return []
            if res.get("mem_mb", 0.0) > self.max_mem_mb * 0.65:
                # Recycle worker proactively to keep MuPDF heap small
                self.close()
            return res.get("pages", [])


def run_worker_loop() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            pages = extract_pdf_pages_direct(Path(req["path"]))
            mem_mb = get_pid_mem_mb(os.getpid())
            sys.stdout.write(json.dumps({"pages": pages, "mem_mb": round(mem_mb, 1)}) + "\n")
        except Exception:
            sys.stdout.write(json.dumps({"pages": [], "mem_mb": 0.0}) + "\n")
        sys.stdout.flush()
    return 0


def extract_image_dhash(path: Path) -> str:
    if Image is None:
        return ""
    try:
        with Image.open(path) as img:
            return dhash_gray_image(img)
    except Exception:
        return ""


def hamming_hex(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def iter_repo_files(include_trash: bool = True) -> list[Path]:
    out: list[Path] = []
    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = [
            d
            for d in dirs
            if d not in SKIP_DIRS and (include_trash or d != "_待删回收站")
        ]
        for fn in files:
            if fn in SKIP_FILES or fn.startswith("~$"):
                continue
            out.append(Path(root) / fn)
    return out


def load_cache() -> dict[str, Any]:
    if CACHE_PATH.exists():
        with CACHE_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict) and data.get("version") == 1:
                return data
    return {"version": 1, "files": {}}


def save_cache(data: dict[str, Any]) -> None:
    tmp = CACHE_PATH.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    tmp.replace(CACHE_PATH)


def build_entry(path: Path, stat: os.stat_result, worker: PdfWorker) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": sha256_file(path),
    }
    ext = path.suffix.lower()
    if ext == ".pdf":
        entry["pages"] = worker.extract(path)
    elif ext in IMAGE_EXTS:
        entry["dhash"] = extract_image_dhash(path)
    return entry


def update_index(
    include_trash: bool = True,
    quiet: bool = False,
    max_mem_mb: float = DEFAULT_MAX_MEM_MB,
    timeout_s: float = DEFAULT_PDF_TIMEOUT_S,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cache = load_cache()
    old_files: dict[str, Any] = cache.get("files", {})
    new_files: dict[str, Any] = {}

    reused = 0
    computed = 0
    errors = 0

    with PdfWorker(max_mem_mb=max_mem_mb, timeout_s=timeout_s) as worker:
        for p in iter_repo_files(include_trash=include_trash):
            rel = p.relative_to(REPO_ROOT).as_posix()
            st = p.stat()
            prev = old_files.get(rel)
            if (
                prev
                and prev.get("size") == st.st_size
                and prev.get("mtime_ns") == st.st_mtime_ns
                and "sha256" in prev
            ):
                new_files[rel] = prev
                reused += 1
            else:
                try:
                    new_files[rel] = build_entry(p, st, worker)
                    computed += 1
                except Exception as exc:
                    errors += 1
                    print(f"[WARN] Failed to index {rel}: {exc}", file=sys.stderr)

    removed = len(set(old_files) - set(new_files))
    changed = computed > 0 or removed > 0 or not CACHE_PATH.exists()
    data = {"version": 1, "files": new_files}
    if changed:
        save_cache(data)

    elapsed = time.perf_counter() - t0
    if not quiet:
        sz_kb = CACHE_PATH.stat().st_size / 1024 if CACHE_PATH.exists() else 0.0
        pages = sum(len(v.get("pages", [])) for v in new_files.values())
        print(
            f"Index ready in {elapsed:.2f}s | files={len(new_files)} "
            f"(reused={reused}, updated={computed}, removed={removed}, errors={errors}) | "
            f"pdf_pages={pages} | cache={sz_kb:.1f} KB"
        )
    return data


def format_page_ranges(indices: list[int]) -> str:
    if not indices:
        return ""
    s = sorted(set(indices))
    ranges: list[str] = []
    start = prev = s[0]
    for x in s[1:]:
        if x == prev + 1:
            prev = x
        else:
            ranges.append(f"p{start}" if start == prev else f"p{start}-{prev}")
            start = prev = x
    ranges.append(f"p{start}" if start == prev else f"p{start}-{prev}")
    return ",".join(ranges)


def pages_match(
    cdh: str, cth: str, rdh: str, rth: str, dhash_threshold: int
) -> bool:
    if cth and rth:
        return cth == rth
    if cdh and rdh:
        return hamming_hex(cdh, rdh) <= dhash_threshold
    return False


def check_targets(
    targets: list[str],
    course_filter: str | None = None,
    dhash_threshold: int = 1,
    include_trash: bool = True,
    max_mem_mb: float = DEFAULT_MAX_MEM_MB,
    timeout_s: float = DEFAULT_PDF_TIMEOUT_S,
) -> int:
    data = update_index(
        include_trash=include_trash,
        quiet=False,
        max_mem_mb=max_mem_mb,
        timeout_s=timeout_s,
    )
    repo_files: dict[str, Any] = data["files"]

    by_sha: dict[str, list[str]] = {}
    pdf_entries: list[tuple[str, list[list[str]]]] = []
    img_entries: list[tuple[str, str]] = []

    for rel, info in repo_files.items():
        by_sha.setdefault(info["sha256"], []).append(rel)
        if course_filter and not rel.startswith(course_filter.rstrip("/") + "/"):
            continue
        if "pages" in info and info["pages"]:
            pdf_entries.append((rel, info["pages"]))
        if info.get("dhash"):
            img_entries.append((rel, info["dhash"]))

    cand_paths: list[Path] = []
    for raw in targets:
        p = Path(raw)
        if p.is_dir():
            for r, _, fs in os.walk(p):
                for fn in sorted(fs):
                    if fn not in SKIP_FILES and not fn.startswith("~$"):
                        cand_paths.append(Path(r) / fn)
        elif p.is_file():
            cand_paths.append(p)
        else:
            print(f"[WARN] Path not found: {raw}", file=sys.stderr)

    seen_batch: dict[str, str] = {}
    with PdfWorker(max_mem_mb=max_mem_mb, timeout_s=timeout_s) as worker:
        for cp in cand_paths:
            sha = sha256_file(cp)
            batch_hit = seen_batch.get(sha)
            if not batch_hit:
                seen_batch[sha] = str(cp)

            repo_hits = by_sha.get(sha, [])
            if repo_hits:
                print(f"[EXACT SHA256] {cp}")
                for hit in repo_hits:
                    print(f"    == {hit}")
                continue
            if batch_hit:
                print(f"[BATCH DUP] {cp} == {batch_hit}")
                continue

            ext = cp.suffix.lower()
            if ext == ".pdf" and pymupdf is not None and Image is not None:
                cand_pages = worker.extract(cp)
                if not cand_pages:
                    print(f"[SHA256 ONLY] {cp} (no page fingerprints)")
                    continue
                matches: list[tuple[int, str, list[int], list[int]]] = []
                for rel, rpages in pdf_entries:
                    cand_hit_idx: list[int] = []
                    repo_hit_idx: list[int] = []
                    used_repo: set[int] = set()
                    for ci, (cdh, cth) in enumerate(cand_pages, start=1):
                        best_ri = None
                        best_score = (999, 999)
                        for ri, (rdh, rth) in enumerate(rpages, start=1):
                            if ri in used_repo:
                                continue
                            if not pages_match(cdh, cth, rdh, rth, dhash_threshold):
                                continue
                            if cth and rth and cth == rth:
                                score = (0, 0)
                            else:
                                score = (1, hamming_hex(cdh, rdh))
                            if score < best_score:
                                best_score = score
                                best_ri = ri
                        if best_ri is not None:
                            used_repo.add(best_ri)
                            cand_hit_idx.append(ci)
                            repo_hit_idx.append(best_ri)
                    if cand_hit_idx:
                        matches.append((len(cand_hit_idx), rel, cand_hit_idx, sorted(repo_hit_idx)))
                matches.sort(reverse=True)
                min_hits = 1 if len(cand_pages) <= 2 else 2
                significant = [
                    m
                    for m in matches
                    if m[0] >= min_hits and (m[0] >= 2 or len(repo_files[m[1]]["pages"]) <= 2)
                ]
                if significant:
                    print(f"[PAGE MATCH] {cp} ({len(cand_pages)} pages)")
                    for cnt, rel, c_idx, r_idx in significant[:5]:
                        repo_len = len(repo_files[rel]["pages"])
                        print(
                            f"    ~ {cnt}/{len(cand_pages)} cand pages ({format_page_ranges(c_idx)}) "
                            f"<-> {len(r_idx)}/{repo_len} repo pages ({format_page_ranges(r_idx)}): {rel}"
                        )
                else:
                    print(f"[UNIQUE] {cp} ({len(cand_pages)} pages)")
            elif ext in IMAGE_EXTS and Image is not None:
                cdh = extract_image_dhash(cp)
                img_hits = [
                    (hamming_hex(cdh, rdh), rel)
                    for rel, rdh in img_entries
                    if cdh and rdh and hamming_hex(cdh, rdh) <= dhash_threshold
                ]
                if img_hits:
                    img_hits.sort()
                    print(f"[IMAGE MATCH] {cp}")
                    for dist, rel in img_hits[:5]:
                        print(f"    ~ dhash_dist={dist}: {rel}")
                else:
                    print(f"[UNIQUE] {cp}")
            else:
                print(f"[UNIQUE] {cp}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="NJU-CS-Exams incremental dedup tool")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="cmd")

    p_upd = sub.add_parser("update", help="Build or incrementally update .dedup_cache.json")
    p_upd.add_argument("--no-trash", action="store_true", help="Exclude _待删回收站")
    p_upd.add_argument("--max-mem", type=float, default=DEFAULT_MAX_MEM_MB, help="Worker memory cap in MB (default: 512)")
    p_upd.add_argument("--timeout", type=float, default=DEFAULT_PDF_TIMEOUT_S, help="Per-PDF timeout in seconds (default: 8)")

    p_chk = sub.add_parser("check", help="Check files or folders against the repo index")
    p_chk.add_argument("paths", nargs="+", help="Candidate files or directories")
    p_chk.add_argument("--course", help="Restrict page/image comparison to a course folder")
    p_chk.add_argument("--threshold", type=int, default=1, help="Max dHash Hamming distance for image/sparse pages (default: 1)")
    p_chk.add_argument("--no-trash", action="store_true", help="Exclude _待删回收站 from page comparison")
    p_chk.add_argument("--max-mem", type=float, default=DEFAULT_MAX_MEM_MB, help="Worker memory cap in MB (default: 512)")
    p_chk.add_argument("--timeout", type=float, default=DEFAULT_PDF_TIMEOUT_S, help="Per-PDF timeout in seconds (default: 8)")

    args = parser.parse_args()
    if args.worker:
        return run_worker_loop()
    if args.cmd == "update":
        update_index(include_trash=not args.no_trash, max_mem_mb=args.max_mem, timeout_s=args.timeout)
        return 0
    if args.cmd == "check":
        return check_targets(
            args.paths,
            course_filter=args.course,
            dhash_threshold=args.threshold,
            include_trash=not args.no_trash,
            max_mem_mb=args.max_mem,
            timeout_s=args.timeout,
        )
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
