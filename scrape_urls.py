#!/usr/bin/env python3
import argparse
import ast
import csv
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import requests

FAKE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "keep-alive",
}


def sanitize_url_for_filename(url: str, max_len: int = 180) -> str:
    # Keep filenames portable by replacing non-alphanumeric chars.
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", url).strip("_")
    if not cleaned:
        cleaned = "url"
    if len(cleaned) <= max_len:
        return cleaned
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]
    keep = max(1, max_len - 11)
    return f"{cleaned[:keep]}_{digest}"


def parse_metadata_urls(metadata: str) -> list[str]:
    try:
        parsed: Any = ast.literal_eval(metadata)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"Failed to parse metadata: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("Metadata is not a dict")

    urls = parsed.get("urls", [])
    if not isinstance(urls, list):
        raise ValueError("metadata['urls'] is not a list")

    return [u for u in urls if isinstance(u, str) and u.strip()]


def build_url_jobs(
    csv_path: Path, start_query_num: int, min_query_num: int | None = None
) -> tuple[list[tuple[int, int, str]], list[dict[str, Any]]]:
    jobs: list[tuple[int, int, str]] = []
    parse_failures: list[dict[str, Any]] = []

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader):
            query_num = start_query_num + row_idx
            if min_query_num is not None and query_num < min_query_num:
                continue
            metadata = row.get("metadata", "")
            try:
                urls = parse_metadata_urls(metadata)
            except ValueError as exc:
                parse_failures.append(
                    {
                        "query_num": query_num,
                        "source_url": "<metadata>",
                        "url_num": 0,
                        "error": str(exc),
                    }
                )
                continue

            for url_num, url in enumerate(urls, start=1):
                jobs.append((query_num, url_num, url))

    return jobs, parse_failures


def download_csv_urls(
    csv_path: Path,
    out_root: Path,
    timeout: int,
    start_query_num: int,
    progress_every: int,
    min_query_num: int | None = None,
    skip_existing: bool = True,
) -> None:
    jobs, parse_failures = build_url_jobs(csv_path, start_query_num, min_query_num=min_query_num)
    total_urls = len(jobs)
    print(f"Total URLs queued: {total_urls}")

    out_root.mkdir(parents=True, exist_ok=True)
    failures_path = out_root / "failures.txt"
    start_time = time.perf_counter()
    processed = 0

    with failures_path.open("a", encoding="utf-8") as failures_file:
        for failure in parse_failures:
            failures_file.write(json.dumps(failure, ensure_ascii=True) + "\n")
            print(f"[parse-failure] {failure}")

        if parse_failures:
            failures_file.flush()

        if total_urls == 0:
            print("No URLs to download.")
            return

        session = requests.Session()
        session.headers.update(FAKE_HEADERS)

        for query_num, url_num, url in jobs:
            query_dir = out_root / str(query_num)
            query_dir.mkdir(parents=True, exist_ok=True)

            url_label = sanitize_url_for_filename(url)
            output_file = query_dir / f"{url_num}_{url_label}.html"

            if skip_existing and output_file.exists() and output_file.stat().st_size > 0:
                processed += 1
                elapsed = time.perf_counter() - start_time
                rate = processed / elapsed if elapsed > 0 else 0.0
                remaining = total_urls - processed
                eta_min = (remaining / rate / 60) if rate > 0 else float("inf")
                print(
                    f"[query {query_num}] [{url_num}] skipped existing -> {output_file} "
                    f"bytes={output_file.stat().st_size} progress={processed}/{total_urls} "
                    f"rate={rate:.2f} urls/sec eta_min={eta_min:.2f}"
                )
                if processed % progress_every == 0 or processed == total_urls:
                    print(
                        f"[progress] {processed}/{total_urls} "
                        f"rate={rate:.2f} urls/sec eta_min={eta_min:.2f}"
                    )
                continue

            req_start = time.perf_counter()

            try:
                resp = session.get(url, timeout=timeout)
                resp.raise_for_status()
                output_file.write_text(resp.text, encoding="utf-8", errors="ignore")
                bytes_written = output_file.stat().st_size
                req_seconds = time.perf_counter() - req_start
                status = (
                    f"[query {query_num}] [{url_num}] saved -> {output_file} "
                    f"time_s={req_seconds:.2f} bytes={bytes_written}"
                )
            except (requests.RequestException, OSError) as exc:
                req_seconds = time.perf_counter() - req_start
                failure_record = {
                    "query_num": query_num,
                    "source_url": url,
                    "url_num": url_num,
                    "time_s": round(req_seconds, 2),
                    "bytes": 0,
                    "error": str(exc),
                }
                failures_file.write(json.dumps(failure_record, ensure_ascii=True) + "\n")
                failures_file.flush()
                status = (
                    f"[query {query_num}] [{url_num}] failed {url}: {exc} "
                    f"time_s={req_seconds:.2f} bytes=0"
                )

            processed += 1
            elapsed = time.perf_counter() - start_time
            rate = processed / elapsed if elapsed > 0 else 0.0
            remaining = total_urls - processed
            eta_min = (remaining / rate / 60) if rate > 0 else float("inf")
            print(
                f"{status} progress={processed}/{total_urls} "
                f"rate={rate:.2f} urls/sec eta_min={eta_min:.2f}"
            )

            if processed % progress_every == 0 or processed == total_urls:
                print(
                    f"[progress] {processed}/{total_urls} "
                    f"rate={rate:.2f} urls/sec eta_min={eta_min:.2f}"
                )

        total_elapsed = time.perf_counter() - start_time
        print(f"Done. Processed={processed} total={total_urls} elapsed_s={total_elapsed:.2f}")


def detect_resume_query_num(out_root: Path, failures_path: Path, default_query_num: int) -> int:
    max_data_query = 0
    if out_root.exists():
        for child in out_root.iterdir():
            if child.is_dir() and child.name.isdigit():
                max_data_query = max(max_data_query, int(child.name))

    max_failure_query = 0
    if failures_path.exists():
        with failures_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                query_num = record.get("query_num")
                if isinstance(query_num, int):
                    max_failure_query = max(max_failure_query, query_num)

    resume_query = max(default_query_num, max_data_query, max_failure_query)
    return resume_query


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Download all URLs found in metadata['urls'] for each row of a CSV file "
            "into data/<query_num>/<url_num>_<sanitized_url>.html"
        )
    )
    parser.add_argument(
        "--csv",
        default="simple_qa_test_set.csv",
        type=Path,
        help="Path to the CSV file (default: simple_qa_test_set.csv)",
    )
    parser.add_argument(
        "--out",
        default="data",
        type=Path,
        help="Output directory root (default: data)",
    )
    parser.add_argument(
        "--timeout",
        default=20,
        type=int,
        help="HTTP timeout in seconds (default: 20)",
    )
    parser.add_argument(
        "--start-query-num",
        default=1,
        type=int,
        help="Starting number for sequential query IDs (default: 1)",
    )
    parser.add_argument(
        "--progress-every",
        default=100,
        type=int,
        help="Emit progress/ETA every N processed URLs (default: 100)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Auto-resume from the highest query number found in data/ or failures.txt. "
            "Starts at that query (not +1), useful for partial query completion."
        ),
    )
    parser.add_argument(
        "--skip-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip URLs whose output file already exists and is non-empty (default: true)",
    )

    args = parser.parse_args()
    min_query_num = None
    if args.resume:
        failures_path = args.out / "failures.txt"
        min_query_num = detect_resume_query_num(args.out, failures_path, args.start_query_num)
        print(f"Resume mode: starting from query {min_query_num}")

    download_csv_urls(
        args.csv,
        args.out,
        args.timeout,
        args.start_query_num,
        args.progress_every,
        min_query_num=min_query_num,
        skip_existing=args.skip_existing,
    )


if __name__ == "__main__":
    main()
