"""Download official U.S. DOT BTS On-Time Performance ZIP files for 2024 and historical benchmarks."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import time
import zipfile
from pathlib import Path

import requests

BASE_URL = "https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def check_url(year: int, month: int, timeout: int = 15) -> tuple[bool, int]:
    url = BASE_URL.format(year=year, month=month)
    try:
        r = requests.head(url, allow_redirects=True, timeout=timeout)
        size = int(r.headers.get("Content-Length", 0) or 0)
        return r.status_code == 200 and size > 100_000, size
    except requests.RequestException:
        return False, 0


def validate_zip(path: Path) -> tuple[bool, str]:
    try:
        with zipfile.ZipFile(path, "r") as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                return False, "no CSV inside zip"
            info = zf.getinfo(csv_names[0])
            if info.file_size < 10_000:
                return False, f"CSV too small ({info.file_size} B)"
            return True, f"{csv_names[0]} ({info.file_size / 1e6:.1f} MB uncompressed)"
    except zipfile.BadZipFile:
        return False, "BadZipFile"


def download_file(year: int, month: int) -> bool:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RAW_DIR / f"bts_{year}_{month:02d}.zip"

    if out_path.exists() and out_path.stat().st_size > 100_000:
        ok, msg = validate_zip(out_path)
        if ok:
            print(f"[SKIP] {out_path.name} ({out_path.stat().st_size / 1e6:.1f} MB) -> {msg}")
            return True
        print(f"[RE-DOWNLOAD] {out_path.name} invalid: {msg}")
        out_path.unlink(missing_ok=True)

    url = BASE_URL.format(year=year, month=month)
    for attempt in range(1, 4):
        try:
            with requests.get(url, stream=True, timeout=(15, 60)) as r:
                if r.status_code != 200:
                    print(f"[FAIL] {year}-{month:02d}: HTTP {r.status_code}", flush=True)
                    return False
                tmp_path = out_path.with_suffix(".zip.part")
                bytes_written = 0
                with open(tmp_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 512):
                        if chunk:
                            f.write(chunk)
                            bytes_written += len(chunk)
                os.replace(tmp_path, out_path)
            ok, msg = validate_zip(out_path)
            if ok:
                print(f"[OK] {out_path.name} ({bytes_written / 1e6:.1f} MB) -> {msg}", flush=True)
                return True
            print(f"[WARN] {out_path.name} failed validation ({msg}), attempt {attempt}", flush=True)
            out_path.unlink(missing_ok=True)
        except Exception as exc:
            print(f"[ERR] {year}-{month:02d} attempt {attempt}: {exc}", flush=True)
            time.sleep(2 * attempt)
    return False


def main() -> None:
    targets: list[tuple[int, int]] = [(2024, m) for m in range(1, 13)]

    # Historical July files for 30-year schedule-padding comparison
    earliest_candidates = [(1995, 7), (1998, 7), (2000, 7)]
    earliest_picked = None
    for y, m in earliest_candidates:
        ok, size = check_url(y, m)
        if ok:
            earliest_picked = (y, m)
            print(f"[HIST] Found earliest July benchmark: {y}-{m:02d} ({size / 1e6:.1f} MB)")
            break
    if earliest_picked:
        targets.append(earliest_picked)

    for y, m in [(2005, 7), (2015, 7)]:
        ok, size = check_url(y, m)
        if ok:
            print(f"[HIST] Found benchmark: {y}-{m:02d} ({size / 1e6:.1f} MB)")
            targets.append((y, m))
        else:
            print(f"[HIST-MISS] {y}-{m:02d} unavailable")

    success = 0
    failed = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(download_file, y, m): (y, m) for y, m in targets}
        for fut in as_completed(futs):
            ym = futs[fut]
            if fut.result():
                success += 1
            else:
                failed.append(ym)

    total_bytes = sum(p.stat().st_size for p in RAW_DIR.glob("*.zip"))
    print(f"\nSummary: {success}/{len(targets)} files ready in {RAW_DIR} ({total_bytes / 1e6:.1f} MB total).", flush=True)
    if failed:
        print(f"Failed: {failed}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
