#!/usr/bin/env python3
"""
Build an anti-leakage, scheme-free, path-free Protective DNS dataset:
  - Benign (0): Tranco Top 1M + PhiUSIIL legitimate domains (long-tail balance)
  - Phishing (1): Phishing.Database ACTIVE domains + PhiUSIIL phishing domains
  - Live Temporal Zero-Day Test: Today's OpenPhish public feed (0% overlap with train)
  - Strict eTLD+1 parent-domain grouping: ZERO parent domain in Test ever appears in Train!
  - Outputs compact binary file `data/dns_shield.bin` storing raw lowercase ASCII hostnames
    so C benchmarks measure TRUE end-to-end latency directly from `const char *domain, int len`.
"""

from __future__ import annotations

import csv
import hashlib
import random
import shutil
import struct
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

DATASET_URLS = {
    "tranco": "https://tranco-list.eu/top-1m.csv.zip",
    "phiusiil_zip": "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip",
    "phish_db": "https://raw.githubusercontent.com/Phishing-Database/Phishing.Database/master/phishing-domains-ACTIVE.txt",
    "openphish": "https://openphish.com/feed.txt",
}


def download_if_missing(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    print(f"[dl] {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "zen5-url-shield-dataset/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as out:
        shutil.copyfileobj(resp, out)


def ensure_raw_sources(data: Path) -> None:
    data.mkdir(parents=True, exist_ok=True)
    download_if_missing(DATASET_URLS["tranco"], data / "tranco.zip")
    download_if_missing(DATASET_URLS["phish_db"], data / "phish_domains.txt")
    download_if_missing(DATASET_URLS["openphish"], data / "openphish.txt")

    phiusiil_csv = data / "phiusiil.csv"
    if not phiusiil_csv.exists() or phiusiil_csv.stat().st_size == 0:
        phiusiil_zip = data / "phiusiil.zip"
        download_if_missing(DATASET_URLS["phiusiil_zip"], phiusiil_zip)
        with zipfile.ZipFile(phiusiil_zip) as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                raise RuntimeError(f"No CSV file found inside {phiusiil_zip}")
            with zf.open(csv_names[0]) as src, open(phiusiil_csv, "wb") as dst:
                shutil.copyfileobj(src, dst)
        print(f"[extract] {csv_names[0]} -> {phiusiil_csv}")


MULTI_PART_TLDS = {
    "co.uk", "org.uk", "ac.uk", "gov.uk", "com.au", "net.au", "org.au",
    "com.br", "org.br", "net.br", "co.jp", "ne.jp", "or.jp", "co.kr",
    "co.in", "com.cn", "com.tw", "com.hk", "com.sg", "com.mx", "com.ar",
    "co.za", "co.nz", "com.tr", "com.ua", "com.pl", "com.vn", "co.id",
    "com.my", "com.ph", "com.pe", "com.co", "com.ng", "com.eg", "com.sa",
    "000webhostapp.com", "firebaseapp.com", "web.app", "pages.dev",
    "workers.dev", "weebly.com", "weeblysite.com", "blogspot.com",
    "gitbook.io", "godaddysites.com", "appspot.com", "herokuapp.com",
    "netlify.app", "vercel.app", "github.io", "duckdns.org", "azurewebsites.net",
}


def norm_host(raw: str) -> str:
    s = raw.strip().lower()
    if not s or s.startswith("#"):
        return ""
    if "://" in s:
        try:
            s = urllib.parse.urlsplit(s).hostname or ""
        except Exception:
            return ""
    else:
        s = s.split("/")[0].split("?")[0].split("#")[0].split(":")[0]
    s = s.strip(".")
    if s.startswith("www."):
        s = s[4:]
    if len(s) < 4 or len(s) > 120 or "." not in s:
        return ""
    # Pure printable ASCII hostname characters only
    for ch in s:
        o = ord(ch)
        if not ((48 <= o <= 57) or (97 <= o <= 122) or ch in ".-_"):
            return ""
    return s


def parent_domain(host: str) -> str:
    parts = host.split(".")
    if len(parts) <= 2:
        return host
    last2 = ".".join(parts[-2:])
    if last2 in MULTI_PART_TLDS and len(parts) >= 3:
        return ".".join(parts[-3:])
    return last2


def main():
    rng = random.Random(42)
    data = Path("data")
    ensure_raw_sources(data)

    benign_set: set[str] = set()
    phish_set: set[str] = set()
    live_openphish: set[str] = set()

    # 1. Tranco Top 1M benign domains
    with zipfile.ZipFile(data / "tranco.zip") as zf:
        name = zf.namelist()[0]
        with zf.open(name) as f:
            for i, line in enumerate(f):
                if i >= 220_000:
                    break
                parts = line.decode("utf-8", errors="ignore").strip().split(",")
                if len(parts) >= 2:
                    h = norm_host(parts[1])
                    if h:
                        benign_set.add(h)

    # 2. PhiUSIIL real-world long-tail benign (label=1) + phishing (label=0)
    with open(data / "phiusiil.csv", encoding="utf-8", errors="ignore") as f:
        r = csv.DictReader(f)
        for row in r:
            h = norm_host(row.get("Domain") or row.get("URL") or "")
            if not h:
                continue
            lbl = row.get("label", "").strip()
            if lbl == "1":
                benign_set.add(h)
            elif lbl == "0":
                phish_set.add(h)

    # 3. Phishing.Database active phishing domains
    with open(data / "phish_domains.txt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            h = norm_host(line)
            if h:
                phish_set.add(h)

    # 4. Today's LIVE OpenPhish feed (held out completely for live zero-day test!)
    with open(data / "openphish.txt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            h = norm_host(line)
            if h:
                live_openphish.add(h)

    # Remove any overlap between benign & phishing (zero label ambiguity!)
    overlap = benign_set & phish_set
    benign_set -= overlap
    phish_set -= overlap
    live_openphish -= benign_set

    # Reserve live_openphish parent domains so train NEVER sees them!
    live_parents = {parent_domain(h) for h in live_openphish}
    phish_set = {h for h in phish_set if parent_domain(h) not in live_parents}

    # Group by eTLD+1 parent domain and cap at 2 hosts per parent (prevents hosting-provider spam memorizing one host!)
    def group_and_cap(hosts: set[str], max_per_parent: int = 2) -> list[tuple[str, list[str]]]:
        by_p: dict[str, list[str]] = {}
        for h in sorted(hosts):
            p = parent_domain(h)
            lst = by_p.setdefault(p, [])
            if len(lst) < max_per_parent:
                lst.append(h)
        items = list(by_p.items())
        rng.shuffle(items)
        return items

    ben_groups = group_and_cap(benign_set, max_per_parent=2)
    phi_groups = group_and_cap(phish_set, max_per_parent=2)

    # Deterministic parent-domain split across BOTH classes so ZERO parent domain crosses train/test!
    def is_test_parent(p: str) -> bool:
        return (int(hashlib.blake2b(p.encode("ascii"), digest_size=4).hexdigest(), 16) % 5) == 0

    def split_groups(groups, n_tr_target, n_te_target):
        tr, te = [], []
        for p, hs in groups:
            if is_test_parent(p):
                if len(te) < n_te_target:
                    te.extend(hs)
            else:
                if len(tr) < n_tr_target:
                    tr.extend(hs)
        return tr[:n_tr_target], te[:n_te_target]

    ben_tr, ben_te = split_groups(ben_groups, 60_000, 15_000)
    phi_tr, phi_te = split_groups(phi_groups, 60_000, 15_000)

    # Sanity-check ZERO parent-domain overlap!
    tr_parents = {parent_domain(h) for h in (ben_tr + phi_tr)}
    te_parents = {parent_domain(h) for h in (ben_te + phi_te)}
    assert len(tr_parents & te_parents) == 0, "LEAKAGE DETECTED!"

    live_list = sorted(h for h in live_openphish if parent_domain(h) not in tr_parents)
    assert len(set(live_list) & set(phi_tr)) == 0, "LIVE LEAKAGE!"

    train_items = [(h, 0) for h in ben_tr] + [(h, 1) for h in phi_tr]
    test_items  = [(h, 0) for h in ben_te] + [(h, 1) for h in phi_te]
    rng.shuffle(train_items)
    rng.shuffle(test_items)

    # Write compact binary format:
    # Header: magic(4) = 'ZD1\0', n_train(4), n_test(4), n_live(4)
    # Followed by records: uint8 label, uint8 len, char[len]
    out_path = data / "dns_shield.bin"
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4I", 0x31445A44, len(train_items), len(test_items), len(live_list)))
        for h, lbl in train_items:
            b = h.encode("ascii")
            f.write(struct.pack("<BB", lbl, len(b)))
            f.write(b)
        for h, lbl in test_items:
            b = h.encode("ascii")
            f.write(struct.pack("<BB", lbl, len(b)))
            f.write(b)
        for h in live_list:
            b = h.encode("ascii")
            f.write(struct.pack("<BB", 1, len(b)))
            f.write(b)

    print(f"[saved] {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MB)")
    print(f"  train={len(train_items)} (60k benign / 60k phishing)")
    print(f"  test_zeroday={len(test_items)} (15k benign / 15k phishing | 0 parent-domain overlap!)")
    print(f"  test_live_openphish={len(live_list)} live active phishing domains (0 overlap with train!)")
    print("  Sample benign test:", [h for h, l in test_items if l == 0][:6])
    print("  Sample phish  test:", [h for h, l in test_items if l == 1][:6])
    print("  Sample live OpenPhish:", live_list[:6])


if __name__ == "__main__":
    main()
