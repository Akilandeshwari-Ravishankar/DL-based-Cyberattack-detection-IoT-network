#!/usr/bin/env python3
"""Build a stratified CICIoT2023 subset for the deep-learning project.

The official CIC portal asks for a registration form. The processed CSV files
used here are the public Hugging Face mirror of those same files:

    https://huggingface.co/datasets/bencorn/CIC-IoT-2023

Each attack lives in its own folder. Files have 39 numeric columns and no label
column; the folder name is the raw attack. This script keeps every raw attack,
maps it later to the 8 course classes, and writes about 400,000 rows.
"""

from __future__ import annotations

import csv
import io
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_PATH = DATA_DIR / "ciciot2023_subset_400k.parquet"
META_PATH = DATA_DIR / "subset_metadata.json"

HF_API = "https://huggingface.co/api/datasets/bencorn/CIC-IoT-2023"
HF_RESOLVE = "https://huggingface.co/datasets/bencorn/CIC-IoT-2023/resolve/main/"

TARGET_ROWS = 400_000
# Every raw attack is kept. Rare attacks are not reduced to a handful of rows,
# otherwise the 60/20/20 split cannot support Macro F1.
FLOOR_PER_ATTACK = 800
CLASS_FLOOR = {
    "DDoS": 0,
    "DoS": 0,
    "Mirai": 20_000,
    "BENIGN": 10_000,
    "Spoofing": 8_000,
    "Reconnaissance": 8_000,
    "Web-based": 8_000,
    "Brute Force": 8_000,
}
READ_FACTOR = 4
MAX_READ_PER_ATTACK = 160_000
SEED = 42

# Published row counts from Neto et al., Sensors 2023, Table 3.
PUBLISHED_COUNTS = {
    "DDoS-ICMP_Flood": 7_200_504,
    "DDoS-UDP_Flood": 5_412_287,
    "DDoS-TCP_Flood": 4_497_667,
    "DDoS-PSHACK_Flood": 4_094_755,
    "DDoS-SYN_Flood": 4_059_190,
    "DDoS-RSTFINFlood": 4_045_285,
    "DDoS-SynonymousIP_Flood": 3_598_138,
    "DDoS-ICMP_Fragmentation": 452_489,
    "DDoS-UDP_Fragmentation": 286_925,
    "DDoS-ACK_Fragmentation": 285_104,
    "DDoS-HTTP_Flood": 28_790,
    "DDoS-SlowLoris": 23_426,
    "DoS-UDP_Flood": 3_318_595,
    "DoS-TCP_Flood": 2_671_445,
    "DoS-SYN_Flood": 2_028_834,
    "DoS-HTTP_Flood": 71_864,
    "Mirai-greeth_flood": 991_866,
    "Mirai-udpplain": 890_576,
    "Mirai-greip_flood": 751_682,
    "BenignTraffic": 1_098_195,
    "MITM-ArpSpoofing": 307_593,
    "DNS_Spoofing": 178_911,
    "Recon-HostDiscovery": 134_378,
    "Recon-OSScan": 98_259,
    "Recon-PortScan": 82_284,
    "VulnerabilityScan": 37_382,
    "Recon-PingSweep": 2_262,
    "DictionaryBruteForce": 13_064,
    "BrowserHijacking": 5_859,
    "CommandInjection": 5_409,
    "SqlInjection": 5_245,
    "XSS": 3_846,
    "Backdoor_Malware": 3_218,
    "Uploading_Attack": 1_252,
}

# Hugging Face folder name -> canonical raw label.
FOLDER_TO_ATTACK = {
    "Backdoor_Malware": "Backdoor_Malware",
    "Benign_Final": "BenignTraffic",
    "BrowserHijacking": "BrowserHijacking",
    "CommandInjection": "CommandInjection",
    "DDoS-ACK_Fragmentation": "DDoS-ACK_Fragmentation",
    "DDoS-HTTP_Flood": "DDoS-HTTP_Flood",
    "DDoS-ICMP_Flood": "DDoS-ICMP_Flood",
    "DDoS-ICMP_Fragmentation": "DDoS-ICMP_Fragmentation",
    "DDoS-PSHACK_FLOOD": "DDoS-PSHACK_Flood",
    "DDoS-RSTFINFLOOD": "DDoS-RSTFINFlood",
    "DDoS-SYN_Flood": "DDoS-SYN_Flood",
    "DDoS-SlowLoris": "DDoS-SlowLoris",
    "DDoS-SynonymousIP_Flood": "DDoS-SynonymousIP_Flood",
    "DDoS-TCP_Flood": "DDoS-TCP_Flood",
    "DDoS-UDP_Flood": "DDoS-UDP_Flood",
    "DDoS-UDP_Fragmentation": "DDoS-UDP_Fragmentation",
    "DNS_Spoofing": "DNS_Spoofing",
    "DictionaryBruteForce": "DictionaryBruteForce",
    "DoS-HTTP_Flood": "DoS-HTTP_Flood",
    "DoS-SYN_Flood": "DoS-SYN_Flood",
    "DoS-TCP_Flood": "DoS-TCP_Flood",
    "DoS-UDP_Flood": "DoS-UDP_Flood",
    "MITM-ArpSpoofing": "MITM-ArpSpoofing",
    "Mirai-greeth_flood": "Mirai-greeth_flood",
    "Mirai-greip_flood": "Mirai-greip_flood",
    "Mirai-udpplain": "Mirai-udpplain",
    "Recon-HostDiscovery": "Recon-HostDiscovery",
    "Recon-OSScan": "Recon-OSScan",
    "Recon-PingSweep": "Recon-PingSweep",
    "Recon-PortScan": "Recon-PortScan",
    "SqlInjection": "SqlInjection",
    "Uploading_Attack": "Uploading_Attack",
    "VulnerabilityScan": "VulnerabilityScan",
    "XSS": "XSS",
}

ATTACK_TO_CLASS = {
    "DDoS-ICMP_Flood": "DDoS",
    "DDoS-UDP_Flood": "DDoS",
    "DDoS-TCP_Flood": "DDoS",
    "DDoS-PSHACK_Flood": "DDoS",
    "DDoS-SYN_Flood": "DDoS",
    "DDoS-RSTFINFlood": "DDoS",
    "DDoS-SynonymousIP_Flood": "DDoS",
    "DDoS-ICMP_Fragmentation": "DDoS",
    "DDoS-UDP_Fragmentation": "DDoS",
    "DDoS-ACK_Fragmentation": "DDoS",
    "DDoS-HTTP_Flood": "DDoS",
    "DDoS-SlowLoris": "DDoS",
    "DoS-UDP_Flood": "DoS",
    "DoS-TCP_Flood": "DoS",
    "DoS-SYN_Flood": "DoS",
    "DoS-HTTP_Flood": "DoS",
    "Recon-PingSweep": "Reconnaissance",
    "Recon-OSScan": "Reconnaissance",
    "Recon-PortScan": "Reconnaissance",
    "Recon-HostDiscovery": "Reconnaissance",
    "VulnerabilityScan": "Reconnaissance",
    "SqlInjection": "Web-based",
    "CommandInjection": "Web-based",
    "Backdoor_Malware": "Web-based",
    "Uploading_Attack": "Web-based",
    "XSS": "Web-based",
    "BrowserHijacking": "Web-based",
    "DictionaryBruteForce": "Brute Force",
    "MITM-ArpSpoofing": "Spoofing",
    "DNS_Spoofing": "Spoofing",
    "Mirai-greeth_flood": "Mirai",
    "Mirai-greip_flood": "Mirai",
    "Mirai-udpplain": "Mirai",
    "BenignTraffic": "BENIGN",
}


def _give(assigned: dict[str, int], counts: dict[str, int], attacks: list[str], budget: int) -> None:
    """Add `budget` rows across attacks, proportional to published frequency, without exceeding counts."""
    remaining = budget
    while remaining > 0:
        room = {name: counts[name] - assigned[name] for name in attacks if counts[name] > assigned[name]}
        if not room:
            break
        weight = sum(counts[name] for name in room)
        raw = {name: remaining * counts[name] / weight for name in room}
        granted = {name: min(room[name], int(np.floor(raw[name]))) for name in room}
        if sum(granted.values()) == 0:
            for name in sorted(room, key=lambda item: raw[item] - granted[item], reverse=True):
                if remaining <= 0:
                    break
                assigned[name] += 1
                remaining -= 1
            break
        for name, amount in granted.items():
            assigned[name] += amount
            remaining -= amount
        fractional = sorted(room, key=lambda name: raw[name] - granted[name], reverse=True)
        for name in fractional:
            if remaining <= 0:
                break
            if assigned[name] < counts[name]:
                assigned[name] += 1
                remaining -= 1


def allocate_quotas(counts: dict[str, int], target: int) -> dict[str, int]:
    """Sample that keeps DDoS dominant and still leaves enough minority-class rows.

    1. Every raw attack gets up to FLOOR_PER_ATTACK rows.
    2. Each of the 8 classes is raised to CLASS_FLOOR when the published data allows it.
    3. Whatever budget remains goes to the classes that are still below their natural share,
       in proportion to the published CICIoT2023 frequencies.
    """
    assigned = {name: min(count, FLOOR_PER_ATTACK) for name, count in counts.items()}
    by_class: dict[str, list[str]] = {}
    for name in counts:
        by_class.setdefault(ATTACK_TO_CLASS[name], []).append(name)

    for class_name, attacks in by_class.items():
        floor = CLASS_FLOOR.get(class_name, 0)
        available = sum(counts[name] for name in attacks)
        have = sum(assigned[name] for name in attacks)
        need = min(floor, available) - have
        if need > 0:
            _give(assigned, counts, attacks, need)

    used = sum(assigned.values())
    if used > target:
        raise ValueError(f"Floor allocation {used} exceeds target {target}")

    # Proportional fill of the remaining budget, using published frequencies.
    _give(assigned, counts, list(counts), target - used)
    drift = sum(assigned.values()) - target
    if drift > 0:
        donors = sorted(assigned, key=assigned.get, reverse=True)
        for name in donors:
            if drift <= 0:
                break
            spare = assigned[name] - min(counts[name], FLOOR_PER_ATTACK)
            cut = min(max(spare, 0), drift)
            assigned[name] -= cut
            drift -= cut
    if sum(assigned.values()) != target:
        raise ValueError(f"Quota sum {sum(assigned.values())} != {target}")
    return assigned


def http_json(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=90) as response:
        return json.load(response)


def list_attack_files() -> dict[str, list[str]]:
    payload = http_json(HF_API)
    grouped: dict[str, list[str]] = {name: [] for name in PUBLISHED_COUNTS}
    for item in payload["siblings"]:
        path = item["rfilename"]
        parts = path.split("/")
        if len(parts) < 4 or parts[0] != "CSV" or parts[1] != "CSV":
            continue
        if not path.endswith(".csv"):
            continue
        attack = FOLDER_TO_ATTACK.get(parts[2])
        if attack is None:
            continue
        grouped[attack].append(path)
    missing = [name for name, files in grouped.items() if not files]
    if missing:
        raise RuntimeError(f"No CSV files found for: {missing}")
    for files in grouped.values():
        files.sort()
    return grouped


def stream_rows(url: str, max_rows: int, retries: int = 4) -> tuple[list[str], list[list[str]]]:
    """Read up to max_rows data rows from a remote CSV. Returns header and rows."""
    delay = 3.0
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=180) as response:
                text = io.TextIOWrapper(response, encoding="utf-8", newline="")
                reader = csv.reader(text)
                header = next(reader)
                rows: list[list[str]] = []
                for row in reader:
                    if len(row) != len(header):
                        continue
                    rows.append(row)
                    if len(rows) >= max_rows:
                        break
                return header, rows
        except (urllib.error.URLError, TimeoutError, csv.Error, OSError) as exc:
            last_error = exc
            print(f"    retry {attempt}/{retries} after error: {exc}")
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f"Failed to read {url}") from last_error


def collect_attack(attack: str, files: list[str], quota: int, rng: np.random.Generator) -> pd.DataFrame:
    pool_target = min(MAX_READ_PER_ATTACK, max(quota * READ_FACTOR, quota))
    header: list[str] | None = None
    pool: list[list[str]] = []
    for relative in files:
        if len(pool) >= pool_target:
            break
        url = HF_RESOLVE + relative
        need = pool_target - len(pool)
        print(f"  reading up to {need:,} rows from {relative}")
        file_header, rows = stream_rows(url, need)
        if header is None:
            header = file_header
        elif file_header != header:
            raise RuntimeError(f"Header mismatch in {relative}")
        pool.extend(rows)
    if header is None or not pool:
        raise RuntimeError(f"No rows collected for {attack}")
    take = min(quota, len(pool))
    if len(pool) > take:
        chosen = rng.choice(len(pool), size=take, replace=False)
        selected = [pool[int(i)] for i in chosen]
    else:
        selected = pool
    frame = pd.DataFrame(selected, columns=header)
    for column in header:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame.insert(0, "attack", attack)
    frame.insert(0, "label", ATTACK_TO_CLASS[attack])
    print(f"  {attack}: pool={len(pool):,} kept={len(frame):,} quota={quota:,}")
    return frame


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    quotas = allocate_quotas(PUBLISHED_COUNTS, TARGET_ROWS)
    print("Quotas by 8-class group:")
    by_class: dict[str, int] = {}
    for attack, quota in quotas.items():
        by_class[ATTACK_TO_CLASS[attack]] = by_class.get(ATTACK_TO_CLASS[attack], 0) + quota
    for name, count in sorted(by_class.items(), key=lambda item: -item[1]):
        print(f"  {name:16s} {count:8,}")
    print(f"  {'TOTAL':16s} {sum(quotas.values()):8,}")

    files = list_attack_files()
    rng = np.random.default_rng(SEED)
    frames = []
    # Rare attacks first so a failure is obvious before the long downloads.
    order = sorted(quotas, key=lambda name: (quotas[name], name))
    for attack in order:
        print(f"\n[{attack}]")
        frames.append(collect_attack(attack, files[attack], quotas[attack], rng))

    data = pd.concat(frames, ignore_index=True)
    feature_columns = [column for column in data.columns if column not in ("label", "attack")]
    before = len(data)
    data[feature_columns] = data[feature_columns].replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=feature_columns).reset_index(drop=True)
    print(f"\nDropped {before - len(data):,} rows with non-finite features")
    data = data.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    data.to_parquet(OUT_PATH, index=False)

    metadata = {
        "source_page": "https://www.unb.ca/cic/datasets/iotdataset-2023.html",
        "mirror": "https://huggingface.co/datasets/bencorn/CIC-IoT-2023",
        "paper": "Neto et al., CICIoT2023, Sensors 2023, https://doi.org/10.3390/s23135941",
        "rows": int(len(data)),
        "n_features": len(feature_columns),
        "features": feature_columns,
        "seed": SEED,
        "target_rows": TARGET_ROWS,
        "floor_per_attack": FLOOR_PER_ATTACK,
        "class_floor": CLASS_FLOOR,
        "read_factor": READ_FACTOR,
        "quotas": quotas,
        "class_counts": data["label"].value_counts().to_dict(),
        "attack_counts": data["attack"].value_counts().to_dict(),
        "sampling": (
            "Every raw attack receives up to 800 rows. Each 8-class group is then "
            "raised to a class floor (8,000 for the smaller attack groups, 10,000 "
            "benign, 20,000 Mirai) so that a 60/20/20 split still contains minority "
            "classes. The remaining rows follow the published CICIoT2023 frequencies, "
            "so DDoS stays the majority. Rows are a random sample of a prefix of the "
            "official per-attack CSV files (up to 4x the quota, capped at 160,000)."
        ),
    }
    META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.1f} MB, {len(data):,} rows)")
    print(data["label"].value_counts())


if __name__ == "__main__":
    main()
