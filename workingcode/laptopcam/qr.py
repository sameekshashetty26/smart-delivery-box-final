"""
Generate QR codes for parcels/packages.

Usage:
    python generate_parcel_qr.py
        -> interactive mode, enter one Parcel ID per line, blank line to stop.

    python generate_parcel_qr.py PARCEL123 PARCEL124 PARCEL125
        -> generate QR codes for the given IDs directly (no prompts).

"""

import re
import sys
from pathlib import Path

import segno  # qr code generator

OUTPUT_DIR = Path("qr_codes")
SCALE = 5


def sanitize_filename(parcel_id: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", parcel_id.strip()).strip("_")
    return name or "unknown"  # handling if invalid or somthn.


def unique_path(base_path: Path) -> Path:
    """Avoid overwriting an existing file by appending (1), (2), etc."""
    if not base_path.exists():
        return base_path
    stem, suffix = base_path.stem, base_path.suffix
    counter = 1
    while True:
        candidate = base_path.with_name(f"{stem}({counter}){suffix}")
        if not candidate.exists():
            return candidate
        counter += 1


def generate_qr(parcel_id: str) -> Path | None:
    parcel_id = parcel_id.strip()
    if not parcel_id:
        print("  Skipped: empty Parcel ID.")
        return None

    safe_name = sanitize_filename(parcel_id)

    OUTPUT_DIR.mkdir(exist_ok=True)
    file_path = unique_path(OUTPUT_DIR / f"{safe_name}.png")

    try:
        qr_code = segno.make_qr(parcel_id)
        qr_code.save(file_path, scale=SCALE)
    except Exception as e:
        print(f"  Error generating QR for '{parcel_id}': {e}")
        return None

    print(f"  Saved: {file_path}")
    return file_path


def collect_ids_interactively() -> list[str]:
    print("Enter Parcel IDs one at a time. Press Enter on a blank line to finish.")
    ids = []
    while True:
        entry = input("Parcel ID: ").strip()
        if not entry:
            break
        ids.append(entry)
    return ids


def main():
    if len(sys.argv) > 1:
        parcel_ids = sys.argv[1:]
    else:
        parcel_ids = collect_ids_interactively()

    if not parcel_ids:
        print("Error: No Parcel IDs provided.")
        return

    print(f"\nGenerating {len(parcel_ids)} QR code(s)...")
    successes = 0
    for parcel_id in parcel_ids:
        result = generate_qr(parcel_id)
        if result:
            successes += 1

    print(f"\nDone: {successes}/{len(parcel_ids)} QR code(s) saved in '{OUTPUT_DIR}/'")


if __name__ == "__main__":
    main()