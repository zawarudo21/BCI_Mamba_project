#!/usr/bin/env python3
"""
Data Download Script for Mamba-BCI

Downloads the brain-to-text dataset from Dryad repository.

Usage:
    python download_data.py
    python download_data.py --output_dir ./my_data
    python download_data.py --check_only  # Only check if data exists
"""

import sys
import os
import urllib.request
import json
import zipfile
import argparse

# Expected data structure after successful download
EXPECTED_DATA = {
    "hdf5_data_final": {"type": "dir", "min_items": 45},  # Neural data sessions
    "t15_copyTask.pkl": {"type": "file"},  # Task labels
    "t15_personalUse.pkl": {"type": "file"},  # Metadata
}


def parse_args():
    parser = argparse.ArgumentParser(description='Download Mamba-BCI dataset from Dryad')
    parser.add_argument('--output_dir', type=str, default='./data',
                        help='Directory to save downloaded data')
    parser.add_argument('--check_only', action='store_true',
                        help='Only check if data exists without downloading')
    parser.add_argument('--force', action='store_true',
                        help='Force re-download even if data exists')
    return parser.parse_args()


def check_data_exists(data_dir):
    """
    Check if the required data files exist in the data directory.

    Returns:
        tuple: (is_complete, missing_items, found_items)
    """
    missing_items = []
    found_items = []

    for name, spec in EXPECTED_DATA.items():
        item_path = os.path.join(data_dir, name)

        if spec["type"] == "dir":
            if os.path.isdir(item_path):
                num_items = len(os.listdir(item_path))
                min_items = spec.get("min_items", 1)
                if num_items >= min_items:
                    found_items.append(f"{name}/ ({num_items} items)")
                else:
                    missing_items.append(f"{name}/ (found {num_items} items, expected >= {min_items})")
            else:
                missing_items.append(f"{name}/ (directory not found)")
        else:  # file
            if os.path.isfile(item_path):
                size_mb = os.path.getsize(item_path) / 1e6
                found_items.append(f"{name} ({size_mb:.1f} MB)")
            else:
                missing_items.append(f"{name} (file not found)")

    is_complete = len(missing_items) == 0
    return is_complete, missing_items, found_items


def display_progress_bar(block_num, block_size, total_size, message=""):
    """Display download progress."""
    bytes_downloaded = block_num * block_size
    mb_downloaded = bytes_downloaded / 1e6
    mb_total = total_size / 1e6
    percent = (bytes_downloaded / total_size * 100) if total_size > 0 else 0
    sys.stdout.write(f"\r{message}: {mb_downloaded:.1f} MB / {mb_total:.1f} MB ({percent:.1f}%)")
    sys.stdout.flush()


def main():
    args = parse_args()

    DRYAD_DOI = "10.5061/dryad.dncjsxm85"
    DATA_DIR = os.path.abspath(args.output_dir)
    os.makedirs(DATA_DIR, exist_ok=True)

    print("=" * 60)
    print("Mamba-BCI Data Download")
    print("=" * 60)
    print(f"Output directory: {DATA_DIR}")
    print(f"Dryad DOI: {DRYAD_DOI}")
    print()

    # Check if data already exists
    print("Checking for existing data...")
    is_complete, missing_items, found_items = check_data_exists(DATA_DIR)

    if found_items:
        print("\nFound existing data:")
        for item in found_items:
            print(f"  [OK] {item}")

    if missing_items:
        print("\nMissing data:")
        for item in missing_items:
            print(f"  [MISSING] {item}")

    if is_complete:
        print("\n" + "=" * 60)
        print("All required data files are present!")
        print("=" * 60)
        if args.check_only:
            print("\nData check complete. No download needed.")
            return
        elif not args.force:
            print("\nSkipping download. Use --force to re-download.")
            return
        else:
            print("\n--force specified, proceeding with download...")
    else:
        if args.check_only:
            print("\n" + "=" * 60)
            print("Data check complete. Some files are missing.")
            print("Run without --check_only to download missing data.")
            print("=" * 60)
            return
        print("\nProceeding with download...")
    print()

    DRYAD_ROOT = "https://datadryad.org"
    urlified_doi = DRYAD_DOI.replace("/", "%2F")

    # Get file list from Dryad API
    print("Fetching file list from Dryad...")
    versions_url = f"{DRYAD_ROOT}/api/v2/datasets/doi:{urlified_doi}/versions"
    with urllib.request.urlopen(versions_url) as response:
        versions_info = json.loads(response.read().decode())

    files_url_path = versions_info["_embedded"]["stash:versions"][-1]["_links"]["stash:files"]["href"]
    files_url = f"{DRYAD_ROOT}{files_url_path}"
    with urllib.request.urlopen(files_url) as response:
        files_info = json.loads(response.read().decode())

    file_infos = files_info["_embedded"]["stash:files"]

    # Print file list
    print("\nFiles to download:")
    for file_info in file_infos:
        filename = file_info["path"]
        size_mb = file_info.get("size", 0) / 1e6
        print(f"  - {filename} ({size_mb:.1f} MB)")
    print()

    # Download each file
    for file_info in file_infos:
        filename = file_info["path"]

        if filename == "README.md":
            continue

        download_path = file_info["_links"]["stash:download"]["href"]
        download_url = f"{DRYAD_ROOT}{download_path}"
        download_to_filepath = os.path.join(DATA_DIR, filename)

        if os.path.exists(download_to_filepath):
            print(f"Skipping {filename} (already exists)")
            continue

        print(f"\nDownloading {filename}...")
        try:
            urllib.request.urlretrieve(
                download_url,
                download_to_filepath,
                reporthook=lambda bn, bs, ts: display_progress_bar(bn, bs, ts, filename),
            )
            sys.stdout.write("\n")

            # Extract zip files
            if file_info.get("mimeType") == "application/zip":
                print(f"Extracting {filename}...")
                with zipfile.ZipFile(download_to_filepath, "r") as zf:
                    zf.extractall(DATA_DIR)
                print(f"  Extracted to {DATA_DIR}")

        except Exception as e:
            print(f"\nError downloading {filename}: {e}")
            continue

    print("\n" + "=" * 60)
    print("Download complete!")
    print(f"Data files saved to: {DATA_DIR}")
    print("=" * 60)

    # List downloaded files
    print("\nDownloaded files:")
    for item in os.listdir(DATA_DIR):
        item_path = os.path.join(DATA_DIR, item)
        if os.path.isdir(item_path):
            num_files = len(os.listdir(item_path))
            print(f"  [DIR] {item}/ ({num_files} items)")
        else:
            size_mb = os.path.getsize(item_path) / 1e6
            print(f"  [FILE] {item} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
