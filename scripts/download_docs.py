"""Download the PEPs listed in config.yaml and write a manifest of what was downloaded."""

import argparse
import csv
import hashlib
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
TIMEOUT_SECONDS = 30
MANIFEST_COLUMNS = ["doc_id", "title", "status", "words", "sha256", "url"]


def load_config():
    with open(CONFIG_PATH, encoding="utf-8") as file:
        return yaml.safe_load(file)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true",
                        help="download every PEP again, even if the file already exists")
    return parser.parse_args()


def download(url):
    """Return the bytes at url. Raises an exception if anything goes wrong."""
    with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
        return response.read()


def save(path, data):
    """Write data to path through a temporary file.

    If the program stops halfway, only the .part file is left behind, so a
    half-written pep-NNNN.rst is never mistaken for a finished download.
    """
    temporary_path = path.with_name(path.name + ".part")
    temporary_path.write_bytes(data)
    os.replace(temporary_path, path)


def read_header(text):
    """Return the 'Key: value' header at the top of a PEP as a dictionary.

    The header ends at the first blank line. A line that starts with a space
    continues the value of the previous key (for example a long Author list).
    """
    header = {}
    last_key = None
    for line in text.splitlines():
        if line.strip() == "":
            break
        if line[0] in " \t" and last_key is not None:
            header[last_key] += " " + line.strip()
        else:
            key, _, value = line.partition(":")
            last_key = key.strip()
            header[last_key] = value.strip()
    return header


def main():
    args = parse_args()
    config = load_config()["corpus"]
    raw_dir = PROJECT_ROOT / config["raw_dir"]
    manifest_path = PROJECT_ROOT / config["manifest"]
    raw_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    downloaded = 0
    for number in config["peps"]:
        doc_id = f"pep-{number:04d}"
        url = config["base_url"] + doc_id + ".rst"
        path = raw_dir / (doc_id + ".rst")

        if path.exists() and not args.force:
            action = "kept"
            data = path.read_bytes()
        else:
            action = "download"
            try:
                data = download(url)
                data.decode("utf-8")  # fail now if the file is not valid UTF-8
            except urllib.error.HTTPError as error:
                print(f"FAILED {doc_id}: the server answered {error.code} {error.reason} for {url}")
                return False
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                print(f"FAILED {doc_id}: could not reach {url} ({error})")
                return False
            except UnicodeDecodeError as error:
                print(f"FAILED {doc_id}: the file is not valid UTF-8 ({error})")
                return False
            save(path, data)
            downloaded += 1

        text = data.decode("utf-8")
        header = read_header(text)
        row = {
            "doc_id": doc_id,
            "title": header.get("Title", ""),
            "status": header.get("Status", ""),
            "words": len(text.split()),
            "sha256": hashlib.sha256(data).hexdigest(),
            "url": url,
        }
        rows.append(row)
        print(f"   {action:<8} {doc_id}  {row['status']:<11} {row['words']:>7,} words   {row['title']}")

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    total_words = sum(row["words"] for row in rows)
    print(f"Total: {len(rows)} documents, {total_words:,} words "
          f"({downloaded} downloaded, {len(rows) - downloaded} kept). "
          f"Manifest: {manifest_path.relative_to(PROJECT_ROOT)}")
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
