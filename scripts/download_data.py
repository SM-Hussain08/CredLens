"""Download the UCI 'Default of Credit Card Clients' dataset into data/raw/.

Run from the project root:   python scripts/download_data.py

If your network blocks the UCI host, download the zip manually from
https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
and place the extracted .xls at data/raw/credit_card_default.xls
"""

from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config                      # noqa: E402
from src.data_loader import file_checksum    # noqa: E402

URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"


def main() -> int:
    config.ensure_directories()
    target = config.RAW_FILE

    if target.exists():
        print(f"Already present: {target}")
        print(f"SHA256: {file_checksum(target)}")
        return 0

    print(f"Downloading {URL}")
    try:
        with urllib.request.urlopen(URL, timeout=120) as response:
            payload = response.read()
    except Exception as error:                      # pragma: no cover - network
        print(f"Download failed: {error}")
        print("Download the zip manually and extract the .xls to")
        print(f"  {target}")
        return 1

    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = [n for n in archive.namelist() if n.lower().endswith((".xls", ".xlsx"))]
        if not names:
            print(f"No Excel file inside the archive: {archive.namelist()}")
            return 1
        print(f"Extracting {names[0]}")
        target.write_bytes(archive.read(names[0]))

    print(f"Saved: {target}")
    print(f"SHA256: {file_checksum(target)}")
    print("Record this checksum in the report so the data is reproducible.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
