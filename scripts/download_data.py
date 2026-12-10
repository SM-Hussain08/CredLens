# Download the original dataset so both partners can get the same file.
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import hashlib
import requests

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/raw/credit_card_default.xls"
URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"

if __name__ == "__main__":
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if not DEST.exists():
        response = requests.get(URL, timeout=120)
        response.raise_for_status()
        with ZipFile(BytesIO(response.content)) as archive:
            names = [n for n in archive.namelist() if n.lower().endswith(".xls")]
            if len(names) != 1:
                raise ValueError(f"Expected one Excel file, found {names}")
            DEST.write_bytes(archive.read(names[0]))
    print("Dataset:", DEST)
    print("SHA256:", hashlib.sha256(DEST.read_bytes()).hexdigest())
