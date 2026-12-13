import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen


def fetch_weight(destination, row, base_url):
    """Cache a complete, manifest-verified export. The operator selects its source."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    size = int(row["bytes"])
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        with urlopen(base_url.rstrip("/") + "/" + row["filename"], timeout=30) as response, temp.open("wb") as output:
            digest = hashlib.sha256()
            total = 0
            while chunk := response.read(1024*1024):
                total += len(chunk)
                if total > size:
                    raise ValueError("Checkpoint exceeds manifest size")
                digest.update(chunk)
                output.write(chunk)
        if total != size or digest.hexdigest() != row["sha256"]:
            raise ValueError("Downloaded checkpoint failed integrity verification")
        os.replace(temp, destination)
    finally:
        temp.unlink(missing_ok=True)
