"""Download the public documents into data/raw/<role>/.

Run:  python scripts/download_data.py
The role assignments are made up for the demo.
"""
import sys
import urllib.request
from pathlib import Path

DOL = "https://www.dol.gov/sites/dolgov/files/WHD/legacy/files/"
IRS = "https://www.irs.gov/pub/irs-pdf/"
NIST = "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/"

DOCS = {
    "public": [DOL + "employeeguide.pdf", DOL + "wh1282.pdf"],
    "hr": [IRS + "p15.pdf", IRS + "p15b.pdf", IRS + "p463.pdf"],
    "admin": [NIST + "NIST.SP.800-63b.pdf", NIST + "NIST.SP.800-61r2.pdf"],
}


def main(dest: Path):
    for role, urls in DOCS.items():
        folder = dest / role
        folder.mkdir(parents=True, exist_ok=True)
        for url in urls:
            path = folder / url.rsplit("/", 1)[-1]
            if path.exists():
                print("already there:", path.name)
                continue
            # some servers refuse the default Python identification
            request = urllib.request.Request(url, headers={"User-Agent": "rag-assistant-downloader/1.0"})
            with urllib.request.urlopen(request, timeout=180) as reply:
                data = reply.read()
            if not data.startswith(b"%PDF"):
                sys.exit(f"{url} did not return a PDF")
            path.write_bytes(data)
            print("downloaded:", role, path.name, len(data), "bytes")


if __name__ == "__main__":
    default = Path(__file__).resolve().parent.parent / "data" / "raw"
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else default)
