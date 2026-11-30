"""Fetch and verify the CC BY 4.0 UCI data if the bundled CSV is removed."""
from pathlib import Path
from urllib.request import Request, urlopen
from hashlib import sha256
import io
import zipfile

URL = "https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip"
EXPECTED = "2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d"


def main():
    path = Path(__file__).resolve().parent / "appliances_energy.csv"
    if path.is_file() and sha256(path.read_bytes()).hexdigest() == EXPECTED:
        print("Verified existing appliances_energy.csv")
        return
    with urlopen(Request(URL, headers={"User-Agent": "EnergyMethodLab/0.1"}), timeout=60) as response:
        archive = response.read()
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        payload = z.read("energydata_complete.csv")
    if sha256(payload).hexdigest() != EXPECTED:
        raise RuntimeError("Dataset digest changed; inspect source before replacing the pinned data")
    path.write_bytes(payload)
    print("Downloaded and verified appliances_energy.csv")


if __name__ == "__main__":
    main()
