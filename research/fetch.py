import csv
import hashlib
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor

from paths import SOURCE

FIELDS = """ASSET CHBAL SC LNLSNET LNATRES BKPREM INTAN ORE
LNRE LNCI LNCON LNAG LNRECONS LNRERES LNREMULT LNRENRES
DEP DEPNIDOM EQ LIAB COREDEP NALNLS P3LNLS P9LNLS
INTINC EINTEXP NIM NONII NONIX ELNATR ITAX NETINC""".split()
DATES = [f"{year}{md}" for year in range(2010, 2026)
         for md in ("0331", "0630", "0930", "1231")]
RAW = Path("raw")


def fetch(date):
    path = RAW / (date + ".csv")
    fields = ",".join(["CERT", "REPDTE", *FIELDS])
    url = (f"https://api.fdic.gov/banks/financials?filters=REPDTE%3A{date}"
           f"&fields={fields}&limit=10000&format=csv")
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        subprocess.run(["curl", "-fsSL", "--retry", "4", "--max-time", "120",
                        url, "-o", tmp], check=True)
        with tmp.open() as f:
            rows = csv.DictReader(f)
            assert set(fields.split(",")) <= set(rows.fieldnames)
            certs = [int(r["CERT"]) for r in rows if r["REPDTE"] == date]
            assert 4000 < len(certs) < 10000 and len(set(certs)) == len(certs)
        tmp.replace(path)
    print(date, path.stat().st_size, flush=True)
    return hashlib.sha256(path.read_bytes()).hexdigest() + "  " + str(path) + "\n"


if __name__ == "__main__":
    RAW.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        hashes = "".join(pool.map(fetch, DATES))
    manifest = SOURCE
    if manifest.exists() and manifest.read_text() != hashes:
        raise ValueError("FDIC snapshot changed. Inspect raw files against checksums/source.sha256.")
    manifest.write_text(hashes)
