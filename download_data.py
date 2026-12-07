import os
import shutil
import sys
import urllib.request
import zipfile

import wfdb

DATA = "data"
PTBXL_URL = "https://physionet.org/static/published-projects/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip"


def mitdb():
    target = os.path.join(DATA, "mitdb")
    if os.path.exists(os.path.join(target, "234.hea")):
        print("MIT-BIH already present")
        return
    print("Downloading the MIT-BIH Arrhythmia Database")
    wfdb.dl_database("mitdb", target)


def svdb():
    target = os.path.join(DATA, "svdb")
    if os.path.exists(os.path.join(target, "894.hea")):
        print("SVDB already present")
        return
    print("Downloading the MIT-BIH Supraventricular Arrhythmia Database")
    wfdb.dl_database("svdb", target)


def ptbxl():
    target = os.path.join(DATA, "ptbxl")
    if os.path.exists(os.path.join(target, "ptbxl_database.csv")):
        print("PTB-XL already present")
        return
    archive = os.path.join(DATA, "ptb-xl-1.0.3.zip")
    if not os.path.exists(archive):
        print("Downloading PTB-XL 1.0.3 (about 1.8 GB)")
        urllib.request.urlretrieve(PTBXL_URL, archive)
    print("Extracting the 100 Hz records of PTB-XL")
    os.makedirs(target, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            parts = member.split("/", 1)
            if len(parts) < 2 or not parts[1] or member.endswith("/"):
                continue
            rel = parts[1]
            if rel in ("ptbxl_database.csv", "scp_statements.csv") or rel.startswith("records100/"):
                out = os.path.join(target, *rel.split("/"))
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with z.open(member) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    if "--keep-zip" not in sys.argv:
        os.remove(archive)


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    os.makedirs("cache", exist_ok=True)
    wanted = [a for a in sys.argv[1:] if not a.startswith("--")] or ["mitdb", "svdb", "ptbxl"]
    for name in wanted:
        {"mitdb": mitdb, "svdb": svdb, "ptbxl": ptbxl}[name]()
    print("Done")
