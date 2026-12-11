"""Download the 60 published text files. Run from this project root."""
import concurrent.futures as cf
import hashlib
import json
import re
import urllib.request
from pathlib import Path
from time import sleep

ROOT = "1qFePm3zqAvW9WikUCsyC8VestVU6bvY5"
def get(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            sleep(attempt+1)

def entries(id):
    page = get("https://drive.google.com/drive/folders/" + id).decode()
    return re.findall(r'data-id="([\w-]{20,})" data-selection-key=.*?data-tooltip="([^"]+)', page)

def fetch(job):
    domain, id, name = job
    path = Path("work/data") / domain / name
    path.parent.mkdir(exist_ok=True)
    known = EXPECTED.get((domain,name))
    if known and known[2]!=id:
        raise ValueError(f"Published Drive ID changed for {path}")
    if not path.exists():
        for url in [f"https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t", f"https://drive.google.com/uc?export=download&id={id}"]:
            try:
                data = get(url)
                if not re.fullmatch(rb"[0-9\s]+", data):
                    raise ValueError("not interaction data")
                if known and hashlib.sha256(data).hexdigest()!=known[4]:
                    raise ValueError(f"Checksum mismatch for {path}")
                part=path.with_suffix(".part")
                part.write_bytes(data)
                part.replace(path)
                break
            except (ValueError,OSError) as e:
                last = e
        else:
            raise last
    print(domain,name,path.stat().st_size,flush=True)
    record=[domain,name,id,path.stat().st_size,hashlib.sha256(path.read_bytes()).hexdigest()]
    if known and record!=known:
        raise ValueError(f"Existing file differs from archived manifest: {path}")
    return record

if __name__ == "__main__":
    manifest_path=Path("data_manifest.json")
    EXPECTED={(r[0],r[1]):r for r in json.loads(manifest_path.read_text())} if manifest_path.exists() else {}
    with cf.ThreadPoolExecutor(6) as pool:
        domains = entries(ROOT)
        jobs = []
        for (id,label), files in zip(domains,pool.map(entries,[x[0] for x in domains])):
            for fileid,title in files:
                name = title.split()[0]
                if name in {"num_users.txt","num_items.txt","train_data.txt","valid_data.txt","test_data.txt"}:
                    jobs.append((label.split()[0], fileid, name))
        assert len(jobs) == 60, len(jobs)
        manifest=list(pool.map(fetch,jobs))
    if not EXPECTED:
        manifest_path.write_text(json.dumps(manifest,indent=2))

