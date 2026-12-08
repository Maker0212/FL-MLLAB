"""Small portable subset of the original checkpoint IO."""
import hashlib
import json
import os
from pathlib import Path

def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib,"file_digest") else hashlib.sha256(f.read()).hexdigest()

def atomic(path, write):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".partial")
    with tmp.open("xb") as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)

def write_json(path,obj):
    atomic(Path(path),lambda f:f.write((json.dumps(obj,indent=2,allow_nan=False)+"\n").encode()))

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
