import json, hashlib, pathlib
from typing import Dict, Any, Iterable

class JSONLLogger:
    def __init__(self, path: pathlib.Path):
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write_records(self, records: Iterable[Dict[str, Any]]) -> str:
        with self.path.open("w", encoding="utf-8", newline="\n") as f:
            for rec in records:
                f.write(json.dumps(rec, sort_keys=True) + "\n")
        return self.sha256()

    def sha256(self) -> str:
        h = hashlib.sha256()
        with self.path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
