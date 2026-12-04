#!/usr/bin/env python3
import hashlib
import importlib.util
from pathlib import Path
import shutil
import sys

EXPECTED = {'lee_background.cor': '5d78d6dafd953bbf65797bef09a9ffb9ec430583381be705f8fd460000f370fb', 'lee.cor': 'a878f9a58f6743c32985c56c2f2f75988386216b38a4023a01fd3bcf7884d93e'}

def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python restore_lee.py OUTPUT_DIRECTORY")
    spec = importlib.util.find_spec("gensim")
    if spec is None or spec.origin is None:
        raise SystemExit("Install gensim containing its test data (checked: 4.4.0).")
    source = Path(spec.origin).parent / "test" / "test_data"
    target = Path(sys.argv[1])
    target.mkdir(parents=True, exist_ok=True)
    for name, digest in EXPECTED.items():
        path = source / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Missing or mismatched historical corpus: {path}")
    for name, digest in EXPECTED.items():
        path = target / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Refusing to overwrite mismatched file: {path}")
    for name, digest in EXPECTED.items():
        path = target / name
        if not path.exists():
            shutil.copyfile(source / name, path)
        print(name, digest)

if __name__ == "__main__":
    main()
