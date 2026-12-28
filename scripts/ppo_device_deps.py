"""Fetch an immutable, pure Python FlatBuffers wheel for JAX export only."""
import hashlib
from pathlib import Path
import sys
import urllib.request

WHEEL = "flatbuffers-25.12.19-py2.py3-none-any.whl"
DIGEST = "7634f50c427838bb021c2d66a3d1168e9d199b0607e6329399f04846d42e20b4"
URL = "https://files.pythonhosted.org/packages/e8/2d/d2a548598be01649e2d46231d151a6c56d10b964d94043a335ae56ea2d92/" + WHEEL


def ensure(root, download=False):
    path = Path(root)/WHEEL
    if not path.exists() and download:
        with urllib.request.urlopen(URL, timeout=30) as stream:
            data = stream.read(30000)
        if hashlib.sha256(data).hexdigest() != DIGEST:
            raise ValueError("Unexpected FlatBuffers wheel")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("FlatBuffers wheel failed verification")
    sys.path.insert(0, str(path.resolve()))


if __name__ == "__main__":
    ensure(sys.argv[1], download=True)
