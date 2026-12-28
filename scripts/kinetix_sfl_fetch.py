"""Fetch two pinned data-only public checkpoints. Require SHA-256 before use."""
from hashlib import sha256
from pathlib import Path
import urllib.request

REPO = "mbeukman/Kinetix-Checkpoints"
REVISION = "ed6b67513ef78fbf86d6fdb424a8ff590eceecb2"
ROOT = Path("runs/kinetix-sfl")
HASHES = {
    "sfl-paper": {
        "config.json": "830083e94b10f2afbf9cb9fb4794035c523de1e268dcb663c8e78743a28d99b4",
        "params.safetensors": "b8c900433434c8f9f30492e888778bfa6fc96b09cdfdf3a78085c0abf21f4ff6",
    },
    "sfl-1m-envs": {
        "config.json": "4db2acd6bd52275dba2475983b63b8bfd879b2a6c25693df4448552a4849cadd",
        "params.safetensors": "6dc777ce6935c29828a9898a669ce23629cee016c48b0145d4f44988cfd05646",
    },
}


def checkpoint(name, fetch=False):
    folder = ROOT / name
    for filename, digest in HASHES[name].items():
        path = folder / filename
        if not path.exists() and fetch:
            url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}/{filename}"
            with urllib.request.urlopen(url, timeout=60) as stream:
                data = stream.read(4_000_000)
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"Invalid download {path}")
            folder.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checkpoint hash mismatch {path}")
    return folder


if __name__ == "__main__":
    for agent in HASHES:
        print(checkpoint(agent, fetch=True), flush=True)
