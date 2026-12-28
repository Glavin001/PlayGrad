from pathlib import Path
import pytest

from playgrad.files import read
from scripts.rescore import stage


def test_receipt_only_replay(tmp_path):
    for name in ("native-wheel-001","native-arm-001","native-nablapo-001","native-shac-001","native-ppo-001"):
        source=Path("reports/modal")/name
        dest=tmp_path/name
        stage(source,dest)
        copied={str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file()}
        assert copied == {"receipt.json","reservation.json",*read(source/"receipt.json")["hashes"]}
        assert (source/"task/original.json").is_file()
        assert not (dest/"task/original.json").exists() and not (dest/"task/mujoco_cpu.json").exists()
        with pytest.raises(FileExistsError):
            stage(source,dest)
        (dest/"task/ckpt/actor_000000.npz").write_bytes(b"corrupt")
        with pytest.raises(ValueError,match="Unverified"):
            stage(dest,tmp_path/"invalid")
        assert not (tmp_path/"invalid").exists()
