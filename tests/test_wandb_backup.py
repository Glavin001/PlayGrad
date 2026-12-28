import subprocess
from pathlib import Path

import pytest

from scripts.wandb_backup import check_access, manifest, pack, signature, verify_bundle


def example(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = Path("reports/local/training.json")
    path.parent.mkdir(parents=True)
    path.write_text('{"steps":3}')
    return {
        "id": "pilot-one",
        "group": "exploratory",
        "job_type": "train",
        "summary": {},
        "config": {},
        "history": [{"update": 1}],
        "files": [path],
    }


def test_bundle_digest_and_tamper(tmp_path, monkeypatch):
    item = example(tmp_path, monkeypatch)
    meta = manifest(item)
    digest = signature(meta)
    file = tmp_path / "sample.zip"
    pack(item, meta, file)
    assert verify_bundle(file, digest) == 1
    with pytest.raises(ValueError, match="contents"):
        verify_bundle(file, "0" * 64)
    item["files"][0].write_text("new data")
    with pytest.raises(ValueError, match="changed"):
        pack(item, meta, tmp_path / "new.zip")


def test_reject_other_paths_and_secrets(tmp_path, monkeypatch):
    item = example(tmp_path, monkeypatch)
    path = item["files"][0]
    path.write_text('{"password":"private-test-value"}')
    with pytest.raises(ValueError, match="sensitive"):
        manifest(item)
    path.unlink()
    path.symlink_to(Path("/etc/passwd"))
    with pytest.raises(ValueError, match="Rejected"):
        manifest(item)
    for name in (
        "reports/../other.npz",
        "reports/app.json",
        "scripts/file.py",
        "runs/other.json",
    ):
        with pytest.raises(ValueError, match="Rejected"):
            manifest(dict(item, files=[Path(name)]))


def test_private_project_required(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr("scripts.wandb_backup.ENTITY", "test-owner")
    from scripts.wandb_backup import ENTITY, PROJECT

    response = {
        "project": {"name": PROJECT, "entity": {"name": ENTITY}, "access": "PRIVATE"}
    }
    api = SimpleNamespace(
        viewer=SimpleNamespace(username=ENTITY),
        _service_api=SimpleNamespace(execute_graphql=lambda *_: response),
    )
    check_access(api)
    response["project"]["access"] = "PUBLIC"
    with pytest.raises(ValueError, match="private"):
        check_access(api)


@pytest.mark.parametrize(
    "mode,disabled,exit_code,expected",
    [
        ("--execute", False, 0, True),
        ("--recover", False, 0, True),
        ("--execute", False, 1, True),
        ("--execute", True, 0, False),
        ("", False, 0, False),
    ],
)
def test_modal_host_hook(tmp_path, mode, disabled, exit_code, expected):
    import os
    import shutil

    (tmp_path / "scripts").mkdir()
    shutil.copy("scripts/modal.sh", tmp_path / "scripts")
    fake = tmp_path / "docker"
    fake.write_text("""#!/bin/bash
[[ -z ${WANDB_API_KEY:-} ]] || exit 22
mkdir -p runs/modal-ledger/example
touch runs/modal-ledger/example/receipt.json
exit "$TRAIN_EXIT"
""")
    fake.chmod(0o755)
    (tmp_path / "scripts/wandb.sh").write_text("""#!/bin/bash
[[ $WANDB_API_KEY == placeholder ]] || exit 22
echo "$@" > uploaded
exit 7
""")
    env = dict(
        os.environ,
        PATH=str(tmp_path) + ":" + os.environ["PATH"],
        WANDB_API_KEY="placeholder",
        TRAIN_EXIT=str(exit_code),
        PLAYGRAD_WANDB=str(int(not disabled)),
    )
    result = subprocess.run(
        ["bash", "scripts/modal.sh", "folder", "plan", mode, "--id", "example"],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == exit_code
    assert (tmp_path / "uploaded").exists() == expected
    if expected:
        assert (tmp_path / "uploaded").read_text().strip() == "--ledger example --sync"
        assert "backup pending" in result.stderr
