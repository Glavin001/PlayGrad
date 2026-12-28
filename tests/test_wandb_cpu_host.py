"""Exercise the host entrypoint offline. Both Docker and the uploader are test doubles."""

import os
import shutil
import subprocess

import pytest


@pytest.fixture
def invoke(tmp_path):
    root = tmp_path / "project"
    (root / "scripts").mkdir(parents=True)
    shutil.copy("gamebench", root)
    docker = tmp_path / "docker"
    docker.write_text("""#!/bin/bash
set -eu
[[ -z ${WANDB_API_KEY:-} ]]
printf '%s\\n' "$@" > docker-args
if [[ -n ${MAKE_RESULT:-} ]]; then
  mkdir -p "$MAKE_RESULT"
  touch "$MAKE_RESULT/terminal.json" "$MAKE_RESULT/evaluation.json"
fi
echo "local output"
exit "${TRAIN_EXIT:-0}"
""")
    docker.chmod(0o755)
    (root / "scripts/wandb.sh").write_text("""#!/bin/bash
set -eu
[[ -f docker-args && $WANDB_API_KEY == placeholder ]]
echo "upload message"
printf '%s\\n' "$@" > upload-args
exit "${UPLOAD_EXIT:-0}"
""")

    def run(*args, **env):
        result = subprocess.run(
            ["bash", "project/gamebench", *args],
            check=False,
            cwd=tmp_path,
            env={
                "PATH": f"{tmp_path}:{os.defpath}",
                "WANDB_API_KEY": "placeholder",
                **env,
            },
            text=True,
            capture_output=True,
        )
        assert result.stdout == "local output\n"
        assert "placeholder" not in result.stderr
        assert (root / "docker-args").read_text().splitlines() == [
            "compose",
            "run",
            "--rm",
            "dev",
            "gamebench",
            *args,
        ]
        calls = root / "upload-args"
        return result, calls.read_text().splitlines() if calls.exists() else []

    return run


@pytest.mark.parametrize(
    ("args", "folder"),
    [
        (
            ["train", "--task", "player1/all", "--out", "./runs/with space"],
            "runs/with space",
        ),
        (
            ["train", "--out=reports/experiment", "--task", "kinetix/m/arm_right"],
            "reports/experiment",
        ),
        (
            ["evaluate", "--run", "/work/runs/actor", "--runtime", "original"],
            "runs/actor",
        ),
        (["evaluate", "--runtime", "original", "--run=runs/actor"], "runs/actor"),
    ],
)
def test_only_one_local_result(invoke, args, folder):
    result, upload = invoke(*args, MAKE_RESULT=folder, PLAYGRAD_WANDB="1")
    assert result.returncode == 0
    assert "upload message" in result.stderr
    assert upload == ["--local-dir", folder, "--sync"]


@pytest.mark.parametrize(
    ("args", "env"),
    [
        (["train", "--out", "runs/actor"], {}),
        (["train", "--out", "runs/actor"], {"PLAYGRAD_WANDB": "0"}),
        (["train", "--out", "runs/actor", "--help"], {}),
        (
            [
                "evaluate",
                "--plan",
                "runs/frozen",
                "--split",
                "test",
                "--frozen",
                "--runtime",
                "original",
            ],
            {},
        ),
        (
            [
                "evaluate",
                "--run",
                "runs/actor",
                "--out",
                "runs/replay",
                "--runtime",
                "original",
            ],
            {},
        ),
        (["train", "--out", "/outside/runs/actor"], {}),
        (["train", "--out", "runs/../runs/actor"], {}),
        (["train", "--out", "runs/incomplete"], {}),
    ],
)
def test_skip_disabled_help_gpu_and_unknown_outputs(invoke, args, env):
    result, upload = invoke(*args, MAKE_RESULT="runs/actor", **env)
    assert result.returncode == 0 and not upload


def test_local_failure_is_preserved_without_using_a_stale_output(invoke):
    result, upload = invoke(
        "train", "--out", "runs/old", MAKE_RESULT="runs/old", TRAIN_EXIT="17"
    )
    assert result.returncode == 17 and not upload


def test_visible_retry_keeps_successful_training(invoke):
    result, upload = invoke(
        "train", "--out", "runs/ok", MAKE_RESULT="runs/ok", UPLOAD_EXIT="5", PLAYGRAD_WANDB="1"
    )
    assert result.returncode == 0 and upload
    assert "backup failed" in result.stderr
    assert "bash scripts/wandb.sh --local-dir runs/ok --sync" in result.stderr
