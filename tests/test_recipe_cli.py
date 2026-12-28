import pytest
from playgrad.__main__ import parser, training_command, THRUST, TASKS, LEVELS


def command(task,*options):
    return training_command(parser().parse_args(["train","--task",task,"--out","out",*options]))


def test_local_ppo_coverage():
    for task in (*TASKS,*LEVELS,"player1/all"):
        cmd=command(task,"--method","ppo")
        assert cmd.count("--worker")==1
        assert cmd[2]=="scripts."+("level" if task.startswith("kinetix/") else "player")+"_epoch"
        if task=="player1/all":
            assert "--task" not in cmd
        else:
            assert cmd[-2:]==["--task",task]


def test_keep_existing_pilot_commands():
    assert command(THRUST)==["bash","scripts/session.sh","thrust","90","out"]
    with pytest.raises(ValueError):
        command("player1/all","--method","pilot")
    with pytest.raises(ValueError):
        command(THRUST,"--seed","-1")


def test_native_kinetix_policy_checks():
    from pathlib import Path
    from playgrad.files import read, sha
    root=Path("reports/level-epochs")
    original=read(root/"original.json")
    assert sha(root/"evaluation.json")==original["training_sha256"]
    assert sha("reference/level_epoch.py")==original["evaluator_sha256"]
    rows=original["levels"]
    assert set(rows)=={THRUST,*LEVELS}
    assert len(rows)==original["count"]==74
    assert sum(row["original"]["event"]==row["cpu"]["event"] for row in rows.values())==original["same_outcome"]
    for task,row in rows.items():
        assert row["opening_action_error"]<=1.e-4
        assert sha(root/task/"ckpt/actor_000008.npz")==row["actor_sha256"]
        for field in ("original","cpu"):
            event,steps=row[field]["event"],row[field]["steps"]
            assert event in (-1,0,1) and 1<=steps<=256
            assert event!=0 or steps==256
