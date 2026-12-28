from pathlib import Path

from playgrad.coverage import assemble, inventory_rows, write_report
from playgrad.files import read


def test_scope_and_missing(tmp_path):
    ids = inventory_rows(read("locks/inventory.json"))
    missing = assemble(tmp_path)
    assert set(ids) == set(missing["missing_local"])
    assert not any(missing["count"].values())
    assert len(ids) == 90


def test_measures_remain_distinct(tmp_path):
    report = write_report(tmp_path/"panel")
    assert report == read(tmp_path/"panel.json")
    assert report["count"]["snapshots"] == 900
    assert report["count"]["kinetix_long"] == 74
    car = report["tasks"]["kinetix/s/h2_one_wheel_car"]
    assert car["smooth"] is None and car["contact"]["passed"]
    assert report["count"]["cpu_fd"] == 74
    assert 0 < report["count"]["windows"] <= report["count"]["probe"]
    assert car["cpu_fd"]["horizons"] == [1,4,8,16] and not car["cpu_fd"]["adjoint"]
    assert car["probe"]["gradient_check"]
    assert car["training"]["native"]["trained"]["successes"] == 33
    assert report["tasks"]["kinetix/l/pr"]["long"]["status"] == "outside_gate"
    assert report["tasks"]["player1/base_3d_aim"]["short_passed"] == 32
