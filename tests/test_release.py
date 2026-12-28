from pathlib import Path
from playgrad.files import read
from playgrad.release import report


def test_incomplete_release_fails_with_evidence(tmp_path):
    out = tmp_path/"release"
    assert not report(tmp_path,out)
    result=read(out.with_suffix(".json"))
    assert not result["qualified"]
    assert len(result["coverage"]["tasks"])==90
    assert result["checks"]["local_inventory"]
    assert not result["checks"]["long_play"]
    assert set(result["hypotheses"])=={f"H{i}" for i in range(1,7)}
    assert all(x["verdict"]=="inconclusive" for x in result["hypotheses"].values())
    assert len(result["pilots"])==3
    assert sorted(r["trained"] for r in result["pilots"])==[0,11,12]
    assert result["billing"]["failures"]
    assert not result["missing"]
    assert Path(str(out)+".md").is_file()



def test_cpu_passes_are_separate_from_release():
    from playgrad.release import evidence
    result=evidence(Path("runs"),Path("reports"))
    checks=result["checks"]
    for key in ("local_cpu_actors","cpu_actor_replay","player_policy_replay","cpu_recipe_deadlines",
                "mixed_cpu_epoch","symbolic_resets","authored_scenes","recorded_device_fields","matched_fork_budget"):
        assert checks[key], key
    assert checks["specialist_replay"]
    policies = list(result["specialists"].values())
    assert len(policies) == 6
    assert sum(v["decisions"] for v in policies) == 14814
    assert sum(len(v["named"]["retained"]) for v in policies) == 4
    assert checks["gpu_probes"] and checks["gpu_recorded_rules"]
    assert not checks["gpu_binding_sensitivity"]
    assert checks["gpu_window_coverage"] and not checks["gpu_window_sensitivity"]
    assert result["diagnostics"]["device"]["decisions"] == 19646
    assert not checks["motion"] and checks["planar_motion"]
    # Retain the failed pilot even though the larger locked panel passes.
    assert sum(sum(v.values()) for v in result["diagnostics"]["procedural_pilot"].values()) == 3
    assert checks["procedural_solvability"]
    assert result["diagnostics"]["expanded"]["intervals_within_tolerance"] == 5
    assert result["diagnostics"]["cpu_actors"]["same_outcome"]==71
    assert result["diagnostics"]["player_actor"]["result_matches"]==384
    assert result["diagnostics"]["scored_decisions"]==1248


def test_native_time_and_entity_replay():
    from playgrad.release import evidence
    result=evidence(Path("runs"),Path("reports"))
    assert result["checks"]["entity_training_replay"]
    assert result["checks"]["player_duration"]
    assert result["checks"]["player_input_semantics"]
    assert result["checks"]["player_validation_reasons"]
    assert result["checks"]["player_exception_types"]
    assert result["checks"]["player_gym_compatibility"]
    assert [row["validation"] for row in result["diagnostics"]["h4_selected"]] == [
        100,58,32,100,35,41,49,45,38]
    assert result["diagnostics"]["exception_differences"] == 0
    assert result["diagnostics"]["standalone_exception_differences"] == 6
    assert result["diagnostics"]["actor_events"]==35
    assert result["diagnostics"]["actor_timing"]==27


def test_public_extension_and_follow_up():
    from playgrad.release import evidence
    result = evidence(Path("runs"),Path("reports"))
    assert result["checks"]["edge_extension"]
    assert result["checks"]["refined_panel"]
    assert result["diagnostics"]["refined"]["remaining"] == ["m/h19_thrust_left_very_easy"]
    assert len(result["long"]["interval_unresolved"]) == 9


def test_retained_transfer_and_control_outcomes():
    from playgrad.release import evidence
    result = evidence(Path("runs"),Path("reports"))
    d = result["diagnostics"]
    assert len(d["positive_controls"]) == 8 and len(d["missing_examples"]) == 24
    assert d["projected"]["4"]["improved"] == 400
    assert d["projected"]["16"]["worse"] == 69
    assert result["visuals"]["adaptation"]["wins"] == {"shared":17,"scratch":0}


def test_default_errors_are_compared_to_the_browser_by_input():
    from playgrad.files import sha
    from playgrad.release import default_player_errors

    folder = Path("reports/player-inputs")
    default, gym = (read(folder / name) for name in ("default.json", "compatibility.json"))
    original = sha(folder / "compatibility.json")
    assert default_player_errors(default, gym, original)
    assert not default_player_errors(default, gym, "stale")
    default["comparisons"][-1]["local_binding"] = "builtins"
    assert not default_player_errors(default, gym, original)
