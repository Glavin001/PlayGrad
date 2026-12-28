"""When is the last part ready? A student sees times and has to work out which deliveries the assembly waits for, and which machine runs faster."""
import behaviorgrad as bg


@bg.rule
def batch_time(saw: bg.Real(5, 40, "s"), forge: bg.Real(5, 40, "s"), assembly: bg.Real(1, 10, "s"), rate: bg.Real(.5, 2), *,
               gate: bg.Choice("both", "either", "planks", "bolts"), machine: bg.Choice("sawmill", "forge")):
    if machine == "sawmill": saw = saw / rate
    else: forge = forge / rate
    if gate == "both": start = bg.max(sawmill=saw, forge=forge)
    elif gate == "either": start = bg.min(sawmill=saw, forge=forge)
    else: start = saw if gate == "planks" else forge
    bg.step(planks=saw, bolts=forge, start=start)
    return start + assembly
