from hashlib import sha256
import importlib.util
from pathlib import Path


path = Path(__file__).resolve().parents[1] / "scripts/retarget_schedule.py"
spec = importlib.util.spec_from_file_location("retarget_schedule", path)
schedule = importlib.util.module_from_spec(spec)
spec.loader.exec_module(schedule)


def test_rebalance_preserves_publications_and_every_unseen_prefetched_source():
    parts = {n:dict(workers=3, sources=[f"{n}-{i:03d}" for i in range(180)]) for n in ("slow", "fast")}
    previous = dict(inventory_sha256="inventory", nodes=parts)
    census = {s:[i % 6 * 5, 1] for p in parts.values() for i,s in enumerate(p["sources"])}
    completed = {p["sources"][i] for p in parts.values() for i in (0, 3, 11, 73, 170)}
    open_dirs = {p["sources"][i] for p in parts.values() for i in (7, 39, 97, 150)}
    occupied = completed | open_dirs
    rates = {"slow":1., "fast":2.}
    revised, plan = schedule.build(previous, "before", census, occupied, completed, rates, {"slow":{}, "fast":{}})
    original = {s:n for n,p in parts.items() for s in p["sources"]}
    assigned = {s:n for n,p in revised["nodes"].items() for s in p["sources"]}
    assert assigned.keys() == original.keys()
    assert sum(len(p["sources"]) for p in revised["nodes"].values()) == len(original)
    assert plan["assignment_sha256"] == sha256(schedule.encoded(revised)).hexdigest()
    assert all(assigned[s] == original[s] for s in occupied)
    safe = set().union(*(schedule.unopened_lower_queue(p["sources"], occupied, p["workers"]) for p in parts.values()))
    assert plan["transfers"]
    for move in plan["transfers"]:
        assert move["source"] in safe and move["previous_node"] == "slow" and move["node"] == "fast"
    for n, part in parts.items():
        # The previous pool may have submitted either upper-half work or a lower-half
        # prefix, including twice its worker count still waiting to open a directory.
        ordered = sorted(part["sources"])
        lower = [s for s in ordered[:len(ordered)//2] if s not in occupied]
        protected = (set(lower[:2*part["workers"]]) | set(ordered[len(ordered)//2:]) | occupied) & set(ordered)
        assert protected.isdisjoint(safe)
        assert all(assigned[s] == n for s in protected)
    for n, node_plan in plan["nodes"].items():
        assert set(node_plan["order"]) == set(revised["nodes"][n]["sources"])
        assert len(node_plan["order"]) == len(set(node_plan["order"]))
        assert set(node_plan["safe_during_handover"]) <= safe
    before, after = (revised["rebalance"][k] for k in ("remaining_hours_before", "remaining_hours_after"))
    assert max(after.values()) < max(before.values())
