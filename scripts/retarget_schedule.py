"""Rebalance the remaining corpus after the original four dispatchers have been stopped."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import math


def encoded(document):
    return (json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def unopened_lower_queue(sources, occupied, workers):
    # The first expanded pool queues the upper half in descending order during handover,
    # then appends its remaining lower half in ascending order. A submitted source either
    # has an output directory or is one of at most 2 * workers futures. Leave a second
    # full queue as a margin for publications during the directory snapshots.
    names = sorted(sources)
    lower = [s for s in names[:len(names)//2] if s not in occupied]
    return set(lower[4*workers+8:])


def dispatch_order(names, completed, frames):
    ranked = sorted(set(names)-completed, key=lambda s: (-frames[s], s))
    hard_count = (len(ranked)+5)//6
    longest = ranked[:hard_count]
    others = sorted(ranked[hard_count:], key=lambda s: sha256(("order/"+s).encode()).digest())
    order = []
    for i, name in enumerate(longest):
        order.append(name)
        order.extend(others[2*i:2*i+2])
    order.extend(sorted(others[2*hard_count:], key=lambda s: (-frames[s], s)))
    return order + sorted(set(names) & completed)


def build(previous, previous_digest, census, occupied, completed, rates, batches, applied_fraction=.8):
    nodes = previous["nodes"]
    frames = {s: counts[0] for s, counts in census.items()}
    if (not 0 < applied_fraction <= 1 or nodes.keys() != rates.keys() or nodes.keys() != batches.keys()
            or not all(math.isfinite(v) and v > 0 for v in rates.values())):
        raise ValueError("Invalid node throughput or balance fraction")
    ownership = {s:n for n,part in nodes.items() for s in part["sources"]}
    if (ownership.keys() != frames.keys() or len(ownership) != sum(len(p["sources"]) for p in nodes.values())
            or not completed <= occupied):
        raise ValueError("Incomplete inventory or inconsistent source snapshot")
    remaining = {n:sum(frames[s] for s in p["sources"] if s not in completed) for n,p in nodes.items()}
    target_seconds = sum(remaining.values()) / sum(rates.values())
    excess = {n:applied_fraction*(amount-rates[n]*target_seconds) for n,amount in remaining.items()}
    donors = sorted((n for n in nodes if excess[n] > 0), key=lambda n: -excess[n])
    receivers = sorted((n for n in nodes if excess[n] < 0), key=lambda n: excess[n])
    safe = {n:unopened_lower_queue(p["sources"], occupied, p["workers"]) for n,p in nodes.items()}
    valid_bridge = set().union(*safe.values())
    transfers = []
    delta = Counter()
    for donor in donors:
        candidates = sorted(safe[donor], key=lambda s: sha256(("move/"+s).encode()).digest())
        for receiver in receivers:
            for source in candidates:
                budget = min(excess[donor], -excess[receiver])
                if budget < 1:
                    break
                size = frames[source]
                if ownership[source] != donor or not 0 < size <= budget:
                    continue
                ownership[source] = receiver
                excess[donor] -= size
                excess[receiver] += size
                delta[donor] -= size
                delta[receiver] += size
                transfers.append(dict(source=source, previous_node=donor, node=receiver, candidate_frames=size))
    revised, schedule = {}, {}
    for n, part in nodes.items():
        names = sorted(s for s,destination in ownership.items() if destination == n)
        revised[n] = dict(part, sources=names, expected_retained_frames=sum(frames[s] for s in names))
        schedule[n] = dict(order=dispatch_order(names, completed, frames),
                           safe_during_handover=sorted(valid_bridge.intersection(names)), previous_batch=batches[n])
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    diagnostics = dict(previous_assignment_sha256=previous_digest, observed_frames_per_second=rates,
                       fraction_of_estimated_imbalance=applied_fraction, moved_sources=len(transfers),
                       moved_candidate_frames=sum(t["candidate_frames"] for t in transfers),
                       remaining_hours_before={n:remaining[n]/rates[n]/3600 for n in nodes},
                       remaining_hours_after={n:(remaining[n]+delta[n])/rates[n]/3600 for n in nodes})
    assignment = dict(previous, nodes=revised, rebalanced_utc=now, rebalance=diagnostics,
                      dispatch_schedule="dispatch-schedule.json")
    plan = dict(assignment_sha256=sha256(encoded(assignment)).hexdigest(), previous_assignment_sha256=previous_digest,
                created_utc=now, nodes=schedule, transfers=transfers)
    return assignment, plan
