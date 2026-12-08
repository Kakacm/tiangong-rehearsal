from dataclasses import dataclass


@dataclass(frozen=True)
class Binding:
    keyframe: int
    progress: tuple[float, float]
    done: tuple[float, float]
    has_subtask: bool


def bind_subtask(anchor_ns, frame_ns, occurrences, first_frame=0, done_ns=100_000_000):
    """Use the frame boundaries published by annotations.bind_occurrences (exclusive end)."""
    first, last = int(frame_ns[0]), int(frame_ns[-1])
    if not first <= anchor_ns <= last:
        raise ValueError("Anchor outside episode")
    target, start, active = len(frame_ns) - 1, first, False
    previous_stop = 0
    for seg in occurrences:
        if seg["kind"] != "subtask" or seg["boundary_frame"] is None:
            continue
        a, b = seg["start_frame"] - first_frame, seg["end_frame_exclusive"] - first_frame
        if not previous_stop <= a < b <= len(frame_ns) or seg["boundary_frame"] - first_frame != b - 1:
            raise ValueError("Invalid or overlapping subtask frame bounds")
        previous_stop = b
        if int(frame_ns[a]) <= anchor_ns and (b == len(frame_ns) or anchor_ns < int(frame_ns[b])):
            target, start, active = b - 1, int(frame_ns[a]), True
    if previous_stop and not active:
        raise ValueError("Anchor outside annotated subtask intervals")
    end = int(frame_ns[target])

    def progress(a, b):
        return min(1.0, max(0.0, (anchor_ns - a) / max(1, b - a)))

    return Binding(
        target,
        (progress(start, end), progress(first, last)),
        (float(end - anchor_ns <= done_ns), float(last - anchor_ns <= done_ns)),
        active,
    )
