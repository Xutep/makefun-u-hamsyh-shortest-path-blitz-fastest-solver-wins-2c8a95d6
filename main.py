"""Single-source shortest path solver.

Reads one case from /input/<id>.in (the only file in /input) and writes
one answer per query to /output/<id>.out. The sandbox may redirect those
directories through MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR, which take
precedence when set. Falls back to stdin/stdout when no input file exists
(local testing only; grading always mounts an input file).

Method: Dijkstra with a binary heap, once per distinct query source,
stopping as soon as every target asked from that source is settled.
Edges are stored in CSR form (flat offset/to/weight arrays) for a tight
inner loop. All arithmetic is exact integer arithmetic.
"""

import os
import sys
from heapq import heappop, heappush

INF = 1 << 62


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    it = iter(nums)
    n = next(it)
    m = next(it)
    q = next(it)

    # --- Build CSR adjacency: out-degree count, prefix sums, fill. ---
    outdeg = [0] * n
    us = [0] * m
    vs = [0] * m
    ws = [0] * m
    for i in range(m):
        u = next(it)
        v = next(it)
        w = next(it)
        us[i] = u
        vs[i] = v
        ws[i] = w
        outdeg[u] += 1

    start = [0] * (n + 1)
    acc = 0
    for u in range(n):
        acc += outdeg[u]
        start[u + 1] = acc
    to = [0] * m
    wt = [0] * m
    cursor = start[:-1][:]
    for i in range(m):
        u = us[i]
        pos = cursor[u]
        cursor[u] = pos + 1
        to[pos] = vs[i]
        wt[pos] = ws[i]

    # --- Group queries by source, dedupe identical (source, target). ---
    # answers[i] holds the answer string for query i.
    answers = [""] * q
    by_src = {}
    for qi in range(q):
        s = next(it)
        t = next(it)
        if s == t:
            answers[qi] = "0"
            continue
        lst = by_src.get(s)
        if lst is None:
            by_src[s] = [(qi, t)]
        else:
            lst.append((qi, t))

    if not by_src:
        return "\n".join(answers) + "\n"

    # Fast path: no edges at all -> every remaining query is unreachable.
    if m == 0:
        for lst in by_src.values():
            for qi, _t in lst:
                answers[qi] = "-1"
        return "\n".join(answers) + "\n"

    # --- One Dijkstra per distinct source. ---
    for s, lst in by_src.items():
        # Dedupe targets for this source, keep query indices per target.
        per_target = {}
        for qi, t in lst:
            idxs = per_target.get(t)
            if idxs is None:
                per_target[t] = [qi]
            else:
                idxs.append(qi)
        need = len(per_target)
        if need == 0:
            continue
        # A source with no outgoing edge reaches nothing.
        if start[s] == start[s + 1]:
            for idxs in per_target.values():
                for qi in idxs:
                    answers[qi] = "-1"
            continue

        dist = [INF] * n
        dist[s] = 0
        heap = [(0, s)]
        push = heappush
        pop = heappop
        while heap and need:
            d, u = pop(heap)
            if d != dist[u]:
                continue
            idxs = per_target.get(u)
            if idxs is not None:
                ds = str(d)
                for qi in idxs:
                    answers[qi] = ds
                need -= 1
                if need == 0:
                    break
                # Do not re-check this target again.
                del per_target[u]
            lo = start[u]
            hi = start[u + 1]
            for ei in range(lo, hi):
                v = to[ei]
                nd = d + wt[ei]
                if nd < dist[v]:
                    dist[v] = nd
                    push(heap, (nd, v))
        if need:
            for idxs in per_target.values():
                for qi in idxs:
                    answers[qi] = "-1"

    return "\n".join(answers) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    in_path = None
    out_path = None
    try:
        names = os.listdir(in_dir)
    except OSError:
        names = []
    for name in names:
        if name.endswith(".in"):
            in_path = os.path.join(in_dir, name)
            out_path = os.path.join(out_dir, name[:-3] + ".out")
            break
    if in_path is None:
        data = sys.stdin.buffer.read()
        sys.stdout.write(solve(data))
        return
    with open(in_path, "rb") as f:
        data = f.read()
    result = solve(data)
    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w") as f:
        f.write(result)


if __name__ == "__main__":
    main()
