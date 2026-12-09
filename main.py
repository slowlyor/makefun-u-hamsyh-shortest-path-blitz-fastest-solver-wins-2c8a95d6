import os
from heapq import heappop, heappush

# Dijkstra once per distinct query source, stopping as soon as that
# source's targets are all settled. Distances are exact Python ints
# (path weights can pass 2**53). Per-source state uses stamp arrays so
# no O(N) list is rebuilt for each source; the heap holds (dist, node).


def main():
    name = os.listdir("/input")[0]
    stem = name[:-3] if name.endswith(".in") else name.rsplit(".", 1)[0]
    with open("/input/" + name, "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    n = nums[0]
    m = nums[1]
    q = nums[2]

    ans = [-1] * q
    if m == 0:
        # No edges: only s == t is reachable, with distance 0.
        idx = 3
        for i in range(q):
            if nums[idx] == nums[idx + 1]:
                ans[i] = 0
            idx += 2
        with open("/output/" + stem + ".out", "w") as f:
            f.write("\n".join(map(str, ans)) + "\n")
        return

    adj = [[] for _ in range(n)]
    idx = 3
    for _ in range(m):
        u = nums[idx]
        v = nums[idx + 1]
        w = nums[idx + 2]
        idx += 3
        adj[u].append((v, w))

    # Group queries by source. tgt_idx[t] holds the list of query indices
    # asking for target t from the current source (None otherwise).
    by_src = {}
    for i in range(q):
        s = nums[idx]
        t = nums[idx + 1]
        idx += 2
        if s == t:
            ans[i] = 0
            continue
        d = by_src.get(s)
        if d is None:
            by_src[s] = {t: [i]}
        else:
            lst = d.get(t)
            if lst is None:
                d[t] = [i]
            else:
                lst.append(i)

    dist = [0] * n
    mark = [0] * n      # dist[v] valid for the current run iff mark[v] == cur
    done = [0] * n      # node settled in the current run iff done[v] == cur
    tgt_idx = [None] * n
    cur = 0
    pop = heappop
    push = heappush
    for s, targets in by_src.items():
        remaining = len(targets)
        cur += 1
        for t, lst in targets.items():
            tgt_idx[t] = lst
        dist[s] = 0
        mark[s] = cur
        heap = [(0, s)]
        while heap:
            du, u = pop(heap)
            if done[u] == cur:
                continue
            done[u] = cur
            hit = tgt_idx[u]
            if hit is not None:
                for qi in hit:
                    ans[qi] = du
                remaining -= 1
                if remaining == 0:
                    break
            for v, w in adj[u]:
                nd = du + w
                if mark[v] != cur:
                    dist[v] = nd
                    mark[v] = cur
                    push(heap, (nd, v))
                elif nd < dist[v]:
                    dist[v] = nd
                    push(heap, (nd, v))
        for t in targets:
            tgt_idx[t] = None

    with open("/output/" + stem + ".out", "w") as f:
        f.write("\n".join(map(str, ans)) + "\n")


if __name__ == "__main__":
    main()
