import os
from heapq import heappop, heappush

# Dijkstra once per distinct query source, stopping as soon as that
# source's targets are all settled. Distances are exact Python ints
# (path weights can pass 2**53). Heap entries pack (distance, node) into
# a single int, (dist << 15) | node (N <= 25000 < 2**15), so heap
# comparisons never build or compare tuples. Per-source state uses stamp
# arrays, so no O(N) list is rebuilt per source. When zero-weight edges
# are common (more than a tenth of all edges), they are settled
# immediately at the popped distance instead of through the heap: a node
# reached from a settled node by a zero edge has that same minimal
# distance, so it never needs a heap entry (a zero closure, done
# iteratively with one stack list reused per source).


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
    zero_count = 0
    us = nums[3:3 + 3 * m:3]
    vs = nums[4:3 + 3 * m:3]
    ws = nums[5:3 + 3 * m:3]
    for u, v, w in zip(us, vs, ws):
        if w == 0:
            zero_count += 1
        adj[u].append((v, w))
    # Zero closure pays only when zero edges are common: settling a node
    # reached by a zero edge without a heap entry saves a push/pop, but
    # the per-edge zero test costs on every relaxation. The ties test has
    # about a third of its edges at weight 0; the practice test almost none.
    use_zero = zero_count > m // 10

    # Group queries by source. tgt_idx[t] holds the list of query indices
    # asking for target t from the current source (None otherwise).
    by_src = {}
    idx = 3 + 3 * m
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
        heap = [s]  # key for (0, s) is (0 << 15) | s
        stack = []
        if use_zero:
            while heap:
                key = pop(heap)
                u = key & 32767
                du = key >> 15
                if done[u] == cur:
                    continue
                # Settle u and its whole zero-weight closure, all at du.
                stack.append(u)
                while stack:
                    x = stack.pop()
                    if done[x] == cur:
                        continue
                    done[x] = cur
                    hit = tgt_idx[x]
                    if hit is not None:
                        for qi in hit:
                            ans[qi] = du
                        remaining -= 1
                        if remaining == 0:
                            break
                    for v, w in adj[x]:
                        if w == 0:
                            if done[v] == cur:
                                continue
                            if mark[v] != cur:
                                mark[v] = cur
                                dist[v] = du
                                stack.append(v)
                            elif du < dist[v]:
                                dist[v] = du
                                stack.append(v)
                            elif du == dist[v]:
                                stack.append(v)
                        else:
                            nd = du + w
                            if mark[v] != cur:
                                mark[v] = cur
                                dist[v] = nd
                                push(heap, (nd << 15) | v)
                            elif nd < dist[v]:
                                dist[v] = nd
                                push(heap, (nd << 15) | v)
                if remaining == 0:
                    break
        else:
            while heap:
                key = pop(heap)
                u = key & 32767
                du = key >> 15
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
                        mark[v] = cur
                        dist[v] = nd
                        push(heap, (nd << 15) | v)
                    elif nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd << 15) | v)
        for t in targets:
            tgt_idx[t] = None

    with open("/output/" + stem + ".out", "w") as f:
        f.write("\n".join(map(str, ans)) + "\n")


if __name__ == "__main__":
    main()
