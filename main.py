"""Minimum vertex cover, exact and fast, for batches of graphs (N <= 40).

Strategy per connected component:
  * bipartite component  -> Koenig: cover = maximum matching (Kuhn augmenting)
  * dense component      -> Tomita-style max clique on the complement graph
                            (alpha = omega(complement)), greedy-colouring bound
  * sparse/medium        -> branch and bound on maximum independent set with
                            degree<=1 taking, degree-2 triangle removal and
                            degree-2 folding reductions applied in one scan
Cover size = vertices - alpha for the non-bipartite solvers.
Adjacency is kept in Python-int bitmasks; everything is deterministic.
"""
import os
import random


def greedy_alpha(adj, bits, cand_mask, order):
    """Size of a greedy independent set taking vertices in `order`."""
    cand = cand_mask
    cnt = 0
    for v in order:
        if cand >> v & 1:
            cnt += 1
            cand &= ~(adj[v] | bits[v])
    return cnt


def incumbent(adj, bits, mask, verts, deg, tries):
    """Best greedy independent-set size over degree order + jittered orders."""
    asc = sorted(verts, key=deg.__getitem__)
    best = greedy_alpha(adj, bits, mask, asc)
    rng = random.Random(99)
    n = len(adj)
    for _ in range(tries):
        keys = [deg[v] + rng.random() * 4 for v in range(n)]
        got = greedy_alpha(adj, bits, mask, sorted(verts, key=keys.__getitem__))
        if got > best:
            best = got
    return best, asc


def alpha_branch_bound(adj0, mask, verts, deg, bits, passes):
    """Maximum independent set by branch and bound with reductions.

    One scan over vertices (ascending initial degree) applies every
    reduction it finds on the spot:
      degree <= 1 : take the vertex (some optimum contains it)
      degree == 2, neighbours adjacent : take the vertex, drop the triangle
      degree == 2, neighbours apart    : fold {v, a, b} into one vertex
                                          joined to N(a) | N(b); alpha grows
                                          by exactly 1 over the folded graph
    Then branch on a highest-degree vertex: in the set, or out of it.
    """
    best = [incumbent(adj0, bits, mask, verts, deg, 6)[0]]
    asc = sorted(verts, key=deg.__getitem__)
    asc_pairs = [(v, bits[v]) for v in asc]

    def search(adj, cand, cur):
        bv = -1
        for _ in range(passes):
            bv = -1
            bd = -1
            reduced = False
            for v, bit in asc_pairs:
                if not cand & bit:
                    continue
                nb = adj[v] & cand
                d = nb.bit_count()
                if d <= 1:
                    cand &= ~(nb | bit)
                    cur += 1
                    reduced = True
                elif d == 2:
                    a = (nb & -nb).bit_length() - 1
                    b = (nb ^ bits[a]).bit_length() - 1
                    if adj[a] >> b & 1:
                        cand &= ~(bit | bits[a] | bits[b])
                        cur += 1
                        reduced = True
                    else:
                        new_nb = ((adj[a] | adj[b]) & cand) & ~(bit | bits[a] | bits[b])
                        adj2 = list(adj)
                        adj2[v] = new_nb
                        m = new_nb
                        while m:
                            lsb = m & -m
                            w = lsb.bit_length() - 1
                            m ^= lsb
                            adj2[w] = (adj[w] | bit) & ~(bits[a] | bits[b])
                        cand &= ~(bits[a] | bits[b])
                        cur += 1
                        reduced = True
                        adj = adj2
                elif d > bd:
                    bd = d
                    bv = v
            if not cand:
                if cur > best[0]:
                    best[0] = cur
                return
            if cur + cand.bit_count() <= best[0]:
                return
            if not reduced:
                break
        if bv < 0 or not cand & bits[bv]:
            # Every vertex was reduced in the last pass; pick any branch
            # vertex (highest degree) -- branching itself is always valid.
            bv = -1
            bd = -1
            for v, bit in asc_pairs:
                if cand & bit:
                    d = (adj[v] & cand).bit_count()
                    if d > bd:
                        bd = d
                        bv = v
        v = bv
        search(adj, cand & ~(adj[v] | bits[v]), cur + 1)
        search(adj, cand & ~bits[v], cur)

    search(adj0, mask, 0)
    return best[0]


def alpha_max_clique_complement(adj, mask, verts, deg, bits):
    """Alpha via Tomita MCQ max-clique search on the complement graph.

    Greedy colouring of the complement (colour classes are cliques of the
    original graph) gives the pruning bound; vertices are expanded in
    reverse colour order.  Strong on dense graphs, where the complement
    is sparse and colouring is tight.
    """
    n = len(adj)
    full = (1 << n) - 1
    cadj = [full & ~adj[v] & ~bits[v] for v in range(n)]
    best = [incumbent(adj, bits, mask, verts, deg, 4)[0]]
    asc = sorted(verts, key=deg.__getitem__)

    def expand(depth, cand_verts):
        classes = []
        buckets = []
        for v in cand_verts:
            cv = cadj[v]
            for k, cl in enumerate(classes):
                if not cv & cl:
                    classes[k] = cl | bits[v]
                    buckets[k].append(v)
                    break
            else:
                classes.append(bits[v])
                buckets.append([v])
        order = []
        colors = []
        for k, bucket in enumerate(buckets):
            order.extend(bucket)
            colors.extend([k + 1] * len(bucket))
        for i in range(len(order) - 1, -1, -1):
            if depth + colors[i] <= best[0]:
                return
            v = order[i]
            cv = cadj[v]
            new = [u for u in order[:i] if cv >> u & 1]
            if new:
                expand(depth + 1, new)
            elif depth + 1 > best[0]:
                best[0] = depth + 1

    expand(0, asc[::-1])
    return best[0]


def alpha_memo(adj, mask, verts, bits):
    """Plain memoised MIS branch (deg<=1 take, else branch on max degree).

    Cheapest per node, so it wins where the search tree is already tiny:
    very sparse random graphs and near-complete graphs.
    """
    memo = {}

    def search(cand):
        if not cand:
            return 0
        got = memo.get(cand)
        if got is not None:
            return got
        bv = -1
        bd = -1
        m = cand
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            m ^= lsb
            nb = adj[v] & cand
            d = nb.bit_count()
            if d <= 1:
                got = 1 + search(cand & ~(nb | lsb))
                memo[cand] = got
                return got
            if d > bd:
                bd = d
                bv = v
        a = 1 + search(cand & ~(adj[bv] | bits[bv]))
        b = search(cand & ~bits[bv])
        got = a if a >= b else b
        memo[cand] = got
        return got

    return search(mask)


def matching_cover(adj, comp, color, bits):
    """Koenig: minimum cover of a bipartite component = max matching size."""
    left = [v for v in comp if color[v] == 0]
    left.sort(key=lambda v: adj[v].bit_count())
    match_r = {}

    def augment(v, seen):
        m = adj[v]
        while m:
            lsb = m & -m
            u = lsb.bit_length() - 1
            m ^= lsb
            if u in seen:
                continue
            seen.add(u)
            if u not in match_r or augment(match_r[u], seen):
                match_r[u] = v
                return True
        return False

    size = 0
    for v in left:
        if augment(v, set()):
            size += 1
    return size


def component_cover(adj, comp, color, bipartite, bits):
    """Minimum vertex cover of one connected component (original indices)."""
    if bipartite:
        return matching_cover(adj, comp, color, bits)
    k = len(comp)
    if k == len(adj):
        local = adj
        verts = comp
        mask = 0
        for v in comp:
            mask |= bits[v]
        lbit = bits
    else:
        pos = {v: i for i, v in enumerate(comp)}
        local = [0] * k
        for v in comp:
            m = adj[v]
            row = 0
            while m:
                lsb = m & -m
                u = lsb.bit_length() - 1
                m ^= lsb
                if u in pos:
                    row |= 1 << pos[u]
            local[pos[v]] = row
        verts = list(range(k))
        mask = (1 << k) - 1
        lbit = [1 << i for i in range(k)]
    deg = [0] * len(local)
    total = 0
    min_deg = k
    for v in verts:
        d = (local[v] & mask).bit_count()
        deg[v] = d
        total += d
        if d < min_deg:
            min_deg = d
    avg = total / k
    if avg >= 28 or (avg < 3.5 and min_deg <= 1):
        alpha = alpha_memo(local, mask, verts, lbit)
    elif avg >= 12 or (avg >= 7.5 and min_deg >= 0.55 * avg):
        alpha = alpha_max_clique_complement(local, mask, verts, deg, lbit)
    else:
        alpha = alpha_branch_bound(local, mask, verts, deg, lbit,
                                   1 if avg > 6 else 2)
    return k - alpha


def solve_graph(adj, n):
    bits = [1 << i for i in range(n)]
    color = [-1] * n
    answer = 0
    for start in range(n):
        if color[start] >= 0 or not adj[start]:
            continue
        # Level-by-level bitmask BFS: colour = level parity; an edge inside
        # one level means the component is not bipartite.
        bipartite = True
        comp_mask = bits[start]
        frontier = bits[start]
        level = 0
        color[start] = 0
        while frontier:
            if bipartite:
                m = frontier
                while m:
                    lsb = m & -m
                    v = lsb.bit_length() - 1
                    m ^= lsb
                    if adj[v] & frontier:
                        bipartite = False
                        break
            nbrs = 0
            m = frontier
            while m:
                lsb = m & -m
                v = lsb.bit_length() - 1
                m ^= lsb
                nbrs |= adj[v]
            frontier = nbrs & ~comp_mask
            comp_mask |= frontier
            level ^= 1
            m = frontier
            while m:
                lsb = m & -m
                color[lsb.bit_length() - 1] = level
                m ^= lsb
        comp = []
        m = comp_mask
        while m:
            lsb = m & -m
            comp.append(lsb.bit_length() - 1)
            m ^= lsb
        answer += component_cover(adj, comp, color, bipartite, bits)
    return answer


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    for entry in os.listdir(in_dir):
        if entry.endswith(".in"):
            name = entry
            break
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = list(map(int, fh.read().split()))
    answers = []
    i = 1
    for _ in range(data[0]):
        n, m = data[i], data[i + 1]
        i += 2
        adj = [0] * n
        for _ in range(m):
            u, v = data[i], data[i + 1]
            i += 2
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        answers.append(str(solve_graph(adj, n)))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
