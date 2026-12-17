import os
import sys

# Futoshiki solver: bitmask candidates + queue-driven propagation
# (singleton elimination, inequality bound trimming through empty cells,
# hidden singles in rows/columns) + MRV branching.
# Value v is bit (v-1) in a cell's candidate mask.

_CTX = {}


def _context(n):
    """Per-size tables: peers, units, cell->units, bound masks."""
    ctx = _CTX.get(n)
    if ctx is not None:
        return ctx
    nn = n * n
    peers = []
    units = []
    for r in range(n):
        units.append(tuple(range(r * n, r * n + n)))
    for c in range(n):
        units.append(tuple(range(c, nn, n)))
    cell_units = [None] * nn
    for i in range(nn):
        r, c = divmod(i, n)
        cell_units[i] = (r, n + c)
        peers.append(tuple(
            [r * n + cc for cc in range(n) if cc != c]
            + [rr * n + c for rr in range(n) if rr != r]
        ))
    full = (1 << n) - 1
    # below[k]: bits for values < k+1 ; above[k]: bits for values > k+1
    below = [(1 << k) - 1 for k in range(n + 1)]
    above = [full ^ ((1 << (k + 1)) - 1) for k in range(n)]
    dirty_masks = [(1 << cell_units[i][0]) | (1 << cell_units[i][1])
                   for i in range(nn)]
    ctx = (peers, units, dirty_masks, full, below, above)
    _CTX[n] = ctx
    return ctx


def _propagate(masks, stack, dirty, peers, units, dirty_masks, full, below,
               above, smaller, greater):
    """Propagate to fixpoint in place. stack: cells whose mask shrank.
    dirty: bitmask of units needing a hidden-single scan.
    smaller[i]: cells that must be < i ; greater[i]: cells that must be > i.
    Returns False on contradiction."""
    inq = 0
    for i in stack:
        inq |= 1 << i
    while True:
        while stack:
            i = stack.pop()
            inq &= ~(1 << i)
            m = masks[i]
            if m == 0:
                return False
            dirty |= dirty_masks[i]
            if m & (m - 1) == 0:
                # singleton: eliminate from row/column peers
                nmask = ~m
                for p in peers[i]:
                    pm = masks[p]
                    if pm & m:
                        pm &= nmask
                        if pm == 0:
                            return False
                        masks[p] = pm
                        if not (inq >> p) & 1:
                            inq |= 1 << p
                            stack.append(p)
            # inequality bounds: smaller cells < max(i), greater > min(i)
            hi = m.bit_length() - 1
            lo = (m & -m).bit_length() - 1
            bmask = below[hi]
            for s in smaller[i]:
                sm = masks[s]
                if sm & ~bmask:
                    sm &= bmask
                    if sm == 0:
                        return False
                    masks[s] = sm
                    if not (inq >> s) & 1:
                        inq |= 1 << s
                        stack.append(s)
            amask = above[lo]
            for g in greater[i]:
                gm = masks[g]
                if gm & ~amask:
                    gm &= amask
                    if gm == 0:
                        return False
                    masks[g] = gm
                    if not (inq >> g) & 1:
                        inq |= 1 << g
                        stack.append(g)
        if not dirty:
            return True
        # hidden singles in dirty units
        while dirty:
            u = (dirty & -dirty).bit_length() - 1
            dirty &= dirty - 1
            unit = units[u]
            once = 0
            twice = 0
            for i in unit:
                m = masks[i]
                twice |= once & m
                once |= m
            if once != full:
                return False  # some value has no home in this unit
            hidden = once & ~twice
            if hidden:
                for i in unit:
                    m = masks[i]
                    h = m & hidden
                    if h and h != m:
                        # value h fits only here
                        if h & (h - 1):
                            return False  # two hidden values, one cell
                        masks[i] = h
                        if not (inq >> i) & 1:
                            inq |= 1 << i
                            stack.append(i)
            if stack:
                break


def _search(masks, stack, dirty, ctx, smaller, greater, degree):
    peers, units, dirty_masks, full, below, above = ctx
    if not _propagate(masks, stack, dirty, peers, units, dirty_masks, full,
                      below, above, smaller, greater):
        return None
    # MRV branch cell, tie-break by inequality degree
    best = -1
    best_key = 99
    for i, m in enumerate(masks):
        c = m.bit_count()
        if c > 1:
            key = c * 16 - degree[i]
            if key < best_key:
                best_key = key
                best = i
                if c == 2 and degree[i] >= 4:
                    break
    if best < 0:
        return masks
    m = masks[best]
    dirty0 = dirty_masks[best]
    saved = masks[:]
    first = True
    while m:
        bit = m & -m
        m &= m - 1
        if first:
            child = masks
            first = False
        else:
            child = saved[:]
        child[best] = bit
        got = _search(child, [best], dirty0, ctx, smaller, greater, degree)
        if got is not None:
            return got
    return None


def solve_puzzle(n, grid, ineqs):
    """grid: flat list of givens (0=empty). ineqs: list of (a, b) cell
    indices meaning cell a < cell b. Returns flat list of values."""
    ctx = _context(n)
    peers, units, dirty_masks, full, below, above = ctx
    nn = n * n
    smaller = [[] for _ in range(nn)]
    greater = [[] for _ in range(nn)]
    for a, b in ineqs:
        greater[a].append(b)
        smaller[b].append(a)
    degree = [len(smaller[i]) + len(greater[i]) for i in range(nn)]

    # Static bounds from inequality chain lengths (longest path in the DAG):
    # lo[i] = length of longest chain ending at i, hi[i] = longest starting.
    lo = [0] * nn
    hi = [0] * nn
    if not ineqs:
        masks = [(1 << (g - 1)) if g else full for g in grid]
        stack = [i for i, g in enumerate(grid) if g]
        got = _search(masks, stack, (1 << (2 * n)) - 1, ctx, smaller,
                      greater, degree)
        return [m.bit_length() for m in got]
    # topological order via Kahn (graph is acyclic: a solution exists)
    indeg = [len(smaller[i]) for i in range(nn)]
    order = [i for i in range(nn) if indeg[i] == 0]
    head = 0
    while head < len(order):
        i = order[head]
        head += 1
        li = lo[i] + 1
        for g in greater[i]:
            if lo[g] < li:
                lo[g] = li
            indeg[g] -= 1
            if indeg[g] == 0:
                order.append(g)
    for i in reversed(order):
        h = hi[i] + 1
        for s in smaller[i]:
            if hi[s] < h:
                hi[s] = h
    masks = [0] * nn
    for i in range(nn):
        g = grid[i]
        if g:
            masks[i] = 1 << (g - 1)
        else:
            masks[i] = full & above[lo[i] - 1] & below[n - hi[i]] \
                if lo[i] else full & below[n - hi[i]]
    dirty = (1 << (2 * n)) - 1
    stack = [i for i in range(nn) if grid[i] or lo[i] or hi[i]]
    got = _search(masks, stack, dirty, ctx, smaller, greater, degree)
    return [m.bit_length() for m in got]


def solve_text(data):
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[0]
    pos = 1
    out = []
    for _ in range(t):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        nn = n * n
        grid = nums[pos:pos + nn]
        pos += nn
        ineqs = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            ineqs.append((r1 * n + c1, r2 * n + c2))
        vals = solve_puzzle(n, grid, ineqs)
        for r in range(n):
            out.append(" ".join(map(str, vals[r * n:r * n + n])))
    return "\n".join(out) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    name = None
    try:
        for f in os.listdir(in_dir):
            if f.endswith(".in"):
                name = f
                break
    except OSError:
        pass
    if name is None:
        # local check only: no input file, read stdin, print to stdout
        data = sys.stdin.buffer.read()
        if data.strip():
            sys.stdout.write(solve_text(data))
        return
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    result = solve_text(data)
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write(result)


if __name__ == "__main__":
    main()
