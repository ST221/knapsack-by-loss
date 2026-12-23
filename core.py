"""When the lists of main.py grow too long: two exact searches take turns.

dive goes depth first over the kinds of items; it is quick where many sets reach the bound, as with
many copies of items whose value is weight plus a constant. expand grows a window around the break
item and merges equal states; it is quick where many sums are equal. Both are generators that go on
where they stopped. After a short first turn dive gets about three quarters of the time, since a
plain depth-first search is what settles most instances that anybody settles quickly.
"""
MASK = (1 << SH) - 1


def core(w, v, cap, start, near, ratio, take, lam, upper, best, packs):
    """Items to flip for the best set, or nothing when no set beats best."""
    deep = dive(w, v, cap, start, near, take, packs, best)
    done, best, flips = next(deep)
    wide = expand(w, v, cap, start, near, ratio, take, lam, upper, best)
    while not done:
        got = next(wide)
        if got is not None:
            return got or flips
        done, best, flips = next(deep)
    return flips


def dive(w, v, cap, start, near, take, packs, best):
    """Yields (settled, best, flips): settled when nothing beats best; flips is None while best stands.

    A state has taken so many copies of the first kinds. The rest is bounded by filling the room in
    order of value per weight, the last kind in part. Fewer copies only lower that bound, so the
    first count that cannot beat the best set ends its kind.
    """
    kinds = {}
    held = 0
    for i in near:
        for i in packs.get(i, (i,)):
            kinds.setdefault((w[i], v[i]), []).append(i)
            if take[i]:
                held += (w[i] << SH) + v[i]
    start -= held
    order = sorted(kinds, key=lambda x: (x[1] << 80) // x[0], reverse=True)
    m = len(order)
    ws = [a for a, _ in order]
    vs = [b for _, b in order]
    ns = [len(kinds[x]) for x in order]
    pw = [0, *accumulate([a * n for a, n in zip(ws, ns)])]
    pv = [0, *accumulate([b * n for b, n in zip(vs, ns)])]
    found = None
    room = cap - (start >> SH)
    stack = [(0, min(ns[0], room // ws[0]), room, start & MASK, None)]
    flips = None
    steps = 10000
    while True:
        while stack and steps > 0:
            k, q, room, value, path = stack.pop()
            while True:
                steps -= 1
                left = room - q * ws[k]
                worth = value + q * vs[k]
                k += 1
                j = bisect_right(pw, pw[k] + left) - 1
                bound = worth + pv[j] - pv[k]
                if j < m:
                    bound += (left - pw[j] + pw[k]) * vs[j] // ws[j]
                if bound <= best:
                    break
                if q and k < m:
                    stack.append((k - 1, q - 1, room, value, path))
                path = q, path
                if worth > best:
                    best = worth
                    found = path
                if k == m:
                    break
                room = left
                value = worth
                q = min(ns[k], room // ws[k])
        if found:
            counts = []
            while found:
                q, found = found
                counts.append(q)
            counts.reverse()
            counts += [0] * (m - len(counts))
            flips = [i for x, q in zip(order, counts) for k, i in enumerate(kinds[x]) if take[i] != (k < q)]
        yield not stack, best, flips
        steps = 30000


def expand(w, v, cap, start, near, ratio, take, lam, upper, best):
    """Yields None while at work, then the items to flip for the best set, none if no set beats best.

    States are kept sorted by weight; one goes when another is no heavier and no less valuable, or
    when filling its room at the next ratio cannot beat the best set so far. When few items are
    left, their subsets are joined to the states at once.
    """
    near.sort(key=ratio.__getitem__, reverse=True)
    left = [i for i in near if take[i]]
    right = [i for i in near if not take[i]]
    right.reverse()
    found = None
    fuel = 40000
    states = [start]
    limit = (cap + 1) << SH
    levels = []
    turn = True
    while states:
        gap = upper - best - 1
        if gap < 0:
            states = None
            break
        while left and v[left[-1]] - lam * w[left[-1]] > gap:
            left.pop()
        while right and lam * w[right[-1]] - v[right[-1]] > gap:
            right.pop()
        size = len(states)
        if size > 15:
            if size > 63:
                left = [i for i in left if v[i] - lam * w[i] <= gap]
                right = [i for i in right if lam * w[i] - v[i] <= gap]
            if 1 << (len(left) + len(right)) <= size * 8:
                break
        if right and (turn or not left):
            i = right.pop()
            d = (w[i] << SH) + v[i]
        elif left:
            i = left.pop()
            d = -((w[i] << SH) + v[i])
        else:
            break
        turn = not turn
        levels.append((i, d, states))
        merged = states + [x + d for x in states]
        fuel -= len(merged)
        while fuel < 0:  # a long merge gives up as many turns as it is worth
            yield None
            fuel += 40000
        merged.sort()
        k = bisect_left(merged, limit)
        top = -1
        states = []
        keep = states.append
        rt = ratio[right[-1]] if right else 0.0
        fit = merged[:k]
        if fit:
            z = max([x & MASK for x in fit])
            if z > best:
                best = z
                found = (len(levels), next(x for x in fit if x & MASK == z))
        need = best + 0.99
        for x in fit:
            p = x & MASK
            if p > top:
                top = p
                if p + (cap - (x >> SH)) * rt >= need:
                    keep(x)
        if left:
            rs = ratio[left[-1]]
            for x in merged[k:]:
                p = x & MASK
                if p > top:
                    top = p
                    if p + (cap - (x >> SH)) * rs >= need:
                        keep(x)
    else:
        left = right = None
    rest = None
    if states and gap >= 0 and (left or right):
        # Few items are left: join the states with every useful subset of them.
        off = sum([(w[i] << SH) + v[i] for i in left])
        subs = [0]
        steps = []
        for i in left + right:
            d = (w[i] << SH) + v[i]
            steps.append((i, d, subs))
            more = subs + [x + d for x in subs]
            more.sort()
            subs = []
            top = -1
            for x in more:
                p = x & MASK
                if p > top:
                    top = p
                    subs.append(x)
        end = limit + off
        ends = [bisect_left(subs, end - x) for x in states]
        joined = [x + subs[k - 1] if k else 0 for x, k in zip(states, ends)]
        z = max([(x - off) & MASK if x else 0 for x in joined])
        if z > best:
            for x, k in zip(states, ends):
                if k and (x + subs[k - 1] - off) & MASK == z:
                    break
            found = len(levels), x
            rest = subs[k - 1]
    if found is None:
        yield ()
        return
    level, x = found
    changed = set()
    if rest is not None:
        changed.update(left)
        for i, d, before in reversed(steps):
            k = bisect_left(before, rest)
            if k == len(before) or before[k] != rest:
                rest -= d
                changed ^= {i}
    while level:
        level -= 1
        i, d, before = levels[level]
        k = bisect_left(before, x)
        if k == len(before) or before[k] != x:
            x -= d
            changed.add(i)
    yield changed
