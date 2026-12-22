"""Expanding core for items with many equal copies.

A window grows around the break item one item at a time, adding on the right and removing on the
left. States are kept sorted by weight; one goes when another is no heavier and no less valuable,
or when filling its room at the next ratio cannot beat the best set so far. Equal copies lead to
equal states, which merge, so many copies stay cheap. When few items are left, their subsets are
joined to the states at once.
"""
from bisect import bisect_left

SH = 44
MASK = (1 << SH) - 1


def core(w, v, cap, start, near, ratio, plus, lam, upper, best):
    """Items to flip for the best set, or nothing when no set beats best."""
    near.sort(key=ratio.__getitem__, reverse=True)
    left = [i for i in near if i in plus]
    right = [i for i in near if i not in plus]
    right.reverse()
    found = None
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
        return ()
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
    return changed
