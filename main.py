"""Exact 0/1 knapsack, many instances a file.

Plain instances use an expanding core. Price every unit of weight at the ratio of the break item;
each item then has a loss, what it costs to go against that price. Items whose loss closes the gap
to the best set found are fixed, and a window grows around the break item over the others. A state
is one integer, weight * 2^44 + value, so a sorted list of integers is a list of states by weight.

Where value is weight plus a constant, or a multiple of weight, the bound is a target weight (with
a number of items): exchanges are matched in pairs to hit the target exactly, which proves the
optimum. When no pair hits, the core decides.
"""
import os
from bisect import bisect_left, bisect_right
from _operator import truediv
from itertools import accumulate, compress

SH = 44
MASK = (1 << SH) - 1
HALF = 1 << 43


def hit(w, inside, outside, need, turns=40):
    """Exchange one or two items each way so that the weight grows by exactly need."""
    for turn in range(turns):
        if not need:
            return inside
        few_in = inside if len(inside) < 35 else inside[:17] + inside[-17:]
        few_out = outside if len(outside) < 35 else outside[:17] + outside[-17:]
        moves = {w[j] - w[i]: (i, j) for i in few_in for j in few_out}
        pair = None
        if need in moves:
            pair = (moves[need],)
        else:
            for d in moves.keys() & {need - d for d in moves}:
                p = moves[d]
                q = moves[need - d]
                if p[0] != q[0] and p[1] != q[1]:
                    pair = (p, q)
                    break
        if pair:
            for i, j in pair:
                inside.remove(i)
                inside.append(j)
            return inside
        if not few_in or not few_out:
            return None
        # Another start: exchange one item each way and look again.
        i = inside.pop(turn * 7 % len(inside))
        j = outside.pop(turn * 5 % len(outside))
        inside.insert(0, j)
        outside.insert(0, i)
        need += w[i] - w[j]
    return None


def sums(costs, most):
    """By size, sorted (sum << n) + mask of every subset of costs with a sum up to most."""
    n = len(costs)
    end = (most + 1) << n
    rows = [[0]]
    for i in sorted(range(n), key=costs.__getitem__):
        d = (costs[i] << n) + (1 << i)
        if d >= end:
            break
        rows.append([])
        for m in range(len(rows) - 1, 0, -1):
            part = [x + d for x in rows[m - 1]]
            if part:
                if part[-1] >= end:
                    del part[bisect_left(part, end):]
                if part:
                    rows[m] += part
                    rows[m].sort()
        if not rows[-1]:
            rows.pop()
    return rows


def from_end(w, order, count, aim, light):
    """Best set of count items when the target is close to the lightest (or heaviest) such set.

    Every other set swaps m of those items for m others. Measured from a pivot between the two
    groups each swapped item costs a non-negative amount, and the costs add up to the change in
    weight, so few subsets stay under the limit. Returns the set and how far it misses.
    """
    if light:
        base, rest = order[:count], order[count:]
        pivot = w[rest[0]]
        most = aim
    else:
        base, rest = order[-count:], order[:-count]
        pivot = w[rest[-1]]
        most = aim + (aim >> 3) + (w[order[-1]] >> 5)
    one = sums([abs(pivot - w[i]) for i in base], most)
    two = sums([abs(pivot - w[i]) for i in rest], most)
    na = len(base)
    nb = len(rest)
    miss = None
    for a, b in zip(one, two):
        flat = {x >> nb: x for x in b}
        ys = sorted(flat)
        size = len(ys)
        for x in a:
            y = aim - (x >> na)
            if light:
                if y < 0:
                    break
                k = bisect_right(ys, y) - 1
                if k < 0:
                    continue
                far = y - ys[k]
            else:
                k = bisect_left(ys, y)
                if k == size:
                    continue
                far = ys[k] - y
            if miss is None or far < miss:
                miss = far
                pair = x, flat[ys[k]]
                if not far:
                    break
        if miss == 0:
            break
    if miss is None or aim + miss > most and not light:
        return None, 0
    x, y = pair
    got = [i for k, i in enumerate(base) if not x >> k & 1]
    got += [i for k, i in enumerate(rest) if y >> k & 1]
    return got, miss


def by_weight(w, cap, plus):
    """value = weight + plus: aim at the best bound over the number of items."""
    n = len(w)
    order = sorted(range(n), key=w.__getitem__)
    low = list(accumulate([w[i] for i in order]))
    total = low[-1]
    kmax = bisect_right(low, cap)
    bound = second = -1 << 60
    for k in range(1, kmax + 1):
        top = total - low[n - k - 1]
        u = (top if top < cap else cap) + plus * k
        if u <= bound:
            if u > second:
                second = u
        else:
            second = bound
            bound = u
            count = k
            full = top <= cap
    if full:
        return order[n - count:]
    under = cap - low[count - 1]
    over = total - low[n - count - 1] - cap
    if min(under, over) * 5 < w[order[-1]] * 3:
        if under <= over:
            got = hit(w, order[:count], order[count:], under, 2)
        else:
            got = hit(w, order[n - count:], order[:n - count], -over, 2)
        if got:
            return got
        got, miss = from_end(w, order, count, min(under, over), under <= over)
        return got if got and bound - miss >= second else None
    # The heaviest run of count neighbours by weight that fits.
    lo, hi = 0, n - count
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if low[mid + count - 1] - low[mid - 1] <= cap:
            lo = mid
        else:
            hi = mid - 1
    size = low[lo + count - 1] - (low[lo - 1] if lo else 0)
    return hit(w, order[lo:lo + count], order[:lo] + order[lo + count:], cap - size)


def by_multiple(w, cap):
    """value is a multiple of weight: fill the capacity exactly.

    Two groups of at most 12 items stay open, the others are packed greedily; every subset sum of
    one group is matched with the sum it needs from the other. With 24 items or fewer the groups
    hold them all, so the closest pair is the optimum.
    """
    n = len(w)
    ids = list(range(n))
    # Groups large enough for several exact matches to be likely, 12 items at most.
    half = min(12, (max(w).bit_length() >> 1) + 3) if n > 24 else n >> 1
    size = 24 if n <= 24 else half + half
    for turn in range(16):
        one = ids[:half]
        two = ids[half:size]
        need = cap
        got = []
        if n > 24:
            aim = cap - (sum([w[i] for i in ids[:size]]) >> 1)
            for i in ids[size:]:
                if w[i] <= aim:
                    aim -= w[i]
                    need -= w[i]
                    got.append(i)
        a = [0]
        for i in one:
            d = w[i]
            a += [x + d for x in a]
        b = [0]
        for i in two:
            d = w[i]
            b += [x + d for x in b]
        where = dict(zip(b, range(len(b))))
        both = where.keys() & {need - x for x in a}
        if both:
            y = min(both)
        elif n <= 24:
            ys = sorted(where)
            y = -1
            far = need + 1
            for x in a:
                if x <= need:
                    q = ys[bisect_right(ys, need - x) - 1]
                    if need - x - q < far:
                        far = need - x - q
                        y = q
            need -= far
        else:
            ids = ids[17:] + ids[:17]
            half = min(12, half + 1)
            size = half + half
            continue
        x = a.index(need - y)
        y = where[y]
        got += [i for k, i in enumerate(one) if x >> k & 1]
        got += [i for k, i in enumerate(two) if y >> k & 1]
        return got
    return None


def grow(half, w, v, loss, most):
    """Every subset of half (signed items) whose losses add up to most or less."""
    sums = [0]
    lost = [0.0]
    marks = []
    for i, sign in half:
        q = loss[i]
        d = ((w[i] << SH) + v[i]) * sign
        left = most - q
        marks.append((i, len(sums), left))
        sums += [x + d for x, y in zip(sums, lost) if y <= left]
        lost += [y + q for y in lost if y <= left]
        if len(sums) > 4000:
            return None, None, None
    return sums, lost, marks


def trace(k, lost, marks):
    """Items of the subset at index k of a grown list."""
    got = []
    for i, size, left in reversed(marks):
        if k >= size:
            got.append(i)
            k -= size
            for j, y in enumerate(lost):
                if y <= left:
                    if not k:
                        break
                    k -= 1
            k = j
    return got


def flips(w, v, cap, start, near, loss, plus, upper, best):
    """Best way to flip items of near, or None when that takes too many subsets.

    A set is worth the bound minus the losses of its flips (and of its free room), so once the
    best set is within most of the bound, subsets losing more than most cannot matter. most
    begins small and doubles until that holds.
    """
    near.sort(key=loss.__getitem__)
    gap = upper - best - 1
    size = 20
    most = min(gap, loss[near[size - 1]]) if len(near) > size else gap
    flipped = ()
    while True:
        use = [(i, -1 if i in plus else 1) for i in near if loss[i] <= most]
        a, la, ma = grow(use[::2], w, v, loss, most)
        if not a:
            return None
        b, lb, mb = grow(use[1::2], w, v, loss, most)
        if not b:
            return None
        keys = []
        top = -1
        for y in sorted(b):
            p = (y + HALF) & MASK
            if p > top:
                top = p
                keys.append(y)
        end = ((cap + 1) << SH) - start
        both = [x + keys[k - 1] if (k := bisect_left(keys, end - x)) else -start for x in a]
        z = max([(x + start) & MASK for x in both])
        if z > best:
            best = z
            k = [(x + start) & MASK for x in both].index(z)
            flipped = trace(k, la, ma) + trace(b.index(both[k] - a[k]), lb, mb)
            gap = upper - best - 1
        if gap <= most:
            return flipped
        size += 4
        most = min(gap, max(most * 2, loss[near[size - 1]])) if len(near) > size else gap


def solve(w, v, cap):
    n = len(w)
    if sum(w) <= cap:
        return range(n)
    if max(w) > cap:
        ids = [i for i in range(n) if w[i] <= cap]
        if not ids:
            return ids
        return [ids[i] for i in solve([w[i] for i in ids], [v[i] for i in ids], cap)]
    w0 = w[0]
    v0 = v[0]
    if n > 2:
        plus = v0 - w0
        if v[1] - w[1] == plus and v[2] - w[2] == plus and all([b - a == plus for a, b in zip(w, v)]) and plus:
            got = by_weight(w, cap, plus)
            if got:
                return got
        elif v[1] * w0 == v0 * w[1] and v[2] * w0 == v0 * w[2] and all([b * w0 == v0 * a for a, b in zip(w, v)]):
            got = by_multiple(w, cap)
            if got:
                return got
    ratio = list(map(truediv, v, w))
    # Find the break item, sorting only a band around it when there are many items.
    base = room = None
    if n > 400:
        step = n // 400 + 1
        some = ratio[::step]
        ws = w[::step]
        m = len(some)
        pick = sorted(range(m), key=some.__getitem__, reverse=True)
        run = list(accumulate([ws[i] for i in pick]))
        at = bisect_right(run, cap * run[-1] / sum(w))
        hi = some[pick[at - 20]] if at >= 20 else 1e99
        lo = some[pick[at + 20]] if at + 20 < m else -1.0
        above = [r > hi for r in ratio]
        room = cap - sum(compress(w, above))
        band = [i for i, r in enumerate(ratio) if lo <= r <= hi]
        if room < 0 or sum([w[i] for i in band]) <= room:
            base = None
        else:
            base = list(compress(range(n), above))
            value = sum(compress(v, above))
    if base is None:
        base = []
        value = 0
        room = cap
        hi = 1e99
        band = range(n)
    band = sorted(band, key=ratio.__getitem__, reverse=True)
    pre = list(accumulate([w[i] for i in band]))
    b = bisect_right(pre, room)
    value += sum([v[i] for i in band[:b]])
    base += band[:b]
    if b:
        room -= pre[b - 1]
    weight = cap - room
    lam = ratio[band[b]]
    upper = value + room * lam + 0.01  # bound of the relaxation, rounding included
    # Greedy fill after the break item gives the first set to beat.
    best = value
    extra = []
    left = room
    for i in band[b:b + 200]:
        if w[i] <= left:
            left -= w[i]
            best += v[i]
            extra.append(i)
    gap = upper - best - 1
    if gap < 0:
        return base + extra
    # A better first set: every way to flip the few items on both sides of the break.
    side = 8 if n > 60 else 5
    outs = band[max(0, b - side):b]
    ins = band[b:b + side]
    one = [(weight << SH) + value]
    for i in outs:
        d = (w[i] << SH) + v[i]
        one += [x - d for x in one]
    two = [0]
    for i in ins:
        d = (w[i] << SH) + v[i]
        two += [x + d for x in two]
    pos = sorted(range(len(two)), key=two.__getitem__)
    top = -1
    tops = []
    keys = []
    for k in pos:
        p = two[k] & MASK
        if p > top:
            top = p
            tops.append(k)
            keys.append(two[k])
    end = (cap + 1) << SH
    got = [x + keys[bisect_left(keys, end - x) - 1] if x < end else 0 for x in one]
    z = max([x & MASK for x in got])
    if z > best:
        best = z
        k = [x & MASK for x in got].index(z)
        q = tops[bisect_left(keys, end - one[k]) - 1]
        drop = {i for j, i in enumerate(outs) if k >> j & 1}
        first = [i for i in base if i not in drop] if drop else base[:]
        first += [i for j, i in enumerate(ins) if q >> j & 1]
        gap = upper - best - 1
        if gap < 0:
            return first
    else:
        first = base + extra
    # Only items with a loss inside the gap can change sides.
    back = -gap
    near = [i for i, a, c in zip(range(n), w, v) if back <= c - lam * a <= gap]
    head = set(band[:b])
    plus = {i for i in near if ratio[i] > hi or i in head}
    loss = {i: abs(v[i] - lam * w[i]) for i in near}
    got = None if len({(w[i], v[i]) for i in near}) * 4 < len(near) * 3 else flips(w, v, cap, (weight << SH) + value, near, loss, plus, upper, best)
    if got is not None:
        if not got:
            return first
        inside = set(base)
        inside.symmetric_difference_update(got)
        return list(inside)
    near.sort(key=ratio.__getitem__, reverse=True)
    head = set(band[:b])
    left = [i for i in near if ratio[i] > hi or i in head]
    head.update(left)
    right = [i for i in near if i not in head]
    right.reverse()
    found = None
    states = [(weight << SH) + value]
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
        return first
    level, x = found
    inside = set(base)
    if rest is not None:
        inside.difference_update(left)
        for i, d, before in reversed(steps):
            k = bisect_left(before, rest)
            if k == len(before) or before[k] != rest:
                rest -= d
                inside.add(i)
    while level:
        level -= 1
        i, d, before = levels[level]
        k = bisect_left(before, x)
        if k == len(before) or before[k] != x:
            x -= d
            if d > 0:
                inside.add(i)
            else:
                inside.discard(i)
    return list(inside)


def main():
    name = [f for f in os.listdir('/input') if f.endswith('.in')][0]
    with open('/input/' + name, 'rb') as f:
        a = list(map(int, f.read().split()))
    pos = 1
    out = []
    for _ in range(a[0]):
        n = a[pos]
        cap = a[pos + 1]
        pos += 2
        end = pos + 2 * n
        got = solve(a[pos:end:2], a[pos + 1:end:2], cap)
        pos = end
        out.append(f'{len(got)} ' + ' '.join(map(str, got)) if got else '0')
    with open('/output/' + name[:-3] + '.out', 'w') as f:
        f.write('\n'.join(out) + '\n')
    os._exit(0)


if __name__ == '__main__':
    main()
