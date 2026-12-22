"""Exact 0/1 knapsack, many instances a file.

Plain instances use an expanding core. Price every unit of weight at the ratio of the break item;
each item then has a loss, what it costs to go against that price. Items whose loss closes the gap
to the best set found are fixed. The others are split into two halves; in each half every subset
with little enough loss is listed, and the two lists are matched. A set of flips is one integer,
weight * 2^44 + value. Many copies of a few items go to the expanding core in core.py.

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
        got = None
        if (count * (n - count)) ** 2 < w[order[-1]] << 4:
            pass  # too few exchanges for a match to be likely
        elif under <= over:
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
    half = min(12, n >> 1, (max(w).bit_length() >> 1) + 3)
    for turn in range(16):
        if n < 25 and turn > 1:
            half = n + 1 >> 1
        size = half + half
        one = ids[:half]
        two = ids[half:size]
        need = cap
        got = []
        if n > size:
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
        elif n <= size:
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
            half = min(12, n >> 1, half + 1)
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


def copies(w, v, cap, start, near, loss, plus, gap, item, best):
    """Best flips when near holds many copies of a few kinds, or None when that needs core.py.

    A kind other than the break item's costs its loss for each copy flipped, so within the gap few
    counts are possible. Copies of the break item cost nothing: they fill whatever room is left.
    """
    kinds = {}
    for i in near:
        key = w[i], v[i]
        if key in kinds:
            kinds[key].append(i)
        else:
            kinds[key] = [i]
    a, c = key = w[item], v[item]
    free = kinds.pop(key)
    out = [i for i in free if i not in plus]
    held = len(free) - len(out)
    states = [(start, gap, ())]
    for (wt, val), ids in kinds.items():
        d = (wt << SH) + val
        if ids[0] in plus:
            if ids[-1] not in plus:
                return None
            d = -d
        q = loss[ids[0]]
        for x, left, got in states[:]:
            for k in range(1, len(ids) + 1):
                left -= q
                if left < 0:
                    break
                x += d
                states.append((x, left, (*got, ids[:k])))
        if len(states) > 3000:
            return None
    pick = None
    for x, left, got in states:
        k = (cap - (x >> SH)) // a
        if k > len(out):
            k = len(out)
        z = (x & MASK) + k * c
        if z > best and k + held >= 0:
            best = z
            pick = got, k
    if not pick:
        return ()
    got, k = pick
    flip = [i for ids in got for i in ids]
    return flip + (out[:k] if k >= 0 else [i for i in free if i in plus][k:])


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
    # Only items with a loss inside the gap can change sides.
    back = -gap
    near = [i for i, a, c in zip(range(n), w, v) if back <= c - lam * a <= gap]
    head = set(band[:b])
    plus = {i for i in near if ratio[i] > hi or i in head}
    loss = {i: abs(v[i] - lam * w[i]) for i in near}
    start = (weight << SH) + value
    got = None
    if len({(w[i], v[i]) for i in near}) * 4 >= len(near) * 3:
        got = flips(w, v, cap, start, near, loss, plus, upper, best)
    else:
        got = copies(w, v, cap, start, near, loss, plus, gap, band[b], best)
    if got is None:
        got = core(w, v, cap, start, near, ratio, plus, lam, upper, best)
    if not got:
        return base + extra
    inside = set(base)
    inside.symmetric_difference_update(got)
    return list(inside)


def core(*args):
    """The expanding core lives in core.py: few files need it, and reading it costs time."""
    global core
    space = {}
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'core.py'), 'rb') as f:
        exec(compile(f.read(), 'core.py', 'exec'), space)
    core = space['core']
    return core(*args)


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
