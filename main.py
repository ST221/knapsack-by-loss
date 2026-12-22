"""Exact 0/1 knapsack, many instances a file.

Plain instances: price every unit of weight at the ratio of the break item;
each item then has a loss, what it costs to go against that price. Items whose loss closes the gap
to the best set found are fixed. The others are split into two halves; in each half every subset
with little enough loss is listed, and the two lists are matched. A set of flips is one integer,
weight * 2^44 + value. Many copies of a few items are counted by kind (copies.py), and the few
instances with too many subsets go to the expanding core (core.py).

Where value is weight plus a constant, or a multiple of weight, the bound is a target weight (with
a number of items): exchanges are matched in pairs to hit the target exactly, which proves the
optimum (by_weight.py and by_multiple below). When no pair hits, the general method decides.
"""
import os
from bisect import bisect_left, bisect_right
from _operator import truediv
from itertools import accumulate, compress

SH = 44  # bits for the value
MASK = (1 << SH) - 1
HALF = 1 << 43
parts = {}


def part(name):
    """A function from a file of its own: most tests do without it, and reading it costs time."""
    if name not in parts:
        with open(f'{__file__[:-7]}{name}.py', 'rb', 0) as f:
            exec(compile(f.read(), name, 'exec'), parts)
    return parts[name]


parts['part'] = part


def grow(half, w, v, loss, most):
    """Every subset of half (signed items) whose losses add up to most or less."""
    sums = [0]
    lost = [0.0]
    marks = []
    for i, sign in reversed(half):  # large losses first keep the lists short for longest
        q = loss[i]
        d = ((w[i] << SH) + v[i]) * sign
        left = most - q
        marks.append((i, len(sums), left))
        sums += [x + d for x, y in zip(sums, lost) if y <= left]
        lost += [y + q for y in lost if y <= left]
        if len(sums) > 8000:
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
    most = max(w)
    if most > cap:
        ids = [i for i in range(n) if w[i] <= cap]
        if not ids:
            return ids
        return [ids[i] for i in solve([w[i] for i in ids], [v[i] for i in ids], cap)]
    w0 = w[0]
    v0 = v[0]
    if n > 2:
        plus = v0 - w0
        if v[1] - w[1] == plus and v[2] - w[2] == plus and all([b - a == plus for a, b in zip(w, v)]) and plus:
            got = part('by_weight')(w, cap, plus)
            if got:
                return got
        elif v[1] * w0 == v0 * w[1] and v[2] * w0 == v0 * w[2] and all([b * w0 == v0 * a for a, b in zip(w, v)]):
            got = part('by_multiple')(w, cap)
            if got:
                return got
    if min(w) * 2 > most:
        # Weights much alike: no set holds more items than the lightest ones that fit together, so
        # that many of the most valuable items are the best set if they fit.
        top = sorted(range(n), key=v.__getitem__, reverse=True)[:bisect_right(list(accumulate(sorted(w))), cap)]
        if sum([w[i] for i in top]) <= cap:
            return top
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
        got = part('copies')(w, v, cap, start, near, loss, plus, gap, band[b], best)
    if got is None:
        got = part('core')(w, v, cap, start, near, ratio, plus, lam, upper, best)
    if not got:
        return base + extra
    inside = set(base)
    inside.symmetric_difference_update(got)
    return inside


def main():
    name = os.listdir('/input')[0]
    with open('/input/' + name, 'rb', 0) as f:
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
    with open('/output/' + name[:-3] + '.out', 'wb', 0) as f:
        f.write(('\n'.join(out) + '\n').encode())
    os._exit(0)


if __name__ == '__main__':
    main()
