"""Exact 0/1 knapsack, many instances a file.

Plain instances: price every unit of weight at the ratio of the break item;
each item then has a loss, what it costs to go against that price. Items whose loss closes the gap
to the best set found are fixed. The others are split into two halves; in each half every subset
with little enough loss is listed, and the two lists are matched. A first try with the items next to
the break item finds a good set, so that few items are left to look at. A set of flips is one
integer: weight * 2^44 + value, then one bit an item. Many copies of a few items are counted by kind
(copies.py), and the few instances with too many subsets go to the expanding core (core.py).

Where value is weight plus a constant, or a multiple of weight, the bound is a target weight (with
a number of items): exchanges are matched in pairs to hit the target exactly, which proves the
optimum (by_weight.py and by_multiple.py). When no pair hits, the general method decides.
"""
import os
from _bisect import bisect_left, bisect_right
from _operator import truediv
from itertools import accumulate, compress

SH = 44  # bits for the value
MASK = (1 << SH) - 1
parts = {}


def part(name):
    """A function from a file of its own: most tests do without it, and reading it costs time."""
    if name not in parts:
        exec(open(f'{__file__[:-7]}{name}.py', 'rb', 0).read(), parts)
    return parts[name]


parts['part'] = part


def grow(half, most):
    """Every subset of half (loss, change) whose losses add up to most or less."""
    sums = [0]
    lost = [0.0]
    for q, d in reversed(half):  # large losses first keep the lists short for longest
        left = most - q
        sums += [x + d for x, y in zip(sums, lost) if y <= left]
        lost += [y + q for y in lost if y <= left]
        if len(sums) > 8000:
            return None
    return sums


def match(w, v, cap, start, ids, loss, take, most):
    """Best value and flips over subsets of ids that lose most or less; None when there are too many.

    The low m bits of a sum name the items flipped.
    """
    m = len(ids)
    use = [(loss[i], ((w[i] << SH) + v[i] << m) * (-1 if take[i] else 1) + (1 << k)) for k, i in enumerate(ids)]
    a = grow(use[::2], most)
    b = a and grow(use[1::2], most)
    if not b:
        return None
    mask = (1 << SH + m) - 1
    half = mask >> 1
    keys = []
    top = -1
    for y in sorted(b):
        p = (y + half) & mask
        if p > top:
            top = p
            keys.append(y)
    s = start << m
    end = (cap + 1 << SH + m) - s
    z = max([(x + s + keys[k - 1]) & mask if (k := bisect_left(keys, end - x)) else 0 for x in a])
    return z >> m, [i for k, i in enumerate(ids) if z >> k & 1]


def solve(w, v, cap):
    n = len(w)
    total = sum(w)
    if total <= cap:
        return range(n)
    if cap * 5 < total and max(w) > cap:
        v = [b if a <= cap else 0 for a, b in zip(w, v)]  # worth nothing, so never chosen
    elif n > 2:
        w0 = w[0]
        v0 = v[0]
        plus = v0 - w0
        got = None
        if plus and all(b - a == plus for a, b in zip(w, v)):
            got = part('by_weight')(w, cap, plus)
        elif all(b * w0 == v0 * a for a, b in zip(w, v)):
            got = part('by_multiple')(w, cap)
        if got:
            return got
    if min(w[:9]) * 2 > max(w[:9]) and min(w) * 2 > max(w):
        # Weights much alike: no set holds more items than the lightest ones that fit together, so
        # that many of the most valuable items are the best set if they fit.
        top = sorted(range(n), key=v.__getitem__, reverse=True)[:bisect_right(list(accumulate(sorted(w))), cap)]
        if sum([w[i] for i in top]) <= cap:
            return top
    ratio = list(map(truediv, v, w))
    take = [False] * n
    value = 0
    room = cap
    band = range(n)
    lo = -1e99
    hi = 1e99
    if n > 400:
        # Guess the ratio of the break item from a sample, then sort only a band around it.
        step = n // 400 + 1
        some = ratio[::step]
        ws = w[::step]
        pick = sorted(range(len(ws)), key=some.__getitem__, reverse=True)
        run = list(accumulate([ws[i] for i in pick]))
        at = bisect_right(run, cap * run[-1] / total)
        if at < len(ws) - 20:
            top = some[pick[at - 20]] if at > 19 else 1e99
            low = some[pick[at + 20]]
            above = [r > top for r in ratio]
            left = cap - sum(compress(w, above))
            some = [i for i, r in enumerate(ratio) if low <= r <= top]
            if 0 <= left < sum([w[i] for i in some]):
                take = above
                value = sum(compress(v, above))
                room = left
                band = some
                lo = low
                hi = top
    band = sorted(band, key=ratio.__getitem__, reverse=True)
    pre = [0, *accumulate([w[i] for i in band])]
    b = bisect_right(pre, room) - 1
    for i in band[:b]:
        take[i] = True
        value += v[i]
    room -= pre[b]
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
    start = (cap - room << SH) + value
    # A set is worth the bound minus the losses of its flips (and of its free room), so once the
    # best set is within most of the bound, subsets losing more than most cannot matter. The first
    # try takes items next to the break item only: it mostly brings the best set close to the bound,
    # and then few items have a loss inside the gap.
    near = band[max(b - 30, 0):b + 30]
    few = len({(w[i], v[i]) for i in near}) * 4 < len(near) * 3
    whole = len(near) == n
    size = 20
    most = -1
    loss = {}
    while gap >= 0 and not (whole and gap <= most):
        if few or most >= 0 and not whole:
            # Every item that can change sides; outside the band those are light.
            far = int(min(gap / (min(hi - lam, lam - lo) or 1e-99), cap))  # whole: compares faster
            light = [i for i, a in enumerate(w) if a <= far]
            back = -gap
            near = [i for i in ({*band, *light} if light else band) if back <= v[i] - lam * w[i] <= gap]
            whole = True
            if gap < most and loss.keys() >= {*near}:
                break
        loss = {i: abs(v[i] - lam * w[i]) for i in near}
        near.sort(key=loss.__getitem__)
        if few:
            got = part('copies')(w, v, cap, start, near, loss, take, gap, band[b], best)
        else:
            if whole:
                most = min(gap, max(most * 2, loss[near[size - 1]])) if len(near) > size else gap
                ids = [i for i in near if loss[i] <= most]
                size += 4
            else:
                most = loss[near[size]]
                ids = near[:size]
            got = match(w, v, cap, start, ids, loss, take, min(most, gap))
            if got:
                if got[0] > best:
                    best, extra = got
                    gap = upper - best - 1
                continue
        if got is None:
            got = part('core')(w, v, cap, start, near, ratio, take, lam, upper, best)
        extra = got or extra
        break
    for i in extra:
        take[i] = not take[i]
    return list(compress(range(n), take))


def main():
    name = os.listdir('/input')[0]
    with open('/input/' + name, 'rb', 0) as f:
        text = f.read()
    a = []
    end = 0
    while end < len(text):  # piece by piece takes less fresh memory
        pos = end
        end = text.find(b'\n', pos + 16000) + 1 or len(text)
        a += map(int, text[pos:end].split())
    pos = 1
    out = []
    for _ in range(a[0]):
        n = a[pos]
        cap = a[pos + 1]
        pos += 2
        end = pos + 2 * n
        got = tuple(solve(a[pos:end:2], a[pos + 1:end:2], cap))
        pos = end
        out.append(f'{len(got)}' + ' %d' * len(got) % got)  # quicker than joining strings
    with open('/output/' + name[:-3] + '.out', 'wb', 0) as f:
        f.write(('\n'.join(out) + '\n').encode())
    os._exit(0)


if __name__ == '__main__':
    main()
