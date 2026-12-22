"""Items whose value is their weight plus a constant: aim at an exact weight for each count."""
from _bisect import bisect_left, bisect_right
from itertools import accumulate


def sums(costs, most, others):
    """By size, sorted (sum << n) + mask of the subsets of costs that can still matter.

    A subset of m costs is matched with m of the others, so it leaves room for their m smallest.
    """
    n = len(costs)
    ends = [(most + 1) << n]
    for x in sorted(others):
        ends.append(ends[-1] - (x << n))
    rows = [[0]]
    # Large costs first: the lists stay short for longest.
    for i in sorted(range(n), key=costs.__getitem__, reverse=True):
        d = (costs[i] << n) + (1 << i)
        if d >= ends[1]:
            continue
        if len(rows) < len(ends):
            rows.append([])
        for m in range(len(rows) - 1, 0, -1):
            part = [x + d for x in rows[m - 1]]
            if part:
                if part[-1] >= ends[m]:
                    del part[bisect_left(part, ends[m]):]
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
    one = [abs(pivot - w[i]) for i in base]
    two = [abs(pivot - w[i]) for i in rest]
    one, two = sums(one, most, two), sums(two, most, one)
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
    full = True
    count = 0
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
    if min(under, over) * 3 < w[order[-1]] * 4:
        got, miss = from_end(w, order, count, min(under, over), under <= over)
        return got if got and bound - miss >= second else None
    return part('exchange')(w, order, low, count, cap)
