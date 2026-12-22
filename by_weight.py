"""Items whose value is their weight plus a constant: aim at an exact weight for each count."""
from _bisect import bisect_left
from itertools import accumulate


def sums(costs, most, others):
    """By size, (sum << n) + mask of the subsets of costs that can still matter.

    A subset of m costs is matched with m of the others, so it leaves room for their m smallest.
    """
    n = len(costs)
    ends = [most + 1 - x << n for x in accumulate(sorted(others), initial=0)]
    rows = [[0]]
    # Large costs first: the lists stay short for longest.
    for i in sorted(range(n), key=costs.__getitem__, reverse=True):
        d = (costs[i] << n) + (1 << i)
        if len(rows) < len(ends):
            rows.append([])
        for m in range(len(rows) - 1, 0, -1):
            end = ends[m] - d
            rows[m] += [x + d for x in rows[m - 1] if x < end]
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
        most = miss = aim
    else:
        base, rest = order[-count:], order[:-count]
        pivot = w[rest[-1]]
        most = aim + (aim >> 3) + (w[order[-1]] >> 5)
        miss = most - aim
    one = [abs(pivot - w[i]) for i in base]
    two = [abs(pivot - w[i]) for i in rest]
    pair = None
    na = len(base)
    nb = len(rest)
    miss += 1
    for a, b in zip(sums(one, most, two), sums(two, most, one)):
        flat = {x >> nb: x for x in b}
        ys = sorted(flat)
        for x in a:
            y = aim - (x >> na)
            k = bisect_left(ys, y + light) - light  # the nearest one on the side that is allowed
            if 0 <= k < len(ys) and abs(ys[k] - y) < miss:
                miss = abs(ys[k] - y)
                pair = x, flat[ys[k]]
        if not miss:
            break
    if not pair:
        return None, 0
    x, y = pair
    got = [i for k, i in enumerate(base) if not x >> k & 1]
    return got + [i for k, i in enumerate(rest) if y >> k & 1], miss


def by_weight(w, cap, plus):
    """value = weight + plus: aim at the best bound over the number of items."""
    n = len(w)
    order = sorted(range(n), key=w.__getitem__)
    low = [0, *accumulate([w[i] for i in order])]
    top = [low[n] - x for x in reversed(low)]  # the heaviest k items
    bounds = sorted([(min(top[k], cap) + plus * k, k) for k, x in enumerate(low) if x <= cap])
    bound, count = bounds[-1]
    if top[count] <= cap:
        return order[n - count:]
    under = cap - low[count]
    over = top[count] - cap
    if min(under, over) * 3 < w[order[-1]] * 4:
        got, miss = from_end(w, order, count, min(under, over), under <= over)
        return got if got and bound - miss >= bounds[-2][0] else None
    return part('exchange')(w, order, low[1:], count, cap)
