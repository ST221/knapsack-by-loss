"""Items whose value is their weight plus a constant: aim at an exact weight for each count."""
from bisect import bisect_left, bisect_right
from itertools import accumulate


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
