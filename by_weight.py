"""Items whose value is their weight plus a constant: aim at an exact weight for each count."""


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


def by_weight(w, cap, plus):
    """value = weight + plus: aim at the best bound over the number of items.

    When the target is close to the lightest (or heaviest) set of that many items, every other set
    swaps m of those items for m others. Measured from a pivot between the two groups each swapped
    item costs a non-negative amount, and the costs add up to the change in weight, so few subsets
    stay under the limit.
    """
    n = len(w)
    order = sorted(range(n), key=w.__getitem__)
    low = [0, *accumulate([w[i] for i in order])]
    # the heaviest k items weigh low[n] - low[n - k]
    bounds = sorted([(min(low[n] - low[~k], cap) + plus * k, k) for k, x in enumerate(low) if x <= cap])
    bound, count = bounds[-1]
    miss = most = aim = cap - low[count]
    over = low[n] - low[~count] - cap
    if over <= 0:
        return order[n - count:]
    top = w[order[-1]]
    if min(aim, over) * 3 >= top * 4:
        return part('exchange')(w, order, low, count, cap)
    light = aim <= over
    if not light:
        order.reverse()
        aim = over
        miss = (over >> 3) + (top >> 5)
        most = over + miss
    base = order[:count]
    rest = order[count:]
    pivot = w[rest[0]]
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
    if pair and bound - miss >= bounds[-2][0]:
        x, y = pair
        return [i for k, i in enumerate(base) if not x >> k & 1] + [i for k, i in enumerate(rest) if y >> k & 1]
