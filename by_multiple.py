"""Items whose value is a multiple of their weight: fill the capacity exactly."""
from _bisect import bisect_right


def by_multiple(w, cap):
    """value is a multiple of weight: fill the capacity exactly.

    Two groups of a dozen or so items stay open, the others are packed greedily; every subset sum of
    one group is matched with the sum it needs from the other. With 36 items or fewer the groups
    hold them all in the end, so the closest pair is the optimum.
    """
    n = len(w)
    ids = list(range(n))
    total = sum(w)
    shift = 17
    if n > 36:
        if cap * 4 > total * 3:
            # Fill the part left out instead.
            left = by_multiple(w, total - cap)
            return left and list(set(ids).difference(left))
        if cap * 4 < total:
            # Open light items, or half of what is open would weigh more than the capacity.
            ids.sort(key=w.__getitem__)
            shift = 3
    # Groups large enough for several exact matches to be likely, 12 items at most unless the
    # weights are so large that this would seldom do.
    bits = max(w).bit_length()
    big = max(12, (bits >> 1) + 1)
    half = min(big, n >> 1, (bits >> 1) + 3)
    for turn in range(16):
        if n < 37 and turn > (1 if n < 25 else 4):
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
            ids = ids[shift:] + ids[:shift]
            half = min(big + 1, n >> 1, half + 1)
            continue
        x = a.index(need - y)
        y = where[y]
        got += [i for k, i in enumerate(one) if x >> k & 1]
        got += [i for k, i in enumerate(two) if y >> k & 1]
        return got
    return None
