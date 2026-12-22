"""Items whose value is a multiple of their weight: fill the capacity exactly."""
from bisect import bisect_right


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
