"""Items whose value is a multiple of their weight: a set that fills the capacity is the best one."""


def by_multiple(w, cap):
    """Two groups stay open, the others are packed greedily, and the groups' sums are matched.

    This is the short way for middling capacities; fill.py knows the others, and what to do when
    three pairs of groups do not hit the capacity exactly.
    """
    half = max(w).bit_length() >> 1
    half = min(max(12, half + 1), half + 3)
    size = half * 2
    ids = [*range(len(w))]
    if len(w) > 36 and sum(w) < cap * 4 < sum(w) * 3:
        for _ in range(3):
            need = cap
            aim = cap - (sum([w[i] for i in ids[:size]]) >> 1)
            got = []
            for i in ids[size:]:
                if w[i] <= aim:
                    aim -= w[i]
                    need -= w[i]
                    got.append(i)
            sums = [0]
            for i in ids[half:size]:
                sums += [x + w[i] for x in sums]
            first = [need]
            for i in ids[:half]:
                first += [x - w[i] for x in first]
            for x in {*first}.intersection(sums):
                pick = first.index(x) + (sums.index(x) << half)
                return got + [i for k, i in enumerate(ids[:size]) if pick >> k & 1]
            ids = ids[17:] + ids[:17]
    return part('fill')(w, cap)
