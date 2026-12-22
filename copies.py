"""Many copies of a few kinds of item: list how many of each kind change sides."""
SH = 44
MASK = (1 << SH) - 1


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
