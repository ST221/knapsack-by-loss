"""Many copies of a few kinds of item: list how many of each kind change sides."""
MASK = (1 << SH) - 1


def listing(start, most, moves):
    """Every way to flip copies that loses most or less: (sum, loss left, flips); None if too many."""
    states = [(start, most, ())]
    for d, q, ids in moves:
        for x, left, got in states[:]:
            for k in range(1, len(ids) + 1):
                left -= q
                if left < 0:
                    break
                x += d
                states.append((x, left, (*got, ids[:k])))
        if len(states) > 3000:
            return None
    return states


def copies(*all):
    got = kinds_flipped(*all)
    return part('core')(*all) if got is None else got


def kinds_flipped(w, v, cap, start, near, ratio, take, lam, upper, best):
    """Best flips when near holds many copies of a few kinds, or None when that needs core.py.

    A kind other than the break item's costs its loss for each copy flipped, so within the gap few
    counts are possible. Copies of the break item cost nothing: they fill whatever room is left.
    When the gap allows too many states, a listing with a smaller loss finds a better set first,
    and the gap that is left is tried again.
    """
    gap = upper - best - 1
    kinds = {}
    for i in near:
        kinds.setdefault((w[i], v[i]), []).append(i)
    a, c = key = w[near[0]], v[near[0]]  # no loss: the break item, or as good
    free = sorted(kinds.pop(key), key=take.__getitem__)  # those not taken come first
    held = sum([take[i] for i in free])
    out = len(free) - held
    moves = []
    for (wt, val), ids in kinds.items():
        d = (wt << SH) + val
        held_here = sum([take[i] for i in ids])
        if held_here:
            if held_here < len(ids):
                return None  # as good a ratio as the break item's: some copies are in, some out
            d = -d
        moves.append((d, abs(val - lam * wt), ids))
    pick = None
    most = gap
    for _ in range(9):  # kinds with equal ratios lose nothing, so a smaller loss may never do
        states = listing(start, most, moves)
        if not states:
            most /= 4
            continue
        old = best
        for x, left, got in states:
            k = (cap - (x >> SH)) // a
            if k > out:
                k = out
            z = (x & MASK) + k * c
            if z > best and k + held >= 0:
                best = z
                pick = got, k
        gap -= best - old
        if gap <= most:
            break
        if best == old:
            return None
        most = gap
    else:
        return None
    if not pick:
        return ()
    got, k = pick
    flip = [i for ids in got for i in ids]
    return flip + (free[:k] if k >= 0 else free[k:])
