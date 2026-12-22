"""A set of a given size and exact weight, from the middle of the range, by exchanging a few items."""


def hit(w, inside, outside, need):
    """Exchange one or two items each way so that the weight grows by exactly need."""
    for turn in range(40):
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


def exchange(w, order, low, count, cap):
    """Start from the heaviest run of count neighbours by weight that fits."""
    lo, hi = 0, len(w) - count
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if low[mid + count - 1] - low[mid - 1] <= cap:
            lo = mid
        else:
            hi = mid - 1
    size = low[lo + count - 1] - (low[lo - 1] if lo else 0)
    return hit(w, order[lo:lo + count], order[:lo] + order[lo + count:], cap - size)
