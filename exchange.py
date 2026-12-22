"""A set of a given size and exact weight, from the middle of the range, by exchanging a few items."""


def exchange(w, order, low, count, cap):
    """Start from the heaviest run of count neighbours by weight that fits, then exchange one or two
    items each way so that the weight grows by exactly what is missing."""
    k = bisect_right(range(len(w) - count + 1), cap, key=lambda k: low[k + count] - low[k]) - 1
    need = cap - low[k + count] + low[k]
    inside = order[k:k + count]
    outside = order[:k] + order[k + count:]
    for turn in range(40):
        if not need:
            return inside
        # up to 17 items from each end
        moves = {w[j] - w[i]: (i, j) for i in inside[:17] + inside[17:][-17:] for j in outside[:17] + outside[17:][-17:]}
        pair = None
        if need in moves:
            pair = (moves[need],)
        else:
            for d in moves.keys() & {need - d for d in moves}:
                p = moves[d]
                q = moves[need - d]
                if p[0] != q[0] and p[1] != q[1]:
                    pair = p, q
                    break
        if pair:
            for i, j in pair:
                inside.remove(i)
                inside.append(j)
            return inside
        # Another start: exchange one item each way and look again.
        i = inside.pop(turn * 7 % count)
        j = outside.pop(turn * 5 % len(outside))
        inside.insert(0, j)
        outside.insert(0, i)
        need += w[i] - w[j]
