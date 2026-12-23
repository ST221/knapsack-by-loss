"""Exact 0/1 knapsack, many instances a file.

Plain instances: price every unit of weight at the ratio of the break item;
each item then has a loss, what it costs to go against that price. Items whose loss closes the gap
to the best set found are fixed. The others are split into two halves; in each half every subset
with little enough loss is listed, and the two lists are matched. A first try with the items next to
the break item finds a good set, so that few items are left to look at. A set of flips is one
integer: weight * 2^46 + value, then one bit an item. Many copies of a few items are packed into
bundles of several copies first (bundles), and the few instances with too many subsets go to the
expanding core (core.py).

Where value is weight plus a constant, or a multiple of weight, the bound is a target weight (with
a number of items): exchanges are matched in pairs to hit the target exactly, which proves the
optimum (by_weight and by_multiple). When no pair hits, the general method decides.

by_weight, by_multiple and bundles stand as text at the end and are compiled only when an instance
needs them.
"""
import os
from _bisect import bisect_left, bisect_right
from _operator import truediv
from itertools import accumulate, compress

SH = 46  # bits for the value
every = []  # 0, 1, 2, ... shared by all instances, as long as the longest so far


def part(name):
    """A function most instances do without: compiled when first needed, the rare ones read from a file."""
    if name not in globals():
        exec(TEXT.get(name) or os.read(os.open(__file__[:-7] + name + '.py', 0), 9999), globals())
    return globals()[name]


def grow(half, most, base):
    """base plus every subset of half (loss, change) whose losses add up to most or less."""
    sums = [base]
    lost = [0.0]
    left = -1
    for r, d in reversed(half):  # large losses first keep the lists short for longest
        lost += [y + q for y in lost if y <= left]  # one item late: nobody reads the last list
        q = r
        left = most - q
        sums += [x + d for x, y in zip(sums, lost) if y <= left]
        if len(sums) > 8000:
            return None
    return sums


def solve(w, v, cap):
    n = len(w)
    total = sum(w)
    if total <= cap:
        return range(n)
    if cap * 5 < total and max(w) > cap:
        v = [b if a <= cap else 0 for a, b in zip(w, v)]  # worth nothing, so never chosen
    elif n > 2:
        plus = v[0] - w[0]
        kind = (plus and all(b - a == plus for a, b in zip(w, v)) and 'by_weight'
                or all(b * w[0] == v[0] * a for a, b in zip(w, v)) and 'by_multiple')
        if kind and (got := part(kind)(w, cap, plus)):
            return got
    if min(w[:9]) * 2 > max(w[:9]) and min(w) * 2 > max(w):
        # Weights much alike: no set holds more items than the lightest ones that fit together, so
        # that many of the most valuable items are the best set if they fit.
        top = sorted(range(n), key=v.__getitem__, reverse=True)[:bisect_right(list(accumulate(sorted(w))), cap)]
        if sum([w[i] for i in top]) <= cap:
            return top
    every.extend(range(len(every), n))
    ratio = list(map(truediv, v, w))
    lo = -1e99
    hi = 1e99
    if n > 400:
        # Guess the ratio of the break item from a sample, then sort only a band around it.
        step = n // 400 + 1
        some = ratio[::step]
        ws = w[::step]
        pick = sorted(range(len(ws)), key=some.__getitem__, reverse=True)
        run = list(accumulate([ws[i] for i in pick]))
        at = bisect_right(run, cap * run[-1] / total)
        if at > 19:
            hi = some[pick[at - 20]]
        if at < len(ws) - 20:
            lo = some[pick[at + 20]]
    while True:
        take = [r >= lo for r in ratio]
        band = [i for i in compress(every, take) if ratio[i] <= hi]
        band.sort(key=ratio.__getitem__, reverse=True)
        pre = [0, *accumulate([w[i] for i in band])]
        room = cap - sum(compress(w, take)) + pre[-1]
        if 0 <= room < pre[-1]:
            break
        lo = -1e99  # a bad guess: sort them all
        hi = 1e99
    value = sum(v)  # stands for the value of take: only differences count, and none goes below 0
    b = bisect_right(pre, room) - 1
    for i in band[b:]:
        take[i] = False
    room -= pre[b]
    lam = ratio[band[b]]
    upper = value + room * lam + 0.02  # bound of the relaxation, rounding included
    # Greedy fill after the break item gives the first set to beat.
    best = value
    extra = []
    left = room
    for i in band[b:b + 200]:
        if w[i] <= left:
            left -= w[i]
            best += v[i]
            extra.append(i)
    start = (cap - room << SH) + value
    # A set is worth the bound minus the losses of its flips (and of its free room), so once the
    # best set is within most of the bound, subsets losing more than most cannot matter. The first
    # try takes items next to the break item only: it mostly brings the best set close to the bound,
    # and then few items have a loss inside the gap.
    near = band[max(b - 30, 0):b + 30]
    packs = {}
    few = len({(w[i], v[i]) for i in near}) * 4 < len(near) * 3
    whole = few or len(near) == n
    if few:
        near, w, v, start = part('bundles')(w, v, ratio, take, packs, start, extra, lam, upper - best - 1)
    size = 20
    most = -1
    # One more unit of value needs a gap of 0.02, less at most 0.005 of rounding. Stopping below 0.01
    # also keeps the break item, whose loss is 0 but for rounding, inside every gap that is searched.
    while (gap := upper - best - 1) >= 0.01 and not (whole and gap <= most):
        if most >= 0 and not whole:
            # Every item that can change sides; outside the band those are light.
            far = int(gap / (min(hi - lam, lam - lo) or 1e-99))  # whole: compares faster
            near = band + list(compress(every, [a <= far for a in w]))
            whole = True
        loss = {i: x for i in near if (x := abs(v[i] - lam * w[i])) <= gap}
        near = sorted(loss, key=loss.__getitem__)
        most = min(gap, max(most * 2, loss[near[size - 1]])) if len(near) > size else gap
        size += 4
        # Every subset of ids that loses little enough, from two halves matched by weight; the
        # low m bits of a sum name the items flipped.
        ids = [i for i in near if loss[i] <= most]
        m = len(ids)
        use = [(loss[i], ((w[i] << SH) + v[i] << m) * (-1 if take[i] else 1) + (1 << k)) for k, i in enumerate(ids)]
        one = grow(use[::2], most, start << m)
        two = one and grow(use[1::2], most, 0)
        if two:
            # For each weight the best value among the sums of two that are no heavier; changes of
            # value can be negative, so they are lifted by lift.
            lift = 1 << SH + m - 1
            mask = lift * 2 - 1
            two.sort()
            top = [0, *accumulate([y + lift & mask for y in two], max)]
            end = cap + 1 << SH + m
            z = max([x + top[bisect_left(two, end - x)] & mask for x in one]) - lift
            if z >> m > best:
                best = z >> m
                extra = [i for k, i in enumerate(ids) if z >> k & 1]
        elif whole:
            extra = part('core')(w, v, cap, start, near, ratio, take, lam, upper, best) or extra
            break
    for i in extra:
        for k in packs.get(i, (i,)):
            take[k] = not take[k]
    return list(compress(every, take[:n]))


TEXT = {
    'by_multiple': r'''
def by_multiple(w, cap, _):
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
            held = sum([w[i] for i in ids[:size]]) >> 1
            aim = cap - held
            got = []
            for i in ids[size:]:
                if w[i] <= aim:
                    aim -= w[i]
                    got.append(i)
            sums = [0]
            for i in ids[half:size]:
                sums += [x + w[i] for x in sums]
            first = [aim + held]
            for i in ids[:half]:
                first += [x - w[i] for x in first]
            for x in {*first}.intersection(sums):
                pick = first.index(x) + (sums.index(x) << half)
                return got + [i for k, i in enumerate(ids[:size]) if pick >> k & 1]
            ids = ids[17:] + ids[:17]
    return part('fill')(w, cap)
''',
    'by_weight': r'''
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
        b.sort()
        for x in a:
            y = aim - (x >> na)
            k = bisect_left(b, y + light << nb) - light  # the nearest one on the side that is allowed
            if 0 <= k < len(b) and (far := abs((b[k] >> nb) - y)) < miss:
                miss = far
                pair = x, b[k]
        if not miss:
            break
    if pair and bound - miss >= bounds[-2][0]:
        x, y = pair
        return [i for k, i in enumerate(base) if not x >> k & 1] + [i for k, i in enumerate(rest) if y >> k & 1]
''',
    'bundles': r'''
def bundles(w, v, ratio, take, packs, start, extra, lam, gap):
    """Many copies of a few items: bundles of them stand in as new items at the end of the lists.

    Only items that lose no more than the gap are taken. Halving what is left of a kind keeps every
    count of copies within reach. The break item's kind may be partly in the set: it starts with
    none, and extra, the flips to the best set so far, puts those back.
    """
    loss = [abs(c - lam * a) for a, c in zip(w, v)]
    i = loss.index(min(loss))
    a = w[i]
    c = v[i]
    kinds = {}
    for i in [i for i, x in enumerate(loss) if x <= gap]:
        if take[i] and w[i] == a and v[i] == c:
            take[i] = False
            start -= (a << SH) + c
            extra.append(i)
        kinds.setdefault((w[i], v[i], take[i]), []).append(i)
    w = w[:]
    v = v[:]
    near = []
    for ids in kinds.values():
        i = ids[0]
        while ids:
            k = len(ids) + 1 >> 1
            near.append(len(w))
            packs[len(w)] = ids[:k]
            ids = ids[k:]
            w.append(w[i] * k)
            v.append(v[i] * k)
            ratio.append(ratio[i])
            take.append(take[i])
    return near, w, v, start
''',
}


def main():
    name = os.listdir('/input')[0]
    f = os.open('/input/' + name, 0)
    a = []
    rest = b''
    while text := os.read(f, 32768):  # piece by piece takes less fresh memory
        text = rest + text
        end = text.rfind(b'\n') + 1
        a += map(int, text[:end].split())
        rest = text[end:]
    pos = 1
    out = ''
    for _ in range(a[0]):
        end = pos + 2 + 2 * a[pos]
        got = tuple(solve(a[pos + 2:end:2], a[pos + 3:end:2], a[pos + 1]))
        pos = end
        out += '%d' % len(got) + ' %d' * len(got) % got + '\n'  # quicker than joining strings
    f = os.open('/output/' + name[:-3] + '.out', os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    os.write(f, out.encode())
    os._exit(0)


if __name__ == '__main__':
    main()
