# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded structural candidates for an offline head-partition experiment.

This is not a runtime performance predictor. ``query_tiles`` and ``slots``
describe a proposed kernel schedule, not a launch-grid measurement. Serial
calls add rounded waves; concurrent calls may share a partially occupied wave.
"""


def wave_partitions(heads: int, query_tiles: int, slots: int, *, concurrent=False) -> tuple[tuple[int, ...], ...]:
    """Construct at most seven serial or nine concurrent-capable partitions.

    Sample one wave and one-sixth, one-third and half of the whole wave budget.
    The extra small boundary leaves room for two efficient pipeline edges.
    Floor onto the head lattice; do not enumerate heads or execute candidates.
    A partial first wave is useful only when the full call has multiple waves.
    """
    if min(heads, query_tiles, slots) <= 0:
        raise ValueError("heads, query_tiles and slots must be positive")
    whole = -(-heads * query_tiles // slots)
    if heads < 2 or whole < 2:
        return ()

    def waves(parts):
        return sum(-(-h * query_tiles // slots) for h in parts)

    budgets = (1, -(-whole // 6), -(-whole // 3), max(1, whole // 2))
    edges = sorted({max(1, min(heads // 2, w * slots // query_tiles)) for w in budgets})
    pairs = sorted(((h, heads - h) for h in edges), key=lambda p: (waves(p), p[0]))
    small = edges[:2]
    triples = [(h, heads - 2 * h, h) for h in small if 2 * h < heads]
    if len(small) == 2 and sum(small) < heads:
        # A larger first group can cover incoming Q/K/V while a smaller final
        # group shortens the output return. The cost model evaluates that trade.
        tail, front = small
        triples.append((front, heads - front - tail, tail))
    result = [*pairs, *triples]
    if concurrent:
        # The first head count above one full wave can share its partial last
        # wave with another kernel. Serial wave rounding alone misses it.
        edge = max(1, -(-slots // query_tiles))
        if 2 * edge < heads:
            result.extend(((edge, heads - edge), (edge, heads - 2 * edge, edge)))
    return tuple(dict.fromkeys(result))
