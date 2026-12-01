# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Per-world quotas for the shared hydroelastic work and face buffers."""

import warp as wp

OVERFLOW_HYDROELASTIC_PAIRS = 1 << 5
OVERFLOW_HYDROELASTIC_WORK = 1 << 6
OVERFLOW_HYDROELASTIC_FACES = 1 << 7
OVERFLOW_HYDROELASTIC_HASHTABLE = 1 << 8

# Quota stages: broad-phase blocks, the four iso-refinement levels, contact faces.
STAGE_COUNT = 6
STAGE_FACES = 5


@wp.struct
class HydroelasticWorldCapacity:
    shape_world: wp.array[wp.int32]
    # Indexed [world, stage]; the last world holds pairs of two global shapes.
    quota: wp.array2d[wp.int32]
    demand: wp.array2d[wp.int64]
    overflow: wp.array[wp.int32]


@wp.func
def reserve_world_capacity(pair: wp.vec2i, stage: int, count: int, capacity: HydroelasticWorldCapacity) -> bool:
    """Charge ``count`` items to the world of ``pair`` and return whether they fit its quota."""
    # A pair with one global shape belongs to the other shape's world.
    world = wp.max(capacity.shape_world[pair[0]], capacity.shape_world[pair[1]])
    if world < 0:
        world = capacity.quota.shape[0] - 1
    start = wp.atomic_add(capacity.demand, world, stage, wp.int64(count))
    limit = wp.int64(capacity.quota[world, stage])
    if start + wp.int64(count) <= limit:
        return True
    # Only the reservation that crosses the quota reports it.
    if start <= limit:
        bit = OVERFLOW_HYDROELASTIC_WORK
        if stage == STAGE_FACES:
            bit = OVERFLOW_HYDROELASTIC_FACES
        wp.atomic_or(capacity.overflow, world, bit)
    return False


@wp.kernel(enable_backward=False)
def limit_world_work(
    grid_size: int,
    stage: int,
    active: wp.array[wp.int32],
    pairs: wp.array[wp.vec2i],
    records: wp.array[wp.vec3ui],
    capacity: HydroelasticWorldCapacity,
    counts: wp.array[wp.int32],
    masks: wp.array[wp.uint8],
):
    """Drop the per-item output counts of a stage that exceed their world's quota."""
    for tid in range(wp.tid(), wp.min(active[0], counts.shape[0]), grid_size):
        count = counts[tid]
        if count > 0:
            # Broad-phase counts are per pair; refinement counts are per record.
            pair_id = tid
            if stage > 0:
                pair_id = wp.int32(records[tid][2])
            if not reserve_world_capacity(pairs[pair_id], stage, count, capacity):
                counts[tid] = 0
                if stage > 0:
                    masks[tid] = wp.uint8(0)


@wp.kernel(enable_backward=False)
def latch_world_peak_usage(capacity: HydroelasticWorldCapacity, peak_usage: wp.array2d[wp.float32]):
    world, stage = wp.tid()
    quota = capacity.quota[world, stage]
    if quota > 0:
        column = 1
        if stage == 0:
            column = 0
        elif stage == STAGE_FACES:
            column = 2
        wp.atomic_max(peak_usage, world, column, wp.float32(capacity.demand[world, stage]) / wp.float32(quota))
