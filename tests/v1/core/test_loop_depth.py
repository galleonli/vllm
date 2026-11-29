# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from tests.v1.core.utils import create_requests, new_kv_cache_layer
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_layout import KVCacheLayout


def test_oldest_eligible_request_selects_batch_depth():
    def request(depth, served):
        return SimpleNamespace(
            loop_depth=depth,
            last_loop_service=served,
            next_decode_eligible_step=0,
            done=False,
        )

    a, b, c = request(1, 5), request(2, 2), request(3, 1)
    scheduler = SimpleNamespace(
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_loop_passes=5)),
        running=[a, b],
        waiting=[c],
        kv_holding_waiting=[],
        async_kv_waiting=[],
        _pause_state=PauseState.UNPAUSED,
        _needs_no_more_steps=lambda req: req.done,
        max_num_active_reqs=3,
        current_step=5,
        num_waiting_for_streaming_input=0,
        loop_depth_misses={},
    )
    assert Scheduler._pick_loop_depth(scheduler) == 3
    scheduler.loop_depth_misses[3] = 5
    assert Scheduler._pick_loop_depth(scheduler) == 2
    scheduler.max_num_active_reqs = 2
    b.done = True
    assert Scheduler._pick_loop_depth(scheduler) == 1
    a.next_decode_eligible_step = 6
    assert Scheduler._pick_loop_depth(scheduler) is None


def loop_cache_config(maximum, num_blocks=128):
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_loop_passes=maximum,
            hf_text_config=SimpleNamespace(
                loop_config={"core_start": 1, "core_end": 2}
            ),
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        cache_config=SimpleNamespace(
            prefix_cache_retention_interval=None,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC,
        ),
    )
    layer = new_kv_cache_layer()
    owners = {"model.layers.0.attn": layer, "model.layers.1.attn": layer}
    for p in range(1, maximum):
        owners[f"model.layers.1.attn.pass{p}"] = layer
    builder = DefaultKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(config, owners)
    cache = builder.get_kv_cache_config_from_groups(
        config, groups, num_blocks=num_blocks
    )
    assert [g.min_loop_depth for g in groups] == [1, *range(1, maximum + 1)]
    assert all(
        t.size == num_blocks * layer.spec.page_size_bytes
        for t in cache.kv_cache_tensors
    )

    return cache


@pytest.mark.parametrize("maximum", [3, 5])
def test_loop_pass_groups_use_distinct_blocks_only_for_visited_layers(maximum):
    cache = loop_cache_config(maximum)
    groups = cache.kv_cache_groups
    manager = KVCacheManager(cache, 64, 16, 16)
    requests = create_requests(3, num_tokens=33, same_prompt=True)
    shallow, deep, repeated = requests
    shallow.loop_depth = repeated.loop_depth = 2
    deep.loop_depth = 3
    live_ids = set()
    for req in (shallow, deep):
        assert manager.allocate_slots(req, 33, full_sequence_must_fit=True) is not None
        ids = manager.get_block_ids(req.request_id)
        assert [len(row) for row in ids] == [
            3 if group.min_loop_depth <= req.loop_depth else 0 for group in groups
        ]
        allocated = [i for row in ids for i in row]
        assert len(set(allocated)) == 3 * (req.loop_depth + 1)
        assert live_ids.isdisjoint(allocated)
        live_ids.update(allocated)
        if req is shallow:
            blocks, hits, _ = manager.get_computed_blocks(repeated)
            assert hits == 32
            assert all(not row for row in blocks.blocks[3:])
    manager.free(shallow)
    manager.free(deep)
    blocks, hits, _ = manager.get_computed_blocks(repeated)
    assert hits == 32
    assert all(not row for row in blocks.blocks[3:])
    assert manager.allocate_slots(repeated, 1, hits, blocks) is not None
    manager.free(repeated)


def depth_requests(j, k):
    source, target = create_requests(2, num_tokens=49, same_prompt=True)
    for req, depth in ((source, j), (target, k)):
        req.loop_depth = depth
        req.cache_salt = f"vllm.loop_depth:{depth}:tenant"
        req.block_hashes.clear()
        req.update_block_hashes()
    return source, target


@pytest.mark.parametrize(
    "mode,j,k,reused",
    [
        ("off", 3, 2, False),
        ("off", 3, 3, True),
        ("down", 3, 2, True),
        ("down", 5, 3, True),
        ("down", 2, 3, False),
        ("full", 2, 3, True),
        ("full", 1, 3, True),
        ("full", 3, 3, True),
    ],
)
def test_cross_depth_page_ownership(mode, j, k, reused):
    manager = KVCacheManager(loop_cache_config(5), 64, 16, 16, loop_prefix_reuse=mode)
    source, target = depth_requests(j, k)
    assert manager.allocate_slots(source, 16) is not None
    source_rows = manager.get_blocks(source.request_id).blocks
    prefix, hits, _ = manager.get_computed_blocks(target)
    assert hits == (16 if reused else 0)
    if not reused:
        return
    assert target.loop_prefix_source_depth == j
    assert manager.allocate_slots(target, 17, hits, prefix) is not None
    target_rows = manager.get_blocks(target.request_id).blocks
    new_ids = set()
    for i, row in enumerate(target_rows):
        if i > k:
            assert not row
            continue
        assert row[0] is source_rows[min(i, j)][0]
        for block in row[1:]:
            assert block.ref_cnt == 1 and block.block_id not in new_ids
            new_ids.add(block.block_id)
    last_page = source_rows[j][0]
    assert last_page.ref_cnt == 1 + max(0, k - j + 1)
    if j != k:
        assert manager.block_pool.get_cached_block(target.block_hashes[1], [0]) is None
    manager.free(source)
    assert last_page.ref_cnt == max(0, k - j + 1)
    manager.free(target)
    assert last_page.ref_cnt == 0


def test_partial_tail_aliases_get_separate_writable_copies():
    manager = KVCacheManager(loop_cache_config(3), 64, 16, 16, loop_prefix_reuse="full")
    source, target = depth_requests(1, 3)
    assert manager.allocate_slots(source, 16) is not None
    prefix, hits, _ = manager.get_computed_blocks(target)
    assert hits == 16
    # Exercise the CoW primitive at a writable sub-block boundary directly.
    assert manager.allocate_slots(target, 1, 8, prefix) is not None
    copies, pinned = manager.take_kv_cache_block_copies()
    assert len(copies) == 4
    target_ids = manager.get_block_ids(target.request_id)
    assert len({row[0] for row in target_ids}) == 4
    source_block = prefix.blocks[1][0]
    assert sum(pair.src_block_id == source_block.block_id for pair in copies) == 3
    manager.free(source)
    manager.free(target)
    assert source_block.ref_cnt == 3
    manager.block_pool.free_blocks(pinned)
    assert source_block.ref_cnt == 0


def test_cross_depth_alias_admission_counts_evictable_pages_once():
    # Six usable physical pages: two source pages plus four new suffix pages.
    manager = KVCacheManager(
        loop_cache_config(3, 7), 64, 16, 16, loop_prefix_reuse="full"
    )
    source, target = depth_requests(1, 3)
    assert manager.allocate_slots(source, 16) is not None
    manager.free(source)
    prefix, hits, _ = manager.get_computed_blocks(target)
    assert hits == 16
    assert manager.allocate_slots(target, 1, hits, prefix) is not None
    assert manager.block_pool.get_num_free_blocks() == 0
    manager.free(target)
    assert manager.block_pool.get_num_free_blocks() == 6


def test_cross_depth_lookup_preserves_client_cache_salt():
    manager = KVCacheManager(loop_cache_config(3), 64, 16, 16, loop_prefix_reuse="full")
    source, target = depth_requests(1, 3)
    assert manager.allocate_slots(source, 16) is not None
    target.cache_salt += ":different"
    target.block_hashes.clear()
    target.update_block_hashes()
    _, hits, _ = manager.get_computed_blocks(target)
    assert hits == 0


def test_cross_depth_rejects_different_physical_offsets():
    cache = loop_cache_config(3)
    cache.kv_cache_tensors[-1].offset += 1
    with pytest.raises(ValueError, match="physical layout differ"):
        KVCacheManager(cache, 64, 16, 16, loop_prefix_reuse="full")
