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


@pytest.mark.parametrize("maximum", [3, 5])
def test_loop_pass_groups_use_distinct_blocks_only_for_visited_layers(maximum):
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
    cache = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=128)
    assert [g.min_loop_depth for g in groups] == [1, *range(1, maximum + 1)]
    assert all(
        t.size == 128 * layer.spec.page_size_bytes for t in cache.kv_cache_tensors
    )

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
