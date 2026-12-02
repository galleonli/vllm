# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace
from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError

from tests.v1.core.test_loop_depth import depth_requests, loop_cache_config
from tests.v1.core.utils import (
    create_requests,
    create_scheduler,
    new_sliding_window_layer,
)
from vllm.config import VllmConfig
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus


def loop_scheduler(mode, *, slots=5, speculative=False):
    class LoopScheduler(Scheduler):
        def __init__(self, **kwargs):
            model = kwargs["vllm_config"].model_config
            model.max_loop_passes = 5
            model.loop_batching = mode
            model.loop_prefix_reuse = "full"
            kwargs["kv_cache_config"] = loop_cache_config(5)
            super().__init__(**kwargs)

    return create_scheduler(
        scheduler_cls=LoopScheduler,
        enable_prefix_caching=True,
        max_num_seqs=slots,
        max_model_len=128,
        max_num_batched_tokens=128,
        num_speculative_tokens=1 if speculative else None,
    )


def requests_at_depths(depths):
    requests = create_requests(len(depths), num_tokens=17)
    for req, depth in zip(requests, depths, strict=True):
        req.loop_depth = depth
        req.cache_salt = f"vllm.loop_depth:{depth}:fixture"
        req.block_hashes.clear()
        req.update_block_hashes()
    return requests


def advance(scheduler):
    step = scheduler.schedule()
    ids = list(step.num_scheduled_tokens)
    scheduler.update_from_output(
        step,
        ModelRunnerOutput(
            req_ids=ids,
            sampled_token_ids=[[42] for _ in ids],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    return step


def test_sliced_five_depths_get_service():
    scheduler = loop_scheduler("sliced")
    requests = requests_at_depths(range(1, 6))
    for req in requests:
        scheduler.add_request(req)
    served = set()
    for _ in range(5):
        step = advance(scheduler)
        assert step.decode_depths is None
        assert {
            scheduler.requests[r].loop_depth for r in step.num_scheduled_tokens
        } == {step.loop_depth}
        served.add(step.loop_depth)
    assert served == set(range(1, 6))


@pytest.mark.parametrize("mode", ["sliced", "merged"])
def test_abort_releases_every_visited_group(mode):
    scheduler = loop_scheduler(mode)
    pool = scheduler.kv_cache_manager.block_pool
    initial = pool.get_num_free_blocks()
    requests = requests_at_depths([1, 3])
    for req in requests:
        scheduler.add_request(req)
    for _ in requests:
        advance(scheduler)
    step = advance(scheduler)
    if mode == "merged":
        assert step.decode_depths == {r.request_id: r.loop_depth for r in requests}
    for req in requests:
        groups = scheduler.kv_cache_manager.get_blocks(req.request_id).blocks
        assert [bool(g) for g in groups] == [
            i <= req.loop_depth for i in range(len(groups))
        ]
        pages = [p for group in groups for p in group]
        scheduler.finish_requests(req.request_id, RequestStatus.FINISHED_ABORTED)
        assert all(p.ref_cnt == 0 for p in pages)
    assert pool.get_num_free_blocks() == initial


def test_preempt_resume_repeats_cross_depth_lookup():
    scheduler = loop_scheduler("sliced")
    manager = scheduler.kv_cache_manager
    initial = manager.block_pool.get_num_free_blocks()
    source, target = depth_requests(1, 3)
    assert manager.allocate_slots(source, 16) is not None
    scheduler.add_request(target)
    advance(scheduler)
    served = target.last_loop_service
    assert (target.loop_prefix_source_depth, target.loop_prefix_hit_tokens) == (1, 16)
    pages = [p for g in manager.get_blocks(target.request_id).blocks for p in g]
    source_ids = {
        p.block_id for g in manager.get_blocks(source.request_id).blocks for p in g
    }
    scheduler.running.remove(target)
    scheduler._preempt_request(target, served)
    assert target.status == RequestStatus.PREEMPTED
    assert (target.loop_depth, target.last_loop_service) == (3, served)
    assert (target.loop_prefix_source_depth, target.loop_prefix_hit_tokens) == (1, 16)
    for p in pages:
        assert p.ref_cnt == int(p.block_id in source_ids)
    advance(scheduler)
    assert target.status == RequestStatus.RUNNING
    assert target.last_loop_service >= served
    assert (
        target.loop_depth,
        target.loop_prefix_source_depth,
        target.loop_prefix_hit_tokens,
    ) == (3, 1, 16)
    scheduler.finish_requests(target.request_id, RequestStatus.FINISHED_ABORTED)
    manager.free(source)
    assert manager.block_pool.get_num_free_blocks() == initial


@pytest.mark.parametrize(
    "order", ["source-first", "target-first", "evict-before-lookup"]
)
@pytest.mark.parametrize(
    "mode,source_depth,target_depth,target_refs", [("down", 3, 1, 1), ("full", 1, 3, 3)]
)
def test_alias_lifetime(order, mode, source_depth, target_depth, target_refs):
    manager = KVCacheManager(loop_cache_config(3), 64, 16, 16, loop_prefix_reuse=mode)
    source, target = depth_requests(source_depth, target_depth)
    pool = manager.block_pool
    initial = pool.get_num_free_blocks()
    assert manager.allocate_slots(source, 16) is not None
    page = manager.get_blocks(source.request_id).blocks[1][0]
    if order == "evict-before-lookup":
        manager.free(source)
        assert page.ref_cnt == 0
        # Normal pool allocation recycles even the most recently freed cached page.
        allocated = pool.get_new_blocks(initial)
        assert page in allocated
        assert manager.get_computed_blocks(target)[1] == 0
        pool.free_blocks(allocated)
    else:
        blocks, hits, _ = manager.get_computed_blocks(target)
        assert hits == 16
        assert manager.allocate_slots(target, 1, hits, blocks) is not None
        assert page.ref_cnt == 1 + target_refs
        first, second = (
            (source, target) if order == "source-first" else (target, source)
        )
        manager.free(first)
        assert page.ref_cnt == (target_refs if first is source else 1)
        manager.free(second)
    assert page.ref_cnt == 0
    assert pool.get_num_free_blocks() == initial


def test_window_releases_one_shared_reference():
    cache = loop_cache_config(3)
    policy = new_sliding_window_layer(sliding_window=17).manager_config
    cache.kv_cache_groups[1:] = [
        replace(group, manager_config=policy) for group in cache.kv_cache_groups[1:]
    ]
    manager = KVCacheManager(cache, 64, 16, 16, loop_prefix_reuse="full")
    source, target = depth_requests(1, 3)
    assert manager.allocate_slots(source, 16) is not None
    prefix, hits, _ = manager.get_computed_blocks(target)
    assert hits == 16
    assert manager.allocate_slots(target, 17, hits, prefix) is not None
    groups = manager.coordinator.single_type_managers
    page = groups[1].req_to_blocks[target.request_id][0]
    groups[2].remove_skipped_blocks(target.request_id, 32)
    assert groups[2].req_to_blocks[target.request_id][0].is_null
    assert groups[3].req_to_blocks[target.request_id][0] is page
    assert groups[1].req_to_blocks[source.request_id][0] is page
    assert page.ref_cnt == 3
    manager.free(target)
    assert page.ref_cnt == 1
    manager.free(source)
    assert page.ref_cnt == 0


@pytest.mark.parametrize("capacity,admitted", [(5, False), (6, True), (7, True)])
def test_alias_capacity_boundary(capacity, admitted):
    manager = KVCacheManager(
        loop_cache_config(3, capacity + 1), 64, 16, 16, loop_prefix_reuse="full"
    )
    source, target = depth_requests(1, 3)
    assert manager.allocate_slots(source, 16) is not None
    manager.free(source)
    blocks, hits, _ = manager.get_computed_blocks(target)
    assert hits == 16
    result = manager.allocate_slots(target, 1, hits, blocks)
    assert (result is not None) == admitted
    if admitted:
        assert manager.block_pool.get_num_free_blocks() == capacity - 6
        manager.free(target)
    assert manager.block_pool.get_num_free_blocks() == capacity


@pytest.mark.parametrize(
    "mode,source_depth,target_depth", [("down", 3, 1), ("full", 1, 3)]
)
def test_distinct_fixture_salts_do_not_match(mode, source_depth, target_depth):
    manager = KVCacheManager(loop_cache_config(3), 64, 16, 16, loop_prefix_reuse=mode)
    source, target = depth_requests(source_depth, target_depth)
    target.cache_salt = f"vllm.loop_depth:{target_depth}:fixture-B"
    target.block_hashes.clear()
    target.update_block_hashes()
    assert manager.allocate_slots(source, 16) is not None
    assert manager.get_computed_blocks(target)[1] == 0
    manager.free(source)


@pytest.mark.parametrize(
    "mode,queue,slots,prefill,incomplete,speculative,merge",
    [
        ("merged", None, 3, False, False, False, True),
        ("sliced", None, 3, False, False, False, False),
        ("merged", "waiting", 2, False, False, False, True),
        ("merged", "waiting", 3, False, False, False, False),
        ("merged", "kv_holding_waiting", 3, False, False, False, False),
        ("merged", "async_kv_waiting", 3, False, False, False, False),
        ("merged", None, 3, True, False, False, False),
        ("merged", None, 3, False, True, False, False),
        ("merged", None, 3, False, False, True, False),
    ],
)
def test_merge_decision(mode, queue, slots, prefill, incomplete, speculative, merge):
    scheduler = loop_scheduler(mode, slots=slots, speculative=speculative)
    first, second, pending = requests_at_depths([2, 1, 3])
    with patch.object(
        scheduler, "_pick_loop_depth", wraps=scheduler._pick_loop_depth
    ) as pick:
        for req in (first, second):
            scheduler.add_request(req)
        advance(scheduler)
        pick.assert_called_once()  # Empty running queue on the first step.
        advance(scheduler)
        first.is_prefill_chunk = prefill
        if incomplete:
            first.num_computed_tokens = first.num_prompt_tokens - 1
        if queue:
            scheduler.add_request(pending)
            if queue != "waiting":
                scheduler.waiting.remove_requests([pending])
                getattr(scheduler, queue).add_request(pending)
        pick.reset_mock()
        step = scheduler.schedule()
        assert (pick.call_count == 0) == merge
        assert step.decode_depths == (
            {first.request_id: 2, second.request_id: 1} if merge else None
        )


def test_empty_selected_step_gives_another_depth_a_turn():
    scheduler = loop_scheduler("sliced")
    first, second = requests_at_depths([1, 2])
    for req in (first, second):
        scheduler.add_request(req)
    advance(scheduler)
    advance(scheduler)
    # Both requests are eligible, but a paused scheduler has zero token budget.
    scheduler.set_pause_state(PauseState.PAUSED_ALL)
    empty = scheduler.schedule()
    assert empty.num_scheduled_tokens == {}
    missed = empty.loop_depth
    assert missed in scheduler.loop_depth_misses
    scheduler.set_pause_state(PauseState.UNPAUSED)
    served = advance(scheduler)
    assert served.num_scheduled_tokens
    assert served.loop_depth != missed
    assert not scheduler.loop_depth_misses


def test_uniform_merged_decode_uses_the_whole_graph_descriptor():
    scheduler = loop_scheduler("merged")
    for req in requests_at_depths([2, 2]):
        scheduler.add_request(req)
    advance(scheduler)
    step = scheduler.schedule()
    assert list(step.num_scheduled_tokens.values()) == [1, 1]
    assert step.decode_depths is None
    assert step.loop_depth == 2


@pytest.mark.xfail(
    strict=True, reason="准入排序的命中估计不计跨次数的命中，只影响排序"
)
def test_admission_probe_counts_reusable_prefix():
    # The admission ranking asks how many tokens the actual local lookup can reuse.
    manager = KVCacheManager(loop_cache_config(3), 64, 16, 16, loop_prefix_reuse="down")
    source, target = depth_requests(3, 1)
    assert manager.allocate_slots(source, 16) is not None
    estimated = manager.get_num_cached_tokens(target)
    _, actual, _ = manager.get_computed_blocks(target)
    manager.free(source)
    assert actual == 16
    assert estimated == actual


@pytest.mark.parametrize("value", [True, False, "2", 2.0, None])
def test_http_loop_depth_keeps_strict_integer_type(value):
    with pytest.raises(ValidationError, match="loop_depth must be an integer"):
        CompletionRequest(model="fixture", prompt=[1], vllm_xargs={"loop_depth": value})
    valid = CompletionRequest(model="fixture", prompt=[1], vllm_xargs={"loop_depth": 2})
    assert valid.vllm_xargs == {"loop_depth": 2}


def test_default_loop_depth_respects_service_limit():
    processor = Mock(spec=InputProcessor)
    processor.model_config = Mock()
    processor.model_config.max_loop_passes = 2
    processor.model_config.hf_text_config.loop_config = {"num_passes": 3}
    processor.vllm_config = Mock()
    processor.tokenizer = None
    processor.generation_config_fields = {}
    processor.renderer = Mock()
    processor.renderer.get_eos_token_id.return_value = None

    request = InputProcessor.process_inputs(
        processor,
        "req",
        {"type": "token", "prompt_token_ids": [1, 2]},
        SamplingParams(max_tokens=1),
        ("generate",),
    )
    assert request.sampling_params.extra_args["loop_depth"] == 2
    assert request.cache_salt == "vllm.loop_depth:2:"


@pytest.mark.parametrize(
    ("batching", "limit", "lora", "speculative", "message"),
    [
        ("merged", 3, Mock(), None, "--loop-batching merged is incompatible with LoRA"),
        (
            "sliced",
            3,
            None,
            Mock(),
            "--max-loop-passes is incompatible with speculative decoding",
        ),
    ],
)
def test_incompatible_loop_service_options(batching, limit, lora, speculative, message):
    config = Mock(spec=VllmConfig)
    config.model_config = Mock(
        is_submodel_config=False, loop_batching=batching, max_loop_passes=limit
    )
    config.lora_config = lora
    config.speculative_config = speculative
    with pytest.raises(ValueError, match=message):
        VllmConfig.__post_init__(config)
