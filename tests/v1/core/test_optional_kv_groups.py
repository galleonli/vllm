# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import time

from tests.v1.core.utils import (
    create_requests,
    create_scheduler,
    new_kv_cache_group,
    new_kv_cache_layer,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus


def optional(args):
    return bool(args and args.get("extra_state"))


def cache(size=32, window=None):
    return KVCacheConfig(
        num_blocks=size,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["shared"], new_kv_cache_layer(sliding_window=window)),
            new_kv_cache_group(
                ["optional"], new_kv_cache_layer(), enabled_for=optional
            ),
        ],
    )


def request(use_extra=False):
    return create_requests(
        1,
        num_tokens=33,
        sampling_params=SamplingParams(
            max_tokens=8, extra_args={"extra_state": use_extra}
        ),
    )[0]


def scheduler():
    class TwoGroupScheduler(Scheduler):
        def __init__(self, **kwargs):
            kwargs["kv_cache_config"] = cache()
            super().__init__(**kwargs)

    return create_scheduler(
        scheduler_cls=TwoGroupScheduler,
        max_model_len=128,
        max_num_batched_tokens=128,
        enable_prefix_caching=True,
    )


def advance(sched):
    step = sched.schedule()
    ids = list(step.num_scheduled_tokens)
    sched.update_from_output(
        step,
        ModelRunnerOutput(
            req_ids=ids,
            sampled_token_ids=[[42] for _ in ids],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )


def test_preempt_and_resume_optional_group():
    sched = scheduler()
    req = request()
    pool = sched.kv_cache_manager
    sched.add_request(req)
    advance(sched)
    first, skipped = pool.get_blocks(req.request_id).blocks
    assert first and not skipped
    pages = list(first)
    sched.running.remove(req)
    sched._preempt_request(req, time.monotonic())
    assert req.status == RequestStatus.PREEMPTED and all(p.ref_cnt == 0 for p in pages)
    advance(sched)
    first, skipped = pool.get_blocks(req.request_id).blocks
    assert req.status == RequestStatus.RUNNING and first and not skipped


def test_abort_optional_group():
    sched = scheduler()
    req = request()
    free = sched.kv_cache_manager.block_pool.get_num_free_blocks
    initial = free()
    sched.add_request(req)
    advance(sched)
    assert free() < initial
    assert not sched.kv_cache_manager.get_blocks(req.request_id).blocks[1]
    sched.finish_requests(req.request_id, RequestStatus.FINISHED_ABORTED)
    assert free() == initial


def test_window_releases_pages_only_in_active_groups():
    manager = KVCacheManager(cache(window=17), 128, 16, 16)
    req = request()
    assert manager.allocate_slots(req, 33)
    page = manager.get_blocks(req.request_id).blocks[0][0]
    manager.coordinator.remove_skipped_blocks(req.request_id, 32, 33)
    kept, skipped = manager.get_blocks(req.request_id).blocks
    assert page.ref_cnt == 0 and kept[0].is_null and not skipped
    assert (
        req.request_id not in manager.coordinator.single_type_managers[1].req_to_blocks
    )


def test_nearly_full_pool_admits_only_request_that_fits():
    manager = KVCacheManager(cache(size=4), 128, 16, 16)
    deep = request(True)
    shallow = request()
    assert manager.allocate_slots(deep, 33) is None
    assert manager.allocate_slots(shallow, 33) is not None
    assert manager.block_pool.get_num_free_blocks() == 0
    manager.free(shallow)
    assert manager.block_pool.get_num_free_blocks() == 3
