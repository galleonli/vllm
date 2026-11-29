# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.scheduler import Scheduler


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
