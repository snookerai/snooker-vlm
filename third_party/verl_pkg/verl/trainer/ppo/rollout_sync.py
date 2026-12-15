# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


def should_sync_rollout_weights(
    *,
    is_last_step: bool,
    test_freq: int,
    skip_final_rollout_sync: bool,
    validation_pending: bool = False,
) -> bool:
    """Return whether updated actor weights still have a rollout consumer."""
    final_validation_enabled = test_freq > 0 or validation_pending
    return not (is_last_step and skip_final_rollout_sync and not final_validation_enabled)


def should_run_validation(
    *,
    global_step: int,
    steps_per_epoch: int,
    test_freq: int,
    test_at_epoch_end: bool,
    is_last_step: bool,
) -> bool:
    """Combine step and epoch cadences without disabling epoch-only validation."""
    step_due = test_freq > 0 and (is_last_step or global_step % test_freq == 0)
    epoch_due = test_at_epoch_end and steps_per_epoch > 0 and global_step % steps_per_epoch == 0
    return step_due or epoch_due
