# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The smoke set of the MaxText E2E tests, selected by the `smoke_only` param.

It covers dense and MoE pre-training, post-training with vLLM decode and RL
with Pathways, in about an hour and 6% of the TPU time of a full run.
"""

from airflow.decorators import task
from airflow.operators.python import get_current_context

# Suite -> the models whose tests the smoke set runs, in every mode.
SMOKE_MODELS = {
    "tpu_pre_training": ("qwen3-4b", "qwen3-30b"),
    "tpu_post_training": ("qwen3-4b",),  # SFT and RL
}
# Stage 1 converts the checkpoints of every smoke model.
SMOKE_MODELS["checkpoint_conversion"] = tuple(
    sorted({m for ms in SMOKE_MODELS.values() for m in ms})
)


@task.short_circuit(ignore_downstream_trigger_rules=False)
def in_test_set(suite: str, model: str) -> bool:
  """Skips a model's task group in a smoke-only run, unless it is smoke.

  Only the direct downstream task is skipped and the rest of the group follows
  the trigger rules, so a task outside the group that runs when all its upstream
  tasks are done, such as `write_pathways_images`, still runs.
  """
  context = get_current_context()
  dag_run = context["dag_run"]
  conf = (dag_run.conf if dag_run else {}) or {}
  # The run conf wins over the params, as for `test_scope`.
  smoke_only = conf.get("smoke_only", context["params"].get("smoke_only"))
  return not smoke_only or model in SMOKE_MODELS[suite]
