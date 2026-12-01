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

"""Tests for dags.multipod.util.test_sets and the smoke-only E2E runs.

The tests import the E2E DAG modules inside the test methods: Composer parses
every file under dags/, and can record a DAG under the file that imports it.
"""

import unittest
from unittest import mock

from dags.multipod.util import test_sets


def _runs(suite, model, conf=None, params=None):
  context = {"dag_run": mock.Mock(conf=conf or {}), "params": params or {}}
  with mock.patch.object(
      test_sets, "get_current_context", return_value=context
  ):
    return test_sets.in_test_set.function(suite=suite, model=model)


class SmokeSetTest(unittest.TestCase):

  def test_in_test_set(self):
    smoke = {"smoke_only": True}
    self.assertTrue(_runs("tpu_pre_training", "gemma3-4b"))
    self.assertTrue(_runs("tpu_pre_training", "qwen3-30b", smoke))
    self.assertFalse(_runs("tpu_post_training", "qwen3-30b", smoke))
    self.assertFalse(_runs("tpu_pre_training", "gemma3-4b", smoke))
    self.assertTrue(_runs("checkpoint_conversion", "qwen3-30b", smoke))
    self.assertTrue(_runs("checkpoint_conversion", "qwen3-4b", smoke))
    # The run conf wins over the params.
    self.assertFalse(_runs("tpu_pre_training", "gemma3-4b", params=smoke))
    self.assertTrue(
        _runs("tpu_pre_training", "gemma3-4b", {"smoke_only": False}, smoke)
    )


class DagTest(unittest.TestCase):

  def test_every_model_group_starts_with_the_gate(self):
    # pylint: disable=import-outside-toplevel
    from dags.multipod import maxtext_e2e_checkpoint_conversion as conversion
    from dags.multipod import maxtext_e2e_tpu_post_training as post_training
    from dags.multipod import maxtext_e2e_tpu_pre_training as pre_training

    for suite, dag in (
        ("checkpoint_conversion", conversion.dag),
        ("tpu_pre_training", pre_training.dag),
        ("tpu_post_training", post_training.dag),
    ):
      gates = [t for t in dag.tasks if t.task_id.endswith(".in_test_set")]
      groups = {t.task_id.split(".")[0] for t in dag.tasks if "." in t.task_id}
      self.assertEqual({g.task_id.split(".")[0] for g in gates}, groups)
      for gate in gates:
        model = gate.task_id.split(".")[0]
        with self.subTest(task=gate.task_id):
          self.assertEqual(gate.op_kwargs, {"suite": suite, "model": model})
          # The rest of the group is downstream, so it is skipped too.
          group = {
              t.task_id for t in dag.tasks if t.task_id.startswith(f"{model}.")
          }
          downstream = gate.get_flat_relative_ids(upstream=False)
          self.assertLessEqual(group - {gate.task_id}, downstream)

  def test_smoke_orchestrator(self):
    # pylint: disable=import-outside-toplevel
    from dags.multipod import maxtext_e2e_tests

    full, smoke = maxtext_e2e_tests.dag, maxtext_e2e_tests.smoke_dag
    run_name = "e2e-{{ params.github_run_id }}-smoke"
    for task_id in (
        "trigger_checkpoint_conversion",
        "trigger_tpu_pre_training",
        "trigger_tpu_post_training",
    ):
      with self.subTest(task=task_id):
        self.assertIs(smoke.get_task(task_id).conf["smoke_only"], True)
        self.assertEqual(smoke.get_task(task_id).conf["run_name"], run_name)
        self.assertNotIn("smoke_only", full.get_task(task_id).conf)
    self.assertEqual(
        smoke.get_task("read_pathways_server_digests").op_kwargs["run_name"],
        run_name,
    )
    for task_id in (
        "fire_github_callback_pre_training",
        "fire_github_callback_post_training",
    ):
      with self.subTest(task=task_id):
        self.assertEqual(
            smoke.get_task(task_id).op_kwargs["event_type"],
            maxtext_e2e_tests.SMOKE_EVENT_TYPE,
        )
        self.assertNotIn("event_type", full.get_task(task_id).op_kwargs)
    self.assertFalse(smoke.has_task("trigger_gpu_pre_training"))
    self.assertTrue(full.has_task("trigger_gpu_pre_training"))


if __name__ == "__main__":
  unittest.main()
