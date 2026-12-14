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

"""Tests for the parent and child DAGs in dags/multipod/maxtext_e2e_tests.py.

The tests import the DAG module inside the test methods: Composer parses every
file under dags/, and can record a DAG under the file that imports it.
"""

import unittest


class MaxTextE2eTestsTest(unittest.TestCase):

  def test_parent_triggers_one_child_dag_per_accelerator(self):
    # pylint: disable=import-outside-toplevel
    from airflow.utils.log.secrets_masker import redact
    from dags.multipod import maxtext_e2e_tests

    parent = maxtext_e2e_tests.dag
    self.assertEqual(
        set(parent.task_ids),
        {
            "validate_git_trigger",
            "trigger_checkpoint_conversion",
            "select_child_dags",
            "trigger_child_dags",
        },
    )
    params = {
        "build_mode": "stable",
        "commit_sha": "abc123",
        "github_run_id": "123",
        "github_repo": "owner/repo",
        "github_token": "fake-token",
        "test_scope": "all",
        "docker_images": {
            "tpu_pre_training": "tpu-pre",
            "tpu_post_training": "tpu-post",
            "gpu_pre_training": "gpu-pre",
        },
    }
    tpu_dag, gpu_dag = maxtext_e2e_tests.tpu_dag, maxtext_e2e_tests.gpu_dag
    tpu = {"trigger_dag_id": tpu_dag.dag_id, "trigger_run_id": "run__tpu"}
    gpu = {"trigger_dag_id": gpu_dag.dag_id, "trigger_run_id": "run__gpu"}
    for test_scope, children in (
        ("all", [tpu, gpu]),
        ("tpu", [tpu]),
        ("tpu-pre-training", [tpu]),
        ("tpu-post-training", [tpu]),
        ("gpu-pre-training", [gpu]),
    ):
      with self.subTest(test_scope=test_scope):
        self.assertEqual(
            maxtext_e2e_tests.select_child_dags.function(test_scope, "run"),
            children,
        )

    trigger = parent.get_task("trigger_child_dags")
    # The child's Stage 2 sensors look for this run's conversion by
    # logical date.
    self.assertEqual(
        trigger.partial_kwargs["execution_date"], "{{ logical_date }}"
    )
    self.assertFalse(trigger.partial_kwargs["wait_for_completion"])
    conf = trigger.render_template(
        trigger.partial_kwargs["conf"], {"params": params}
    )
    for child in (tpu_dag, gpu_dag):
      self.assertEqual(set(child.params), set(parent.params))
      self.assertEqual(set(conf), set(child.params))
    self.assertEqual(conf, params)
    # Airflow stores the rendered conf masked by key, so the token must
    # stay under its own key.
    self.assertEqual(redact(conf, "conf")["github_token"], "***")
    # The GPU image pipeline passes only its own image.
    gpu_only = {**params, "docker_images": {"gpu_pre_training": "gpu-pre"}}
    self.assertEqual(
        trigger.render_template(
            trigger.partial_kwargs["conf"], {"params": gpu_only}
        )["docker_images"],
        {
            "tpu_pre_training": "",
            "tpu_post_training": "",
            "gpu_pre_training": "gpu-pre",
        },
    )

  def test_each_child_dag_runs_and_reports_only_its_suites(self):
    # pylint: disable=import-outside-toplevel
    from dags.multipod import maxtext_e2e_tests

    stage_dags = {
        dag_id: {
            t.trigger_dag_id for t in dag.tasks if hasattr(t, "trigger_dag_id")
        }
        for dag_id, dag in (
            ("tpu", maxtext_e2e_tests.tpu_dag),
            ("gpu", maxtext_e2e_tests.gpu_dag),
        )
    }
    self.assertEqual(
        stage_dags,
        {
            "tpu": {
                "maxtext_e2e_tpu_pre_training",
                "maxtext_e2e_tpu_post_training",
            },
            "gpu": {"maxtext_e2e_gpu_pre_training"},
        },
    )
    self.assertTrue(
        maxtext_e2e_tests.tpu_dag.has_task("fire_github_callback_post_training")
    )
    self.assertTrue(
        maxtext_e2e_tests.gpu_dag.has_task(
            "fire_github_callback_gpu_pre_training"
        )
    )

  def test_a_failed_suite_fails_its_child_dag_run(self):
    # pylint: disable=import-outside-toplevel
    from dags.multipod import maxtext_e2e_tests

    # Airflow sets the state of a run from its last tasks, and the callback of
    # a failed suite succeeds.
    tpu_dag, gpu_dag = maxtext_e2e_tests.tpu_dag, maxtext_e2e_tests.gpu_dag
    for dag, trigger, passed in (
        (tpu_dag, "trigger_tpu_pre_training", "pre_training_passed"),
        (tpu_dag, "trigger_tpu_post_training", "post_training_passed"),
        (gpu_dag, "trigger_gpu_pre_training", "gpu_pre_training_passed"),
    ):
      with self.subTest(task=passed):
        task = dag.get_task(passed)
        self.assertEqual(task.upstream_task_ids, {trigger})
        self.assertEqual(task.trigger_rule, "all_success")
        self.assertIn(task, dag.leaves)


if __name__ == "__main__":
  unittest.main()
