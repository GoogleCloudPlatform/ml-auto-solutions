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
            "tpu_tests_enabled",
            "trigger_tpu_tests",
            "gpu_tests_enabled",
            "trigger_gpu_tests",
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
    for task_id, child, images in (
        (
            "trigger_tpu_tests",
            maxtext_e2e_tests.tpu_dag,
            {"tpu_pre_training": "tpu-pre", "tpu_post_training": "tpu-post"},
        ),
        (
            "trigger_gpu_tests",
            maxtext_e2e_tests.gpu_dag,
            {"gpu_pre_training": "gpu-pre"},
        ),
    ):
      with self.subTest(task=task_id):
        trigger = parent.get_task(task_id)
        self.assertEqual(trigger.trigger_dag_id, child.dag_id)
        # The child's Stage 2 sensors look for this run's conversion by
        # logical date.
        self.assertEqual(trigger.logical_date, "{{ logical_date }}")
        self.assertFalse(trigger.wait_for_completion)
        self.assertEqual(set(child.params), set(parent.params))
        conf = trigger.render_template(trigger.conf, {"params": params})
        self.assertEqual(set(conf), set(child.params))
        self.assertEqual(conf, {**params, "docker_images": images})
        # Airflow stores the rendered conf masked by key, so the token must
        # stay under its own key.
        self.assertEqual(redact(conf, "conf")["github_token"], "***")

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


if __name__ == "__main__":
  unittest.main()
