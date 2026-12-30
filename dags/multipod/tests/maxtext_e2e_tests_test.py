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

import datetime
import unittest


class MaxTextE2eTestsTest(unittest.TestCase):

  def test_parent_triggers_the_selected_child_dags_from_one_task(self):
    # pylint: disable=import-outside-toplevel
    from unittest import mock

    from airflow.utils.log.secrets_masker import redact
    from dags.multipod import maxtext_e2e_tests

    parent = maxtext_e2e_tests.dag
    # One task decides which child DAGs to trigger, so the Airflow UI shows a
    # single entry for them.
    self.assertEqual(
        set(parent.task_ids),
        {
            "validate_git_trigger",
            "trigger_checkpoint_conversion",
            "trigger_training_dag",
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
    trigger = parent.get_task("trigger_training_dag")
    self.assertEqual(trigger.test_scope, "{{ params.test_scope }}")
    conf = trigger.render_template(trigger.conf, {"params": params})
    tpu_dag, gpu_dag = maxtext_e2e_tests.tpu_dag, maxtext_e2e_tests.gpu_dag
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
        trigger.render_template(trigger.conf, {"params": gpu_only})[
            "docker_images"
        ],
        {
            "tpu_pre_training": "",
            "tpu_post_training": "",
            "gpu_pre_training": "gpu-pre",
        },
    )

    tpu = (tpu_dag.dag_id, "run__tpu")
    gpu = (gpu_dag.dag_id, "run__gpu")
    logical_date = datetime.datetime(2026, 12, 29, tzinfo=datetime.timezone.utc)
    for test_scope, children in (
        ("all", [tpu, gpu]),
        ("tpu", [tpu]),
        ("tpu-pre-training", [tpu]),
        ("tpu-post-training", [tpu]),
        ("gpu-pre-training", [gpu]),
    ):
      with self.subTest(test_scope=test_scope):
        op = maxtext_e2e_tests.TriggerTrainingDagOperator(
            task_id="trigger", test_scope=test_scope, conf=conf
        )
        ti = mock.Mock()
        with mock.patch.object(maxtext_e2e_tests, "trigger_dag") as trigger_dag:
          op.execute({"run_id": "run", "logical_date": logical_date, "ti": ti})
        # Each child gets this run's logical date, so that its Stage 2 DAGs
        # find the checkpoints of this run's conversion.
        self.assertEqual(
            trigger_dag.call_args_list,
            [
                mock.call(
                    dag_id=dag_id,
                    run_id=run_id,
                    conf=conf,
                    execution_date=logical_date,
                    replace_microseconds=False,
                )
                for dag_id, run_id in children
            ],
        )
        ti.xcom_push.assert_called_once_with(
            key="triggered_dag_runs", value=dict(children)
        )

  def test_a_retry_does_not_fail_on_an_already_triggered_child(self):
    # pylint: disable=import-outside-toplevel
    from unittest import mock

    from airflow.exceptions import DagRunAlreadyExists
    from dags.multipod import maxtext_e2e_tests

    logical_date = datetime.datetime(2026, 12, 29, tzinfo=datetime.timezone.utc)
    op = maxtext_e2e_tests.TriggerTrainingDagOperator(
        task_id="trigger", test_scope="all", conf={}
    )
    ti = mock.Mock()
    # An earlier try triggered the TPU child before it failed.
    already_triggered = DagRunAlreadyExists(
        dag_run=mock.Mock(dag_id="maxtext_e2e_tpu_tests"),
        execution_date=logical_date,
        run_id="run__tpu",
    )
    with mock.patch.object(
        maxtext_e2e_tests, "trigger_dag", side_effect=[already_triggered, None]
    ) as trigger_dag:
      op.execute({"run_id": "run", "logical_date": logical_date, "ti": ti})
    self.assertEqual(trigger_dag.call_count, 2)
    ti.xcom_push.assert_called_once_with(
        key="triggered_dag_runs",
        value={
            "maxtext_e2e_tpu_tests": "run__tpu",
            "maxtext_e2e_gpu_tests": "run__gpu",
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

  def test_the_github_callback_fires_only_when_the_run_has_a_token(self):
    # pylint: disable=import-outside-toplevel
    from unittest import mock

    from dags.multipod import maxtext_e2e_tests

    # Callers that poll the Airflow REST API don't send a token.
    self.assertEqual(
        maxtext_e2e_tests.dag.params.get_param("github_token").value, ""
    )
    payload = {"state": "success", "docker_image": "image:tag"}
    with mock.patch.object(
        maxtext_e2e_tests.trigger_github_repository_dispatch, "function"
    ) as dispatch:
      maxtext_e2e_tests.fire_github_callback.function(
          repo="owner/repo", token="", client_payload=payload
      )
      dispatch.assert_not_called()
      maxtext_e2e_tests.fire_github_callback.function(
          repo="owner/repo", token="fake-token", client_payload=payload
      )
    dispatch.assert_called_once_with(
        repo="owner/repo", token="fake-token", client_payload=payload
    )


if __name__ == "__main__":
  unittest.main()
