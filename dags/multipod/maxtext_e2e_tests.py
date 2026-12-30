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

"""
MaxText E2E Tests Orchestrator DAGs.

maxtext_e2e_tests is the DAG that the MaxText GitHub workflows trigger:
1. Stage 1 (maxtext_e2e_checkpoint_conversion):
   Converts Hugging Face checkpoints to MaxText format on CPU clusters.
2. Stage 2:
   The trigger_training_dag task triggers maxtext_e2e_tpu_tests, which runs
   the TPU pre-training and post-training suites (maxtext_e2e_tpu_pre_training
   and maxtext_e2e_tpu_post_training), and maxtext_e2e_gpu_tests, which runs
   the GPU pre-training suite (maxtext_e2e_gpu_pre_training), once checkpoints
   are ready. The results show in these child DAGs, one per accelerator.
   The `test_scope` param selects which of the suites run, so the TPU and GPU
   image pipelines can each test their own images (`tpu` and
   `gpu-pre-training`), and manual runs can exercise a single suite without
   burning TPU or GPU capacity on the others.
3. Callbacks & Reporting:
   The results stay in Airflow, and the MaxText GitHub workflows read them
   through the Airflow REST API. Only a run given a `github_token` also fires
   GitHub repository_dispatch events upon stage completion; the post-training
   callback also sends the digests of the Pathways server images that the
   workloads ran.
"""
import datetime
import enum
import logging

from airflow import models
from airflow.api.common.trigger_dag import trigger_dag
from airflow.decorators import task
from airflow.exceptions import DagRunAlreadyExists
from airflow.models.baseoperator import BaseOperator, chain
from airflow.models.param import Param
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import get_current_context
from airflow.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.utils.trigger_rule import TriggerRule
from dags.multipod.util import pathways_images
from xlml.utils.github import (
    trigger_github_repository_dispatch,
    validate_git_trigger,
)

# Images for the candidate build under test, passed in by the MaxText E2E
# GitHub workflow through the `docker_images` param.
TPU_PRE_TRAINING_DOCKER_IMAGE = "{{ params.docker_images['tpu_pre_training'] }}"
TPU_POST_TRAINING_DOCKER_IMAGE = (
    "{{ params.docker_images['tpu_post_training'] }}"
)
GPU_PRE_TRAINING_DOCKER_IMAGE = "{{ params.docker_images['gpu_pre_training'] }}"
# Conversion runs on CPU clusters. GPU-only runs pass only the GPU image, which
# is amd64 and runs on CPU too. The post-training image is needed only for the
# post-training-only models, which are skipped unless post-training runs.
CHECKPOINT_CONVERSION_DOCKER_IMAGE = (
    f"{{% if params.test_scope == 'gpu-pre-training' %}}"
    f"{GPU_PRE_TRAINING_DOCKER_IMAGE}"
    f"{{% elif params.test_scope == 'tpu-pre-training' %}}"
    f"{TPU_PRE_TRAINING_DOCKER_IMAGE}"
    f"{{% else %}}"
    f"{TPU_POST_TRAINING_DOCKER_IMAGE}"
    f"{{% endif %}}"
)
# The run ID of the post-training DAG run that this run triggers.
POST_TRAINING_RUN_ID = "{{ run_id }}__post_training"


class TestScope(enum.IntFlag):
  """Stage 2 suites selected by the `test_scope` param."""

  TPU_PRE_TRAINING = enum.auto()
  TPU_POST_TRAINING = enum.auto()
  GPU_PRE_TRAINING = enum.auto()

  TPU = TPU_PRE_TRAINING | TPU_POST_TRAINING
  ALL = TPU | GPU_PRE_TRAINING

  @classmethod
  def from_string(cls, value: str) -> "TestScope":
    return {
        "all": cls.ALL,
        "tpu": cls.TPU,
        "tpu-pre-training": cls.TPU_PRE_TRAINING,
        "tpu-post-training": cls.TPU_POST_TRAINING,
        "gpu-pre-training": cls.GPU_PRE_TRAINING,
    }[value]


def _get_test_scope() -> TestScope:
  """Resolves the requested scope, defaulting to running every suite."""
  context = get_current_context()
  dag_run = context["dag_run"]
  params = context["params"]

  conf = (dag_run.conf if dag_run else {}) or {}
  scope = conf.get("test_scope") or (params or {}).get("test_scope") or "all"

  return TestScope.from_string(scope)


@task.short_circuit
def test_scope_enabled(required_scope: int) -> bool:
  """Skips everything downstream unless `required_scope` was requested.

  `short_circuit` skips the whole downstream branch, including the GitHub
  callback, so a suite that was not selected is never reported back as a
  success. The flag is passed as an int because task arguments have to survive
  DAG serialization.
  """
  return bool(_get_test_scope() & TestScope(required_scope))


@task
def fire_github_callback(
    repo: str, token: str, client_payload: dict[str, str]
) -> None:
  """Fires the GitHub repository_dispatch callback if the run has a token.

  As in trellis_multi_host_rl_e2e, the callback is opt-in: callers that poll
  the Airflow REST API for the results don't send a token, so for them this
  task only logs.
  """
  if not token:
    logging.info(
        "Skipping GitHub callback: the run has no github_token (callers poll"
        " the Airflow REST API)."
    )
    return
  trigger_github_repository_dispatch.function(
      repo=repo, token=token, client_payload=client_payload
  )


# The child DAGs of maxtext_e2e_tests, the suffix of their run IDs, and the
# suites that select them.
CHILD_DAGS = (
    ("maxtext_e2e_tpu_tests", "tpu", TestScope.TPU),
    ("maxtext_e2e_gpu_tests", "gpu", TestScope.GPU_PRE_TRAINING),
)


class TriggerTrainingDagOperator(BaseOperator):
  """Triggers the child DAGs that `test_scope` selects, from a single task.

  The parent then shows one task in the Airflow UI, which decides whether to
  trigger the TPU child, the GPU child, or both, and leaves no skipped task.
  The task log and the `triggered_dag_runs` XCom list the child DAG runs.
  """

  template_fields = ("test_scope", "conf")
  template_fields_renderers = {"conf": "py"}
  ui_color = TriggerDagRunOperator.ui_color

  def __init__(self, *, test_scope: str, conf: dict, **kwargs):
    super().__init__(**kwargs)
    self.test_scope = test_scope
    self.conf = conf

  def execute(self, context):
    scope = TestScope.from_string(self.test_scope)
    triggered = {}
    for dag_id, suffix, required in CHILD_DAGS:
      if not scope & required:
        continue
      run_id = f"{context['run_id']}__{suffix}"
      try:
        trigger_dag(
            dag_id=dag_id,
            run_id=run_id,
            conf=self.conf,
            execution_date=context["logical_date"],
            replace_microseconds=False,
        )
        self.log.info("Triggered %s (run %s)", dag_id, run_id)
      except DagRunAlreadyExists:
        # A retry must not fail on a child that an earlier try triggered.
        self.log.info("%s already has run %s", dag_id, run_id)
      triggered[dag_id] = run_id
    context["ti"].xcom_push(key="triggered_dag_runs", value=triggered)


def _e2e_params() -> dict[str, Param]:
  """Returns the params of maxtext_e2e_tests, which its child DAGs share."""
  return {
      "build_mode": Param(
          type="string",
          description="Build mode: stable, nightly, or release_candidate",
      ),
      "commit_sha": Param(
          type="string",
          description="Commit SHA being tested",
      ),
      "github_run_id": Param(
          type="string",
          description="GitHub Actions run ID of the original build workflow",
      ),
      "github_repo": Param(
          type="string",
          description="GitHub repository in owner/repo format",
      ),
      "github_token": Param(
          default="",
          type="string",
          description=(
              "Optional GitHub token used to fire the repository_dispatch"
              " callback. Leave it empty when polling the Airflow REST API:"
              " dag_run.conf is visible to anyone who can read DAG runs."
          ),
      ),
      "test_scope": Param(
          default="all",
          type="string",
          enum=[
              "all",
              "tpu",
              "tpu-pre-training",
              "tpu-post-training",
              "gpu-pre-training",
          ],
          description=(
              "Which Stage 2 suites to run; tpu runs both TPU suites."
              " Checkpoint conversion always runs because every suite"
              " consumes its checkpoints."
          ),
      ),
      "docker_images": Param(
          type="object",
          description=(
              "Mapping of suite keys ('tpu_pre_training',"
              " 'tpu_post_training', 'gpu_pre_training') to full Docker"
              " image URIs."
          ),
      ),
  }


def _child_conf(image_keys: tuple[str, ...]) -> dict:
  """Returns the conf that maxtext_e2e_tests passes to a child DAG.

  A dict rather than a JSON string, because Airflow masks rendered values by
  key: this way `github_token` is hidden in the stored rendered fields.
  """
  return {
      "build_mode": "{{ params.build_mode }}",
      "commit_sha": "{{ params.commit_sha }}",
      "github_run_id": "{{ params.github_run_id }}",
      "github_repo": "{{ params.github_repo }}",
      "github_token": "{{ params.github_token }}",
      "test_scope": "{{ params.test_scope }}",
      # One template per image: a template of the whole mapping renders to a
      # string, which the child's object param rejects. An image the run
      # didn't pass renders as '', and only its own suite would use it.
      "docker_images": {
          key: f"{{{{ params.docker_images.get('{key}', '') }}}}"
          for key in image_keys
      },
  }


with models.DAG(
    dag_id="maxtext_e2e_tests",
    schedule=None,
    tags=[
        "maxtext",
        "e2e",
        "pre-training",
        "post-training",
        "checkpoint-conversion",
    ],
    start_date=datetime.datetime(2026, 6, 10),
    catchup=False,
    params=_e2e_params(),
) as dag:
  validate_task = validate_git_trigger(
      repo="{{ params.github_repo }}",
      run_id="{{ params.github_run_id }}",
      commit_sha="{{ params.commit_sha }}",
  )

  shared_run_name = "e2e-{{ params.github_run_id }}"

  trigger_checkpoint_conversion = TriggerDagRunOperator(
      task_id="trigger_checkpoint_conversion",
      trigger_dag_id="maxtext_e2e_checkpoint_conversion",
      trigger_run_id="{{ run_id }}__checkpoint_conversion",
      execution_date="{{ logical_date }}",
      conf={
          "docker_image": CHECKPOINT_CONVERSION_DOCKER_IMAGE,
          "run_name": shared_run_name,
          "test_scope": "{{ params.test_scope }}",
      },
      wait_for_completion=False,
  )

  # The child DAGs get this run's params, and its logical date, so that their
  # Stage 2 DAGs find the checkpoints of this run's conversion. They report
  # their own results, so the trigger doesn't wait for them.
  trigger_training_dag = TriggerTrainingDagOperator(
      task_id="trigger_training_dag",
      test_scope="{{ params.test_scope }}",
      conf=_child_conf(
          ("tpu_pre_training", "tpu_post_training", "gpu_pre_training")
      ),
  )

  # Checkpoint conversion is never gated: every suite waits on its per-model
  # task groups through an ExternalTaskSensor and shares the converted
  # checkpoints.
  chain(
      validate_task,
      trigger_checkpoint_conversion,
  )
  chain(validate_task, trigger_training_dag)


with models.DAG(
    dag_id="maxtext_e2e_tpu_tests",
    schedule=None,
    tags=["maxtext", "e2e", "tpu", "pre-training", "post-training"],
    start_date=datetime.datetime(2026, 6, 10),
    catchup=False,
    params=_e2e_params(),
) as tpu_dag:
  shared_run_name = "e2e-{{ params.github_run_id }}"

  trigger_pre_training = TriggerDagRunOperator(
      task_id="trigger_tpu_pre_training",
      trigger_dag_id="maxtext_e2e_tpu_pre_training",
      trigger_run_id="{{ run_id }}__pre_training",
      execution_date="{{ logical_date }}",
      conf={
          "docker_image": TPU_PRE_TRAINING_DOCKER_IMAGE,
          "run_name": shared_run_name,
      },
      wait_for_completion=True,
      poke_interval=600,  # check every 10 minutes for child DAG completion
  )

  trigger_post_training = TriggerDagRunOperator(
      task_id="trigger_tpu_post_training",
      trigger_dag_id="maxtext_e2e_tpu_post_training",
      trigger_run_id=POST_TRAINING_RUN_ID,
      execution_date="{{ logical_date }}",
      conf={
          "docker_image": TPU_POST_TRAINING_DOCKER_IMAGE,
          "run_name": shared_run_name,
      },
      wait_for_completion=True,
      poke_interval=600,  # check every 10 minutes for child DAG completion
  )

  github_callback_pre_training = fire_github_callback.override(
      task_id="fire_github_callback_pre_training",
      trigger_rule=TriggerRule.NONE_SKIPPED,
  )(
      repo="{{ params.github_repo }}",
      token="{{ params.github_token }}",
      client_payload={
          "state": (
              "{{ dag_run.get_task_instance("
              "'trigger_tpu_pre_training').state }}"
          ),
          "dag_id": "{{ dag.dag_id }}",
          "dag_run_id": "{{ run_id }}",
          "sha": "{{ params.commit_sha }}",
          "github_run_id": "{{ params.github_run_id }}",
          "test_type": "pre_training",
          "docker_image": TPU_PRE_TRAINING_DOCKER_IMAGE,
      },
  )

  # The Pathways server images that the post-training workloads ran, so GitHub
  # can tag the post-training image with them.
  read_pathways_server_digests = pathways_images.read_pathways_server_digests(
      run_name=shared_run_name, post_training_run_id=POST_TRAINING_RUN_ID
  )

  github_callback_post_training = fire_github_callback.override(
      task_id="fire_github_callback_post_training",
      trigger_rule=TriggerRule.NONE_SKIPPED,
  )(
      repo="{{ params.github_repo }}",
      token="{{ params.github_token }}",
      client_payload={
          "state": (
              "{{ dag_run.get_task_instance("
              "'trigger_tpu_post_training').state }}"
          ),
          "dag_id": "{{ dag.dag_id }}",
          "dag_run_id": "{{ run_id }}",
          "sha": "{{ params.commit_sha }}",
          "github_run_id": "{{ params.github_run_id }}",
          "test_type": "post_training",
          "docker_image": TPU_POST_TRAINING_DOCKER_IMAGE,
          "pathways_server_digests": (
              "{{ ti.xcom_pull(task_ids='read_pathways_server_digests')"
              " or '' }}"
          ),
      },
  )

  chain(
      test_scope_enabled.override(task_id="pre_training_enabled")(
          TestScope.TPU_PRE_TRAINING.value
      ),
      trigger_pre_training,
      github_callback_pre_training,
  )
  chain(
      test_scope_enabled.override(task_id="post_training_enabled")(
          TestScope.TPU_POST_TRAINING.value
      ),
      trigger_post_training,
      read_pathways_server_digests,
      github_callback_post_training,
  )
  # Fail the run when a suite fails: the callbacks succeed after reporting a
  # failure, and Airflow sets the state of a run from its last tasks.
  chain(trigger_pre_training, EmptyOperator(task_id="pre_training_passed"))
  chain(trigger_post_training, EmptyOperator(task_id="post_training_passed"))


with models.DAG(
    dag_id="maxtext_e2e_gpu_tests",
    schedule=None,
    tags=["maxtext", "e2e", "gpu", "pre-training"],
    start_date=datetime.datetime(2026, 6, 10),
    catchup=False,
    params=_e2e_params(),
) as gpu_dag:
  shared_run_name = "e2e-{{ params.github_run_id }}"

  trigger_gpu_pre_training = TriggerDagRunOperator(
      task_id="trigger_gpu_pre_training",
      trigger_dag_id="maxtext_e2e_gpu_pre_training",
      trigger_run_id="{{ run_id }}__gpu_pre_training",
      execution_date="{{ logical_date }}",
      conf={
          "docker_image": GPU_PRE_TRAINING_DOCKER_IMAGE,
          "run_name": shared_run_name,
      },
      wait_for_completion=True,
      poke_interval=600,  # check every 10 minutes for child DAG completion
  )

  github_callback_gpu_pre_training = fire_github_callback.override(
      task_id="fire_github_callback_gpu_pre_training",
      trigger_rule=TriggerRule.NONE_SKIPPED,
  )(
      repo="{{ params.github_repo }}",
      token="{{ params.github_token }}",
      client_payload={
          "state": (
              "{{ dag_run.get_task_instance("
              "'trigger_gpu_pre_training').state }}"
          ),
          "dag_id": "{{ dag.dag_id }}",
          "dag_run_id": "{{ run_id }}",
          "sha": "{{ params.commit_sha }}",
          "github_run_id": "{{ params.github_run_id }}",
          "test_type": "gpu_pre_training",
          "docker_image": GPU_PRE_TRAINING_DOCKER_IMAGE,
      },
  )

  chain(trigger_gpu_pre_training, github_callback_gpu_pre_training)
  # Fail the run when the suite fails, as in maxtext_e2e_tpu_tests.
  chain(
      trigger_gpu_pre_training, EmptyOperator(task_id="gpu_pre_training_passed")
  )
