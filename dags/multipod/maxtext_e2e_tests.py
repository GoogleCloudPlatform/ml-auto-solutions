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
MaxText E2E Tests Orchestrator DAG.

Coordinates the multi-stage MaxText end-to-end testing pipeline for GitHub CI:
1. Stage 1 (maxtext_e2e_checkpoint_conversion):
   Converts Hugging Face checkpoints to MaxText format on CPU clusters.
2. Stage 2 (maxtext_e2e_tpu_pre_training, maxtext_e2e_tpu_post_training &
   maxtext_e2e_gpu_pre_training):
   Triggers the TPU pre-training, TPU post-training and GPU pre-training
   test suites once checkpoints are ready.
   The `test_scope` param selects which of the suites run, so the TPU and GPU
   image pipelines can each test their own images (`tpu` and
   `gpu-pre-training`), and manual runs can exercise a single suite without
   burning TPU or GPU capacity on the others.
3. Callbacks & Reporting:
   Fires GitHub repository_dispatch events upon stage completion
   for automated CI. The post-training callback also sends the digests of the
   Pathways server images that the workloads ran.

maxtext_e2e_smoke_tests runs only the smoke set of the TPU suites
(dags/multipod/util/test_sets.py).
"""
import datetime
import enum

from airflow import models
from airflow.decorators import task
from airflow.models.baseoperator import chain
from airflow.models.param import Param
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

# The event of the smoke-only callbacks. promote_docker_image.yml listens only
# to airflow-dag-complete, so a smoke result never moves the latest tags.
SMOKE_EVENT_TYPE = "airflow-e2e-smoke-complete"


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


def _create_dag(dag_id: str, smoke_only: bool) -> models.DAG:
  """Creates the orchestrator of a full or a smoke-only (TPU only) E2E run."""
  with models.DAG(
      dag_id=dag_id,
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
      params={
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
              description=(
                  "GitHub Actions run ID of the original build workflow"
              ),
          ),
          "github_repo": Param(
              type="string",
              description="GitHub repository in owner/repo format",
          ),
          "github_token": Param(
              type="string",
              description=(
                  "GitHub PAT used to fire the repository_dispatch callback"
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
      },
  ) as e2e_dag:
    validate_task = validate_git_trigger(
        repo="{{ params.github_repo }}",
        token="{{ params.github_token }}",
        run_id="{{ params.github_run_id }}",
        commit_sha="{{ params.commit_sha }}",
    )

    shared_run_name = "e2e-{{ params.github_run_id }}"
    smoke_conf = {}
    callback_kwargs = {}
    if smoke_only:
      # Own checkpoint path, so it can run next to the full run of the build.
      shared_run_name += "-smoke"
      smoke_conf = {"smoke_only": True}
      callback_kwargs = {"event_type": SMOKE_EVENT_TYPE}

    trigger_checkpoint_conversion = TriggerDagRunOperator(
        task_id="trigger_checkpoint_conversion",
        trigger_dag_id="maxtext_e2e_checkpoint_conversion",
        trigger_run_id="{{ run_id }}__checkpoint_conversion",
        execution_date="{{ logical_date }}",
        conf={
            "docker_image": CHECKPOINT_CONVERSION_DOCKER_IMAGE,
            "run_name": shared_run_name,
            "test_scope": "{{ params.test_scope }}",
            **smoke_conf,
        },
        wait_for_completion=False,
    )

    trigger_pre_training = TriggerDagRunOperator(
        task_id="trigger_tpu_pre_training",
        trigger_dag_id="maxtext_e2e_tpu_pre_training",
        trigger_run_id="{{ run_id }}__pre_training",
        execution_date="{{ logical_date }}",
        conf={
            "docker_image": TPU_PRE_TRAINING_DOCKER_IMAGE,
            "run_name": shared_run_name,
            **smoke_conf,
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
            **smoke_conf,
        },
        wait_for_completion=True,
        poke_interval=600,  # check every 10 minutes for child DAG completion
    )

    if not smoke_only:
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

    github_callback_pre_training = trigger_github_repository_dispatch.override(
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
        **callback_kwargs,
    )

    # The Pathways server images that the post-training workloads ran, so
    # GitHub can tag the post-training image with them.
    read_pathways_server_digests = pathways_images.read_pathways_server_digests(
        run_name=shared_run_name, post_training_run_id=POST_TRAINING_RUN_ID
    )

    github_callback_post_training = trigger_github_repository_dispatch.override(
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
        **callback_kwargs,
    )

    if not smoke_only:
      github_callback_gpu_pre_training = (
          trigger_github_repository_dispatch.override(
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
      )

    # Checkpoint conversion is never gated: every suite waits on its per-model
    # task groups through an ExternalTaskSensor and shares the converted
    # checkpoints.
    chain(
        validate_task,
        trigger_checkpoint_conversion,
    )
    chain(
        validate_task,
        test_scope_enabled.override(task_id="pre_training_enabled")(
            TestScope.TPU_PRE_TRAINING.value
        ),
        trigger_pre_training,
        github_callback_pre_training,
    )
    chain(
        validate_task,
        test_scope_enabled.override(task_id="post_training_enabled")(
            TestScope.TPU_POST_TRAINING.value
        ),
        trigger_post_training,
        read_pathways_server_digests,
        github_callback_post_training,
    )
    if not smoke_only:
      chain(
          validate_task,
          test_scope_enabled.override(task_id="gpu_pre_training_enabled")(
              TestScope.GPU_PRE_TRAINING.value
          ),
          trigger_gpu_pre_training,
          github_callback_gpu_pre_training,
      )

  return e2e_dag


dag = _create_dag("maxtext_e2e_tests", smoke_only=False)
smoke_dag = _create_dag("maxtext_e2e_smoke_tests", smoke_only=True)
