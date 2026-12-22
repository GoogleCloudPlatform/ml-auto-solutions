# Copyright 2024 Google LLC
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

"""A DAG to run end-to-end MoE tests."""


import datetime

from airflow import models
from airflow.models.baseoperator import chain
from airflow.utils.task_group import TaskGroup

from dags import composer_env
from dags.common import test_owner
from dags.common.quarantined_tests import (
    QuarantineTests,
)
from dags.common.vm_resource import DockerImage, GkeClusters
from dags.multipod.configs import gke_config
from xlml.utils import name_format

# Run once a day at 9 am UTC (2 am PDT)
SCHEDULED_TIME = "0 9 * * *" if composer_env.is_prod_env() else None
# Track access in b/536711415
# Environment variable -> Airflow Variable that holds its value. The value
# is read when the task runs; it must not be put in a command.
SECRET_ENV = {"HF_TOKEN": "HF_TOKEN_MOE"}


with models.DAG(
    dag_id="maxtext_moe_tpu_e2e",
    schedule=SCHEDULED_TIME,
    tags=[
        "jax_models_and_performance",
        "multipod_team",
        "maxtext",
        "tpu",
        "stable",
        "nightly",
        "mlscale_devx",
        "v5p-128",
    ],
    start_date=datetime.datetime(2024, 11, 14),
    catchup=False,
) as dag:
  test_name_prefix = "maxtext"
  quarantine_task_group = TaskGroup(
      group_id="Quarantine", dag=dag, prefix_group_id=False
  )
  docker_image = {
      "stable": DockerImage.MAXTEXT_TPU_JAX_STABLE.value,
      "nightly": DockerImage.MAXTEXT_TPU_JAX_NIGHTLY.value,
  }

  # Unchained tests
  test_models_tpu = {
      "deepseek4-284b": {
          "script_name": "tpu/deepseek/v4-284b/2_test_deepseek",
          "cluster": GkeClusters.TPU_V5P_BODABORG_NAP_CLUSTER.override(
              core_count=128,
          ),
          "time_out_in_min": 180,
          "owner": test_owner.SNEHAL_V,
          "use_gcluster": True,
          "priority": "medium",
      },
      "deepseek32-671b": {
          "script_name": "tpu/deepseek/v3.2-671b/2_test_deepseek",
          "cluster": GkeClusters.TPU_V5P_BODABORG_NAP_CLUSTER.override(
              core_count=128,
          ),
          "time_out_in_min": 180,
          "owner": test_owner.SHUNING_J,
          "use_gcluster": True,
          "priority": "medium",
      },
      "deepseek3-671b": {
          "script_name": "tpu/deepseek/v3-671b/2_test_deepseek",
          "cluster": GkeClusters.TPU_V5P_BODABORG_NAP_CLUSTER.override(
              core_count=128,
          ),
          "time_out_in_min": 180,
          "owner": test_owner.SHUNING_J,
          "use_gcluster": True,
          "priority": "medium",
      },
      "deepseek3-671b-mtp": {
          "script_name": "tpu/deepseek/v3-671b/2_test_deepseek_mtp",
          "cluster": GkeClusters.TPU_V5P_BODABORG_NAP_CLUSTER.override(
              core_count=128,
          ),
          "time_out_in_min": 180,
          "owner": test_owner.SHUNING_J,
          "use_gcluster": True,
          "priority": "medium",
      },
      # DeepSeek-V4-Pro runs 2_test_deepseek.sh as one job per slice count;
      # seq 1024 pre-training and SFT fit v5p HBM only on 4 slices.
      "deepseek4-1600b-logit-decode": {
          "script_name": "tpu/deepseek/v4-1600b/2_test_deepseek",
          "env": (
              "RUN_SCANNED_LOGIT_CHECK=false RUN_PRETRAIN=false"
              " RUN_SFT=false"
          ),
          "cluster": GkeClusters.TPU_V5P_BODABORG_NAP_CLUSTER.override(
              core_count=128,
          ),
          "time_out_in_min": 180,
          "owner": test_owner.YAOYU_C,
          "use_gcluster": True,
          "priority": "medium",
          "images": ("stable",),
      },
      "deepseek4-1600b-scanned-logit": {
          "script_name": "tpu/deepseek/v4-1600b/2_test_deepseek",
          "env": (
              "RUN_LOGIT=false RUN_PRETRAIN=false RUN_SFT=false"
              " RUN_DECODE=false"
          ),
          "cluster": GkeClusters.TPU_V5P_BODABORG_NAP_CLUSTER.override(
              core_count=128,
          ),
          "num_slices": 2,
          "time_out_in_min": 120,
          "owner": test_owner.YAOYU_C,
          "use_gcluster": True,
          "priority": "medium",
          "images": ("stable",),
      },
      "deepseek4-1600b-pretrain": {
          "script_name": "tpu/deepseek/v4-1600b/2_test_deepseek",
          # Node auto-provisioning can bring slices up minutes apart.
          "env": (
              "RUN_LOGIT=false RUN_SCANNED_LOGIT_CHECK=false RUN_DECODE=false"
              " PRETRAIN_EXTRA_FLAGS="
              "jax_distributed_initialization_timeout=1800"
          ),
          "cluster": GkeClusters.TPU_V5P_BODABORG_NAP_CLUSTER.override(
              core_count=128,
          ),
          "num_slices": 4,
          "time_out_in_min": 120,
          "owner": test_owner.YAOYU_C,
          "use_gcluster": True,
          "priority": "medium",
          "images": ("stable",),
      },
      # DeepSeek-V4.1-Flash text + multimodal logit verification on v5p-128
      "deepseek41-flash-scanned-logits": {
          "script_name": "tpu/deepseek/v4.1-flash/2_test_deepseek41_mm",
          "env": (
              "STAGES=scanned_logits"
              " OUTPUT_DIR=/tmp/ds41_mm_out"
              " BASE_OUTPUT_DIRECTORY=$GCS_OUTPUT"
              " GCS_LOG_PREFIX=$GCS_OUTPUT"
              " HF_CKPT_PATH=gs://maxtext-deepseek/deepseek4.1-flash/hf/full"
              " GOLDEN_TEXT_PKL=gs://maxtext-deepseek/deepseek4.1-flash/"
              "golden/golden_full.pkl"
              " MM_GOLDEN_GCS_PREFIX=gs://maxtext-deepseek/deepseek4.1-flash/"
              "golden/mm_v3"
          ),
          "cluster": GkeClusters.TPU_V5P_BODABORG_NAP_CLUSTER.override(
              core_count=128,
          ),
          "time_out_in_min": 180,
          "owner": test_owner.YAOYU_C,
          "use_gcluster": True,
          "priority": "medium",
          "images": ("stable",),
      },
      "deepseek41-flash-unscanned-logits": {
          "script_name": "tpu/deepseek/v4.1-flash/2_test_deepseek41_mm",
          "env": (
              "STAGES=unscanned_logits"
              " OUTPUT_DIR=/tmp/ds41_mm_out"
              " BASE_OUTPUT_DIRECTORY=$GCS_OUTPUT"
              " GCS_LOG_PREFIX=$GCS_OUTPUT"
              " HF_CKPT_PATH=gs://maxtext-deepseek/deepseek4.1-flash/hf/full"
              " GOLDEN_TEXT_PKL=gs://maxtext-deepseek/deepseek4.1-flash/"
              "golden/golden_full.pkl"
              " MM_GOLDEN_GCS_PREFIX=gs://maxtext-deepseek/deepseek4.1-flash/"
              "golden/mm_v3"
          ),
          "cluster": GkeClusters.TPU_V5P_BODABORG_NAP_CLUSTER.override(
              core_count=128,
          ),
          "time_out_in_min": 180,
          "owner": test_owner.YAOYU_C,
          "use_gcluster": True,
          "priority": "medium",
          "images": ("stable",),
      },
      # DeepSeek-V4.1-Flash multimodal pre-training (train_e2e) on 1x v5p-256
      # (128 MegaCore devices, fsdp=8, ep=16; 1x/2x v5p-128 OOM in HBM)
      "deepseek41-flash-train-e2e": {
          "script_name": "tpu/deepseek/v4.1-flash/2_test_deepseek41_mm",
          "env": (
              "STAGES=train_e2e"
              " OUTPUT_DIR=/tmp/ds41_mm_out"
              " BASE_OUTPUT_DIRECTORY=$GCS_OUTPUT"
              " GCS_LOG_PREFIX=$GCS_OUTPUT"
              " HF_CKPT_PATH=gs://maxtext-deepseek/deepseek4.1-flash/hf/full"
          ),
          "cluster": GkeClusters.TPU_V5P_BODABORG_NAP_CLUSTER.override(
              core_count=256,
          ),
          "time_out_in_min": 180,
          "owner": test_owner.YAOYU_C,
          "use_gcluster": True,
          "priority": "medium",
          "images": ("stable",),
      },
  }

  unchained_tests = []
  for model, test_scripts_details in test_models_tpu.items():
    for image, image_config in docker_image.items():
      if image not in test_scripts_details.get("images", docker_image):
        continue
      script_name = test_scripts_details["script_name"]
      stage_env = test_scripts_details.get("env", "")
      script_cmd = (
          f"{stage_env} bash tests/end_to_end/{script_name}.sh".lstrip()
      )
      run_cmd = f"export BASE_OUTPUT_PATH=$GCS_OUTPUT; {script_cmd}"
      use_gcluster = test_scripts_details.get("use_gcluster", False)
      priority = test_scripts_details.get("priority", "medium")
      training_tpu = gke_config.get_gke_config(
          time_out_in_min=test_scripts_details["time_out_in_min"],
          test_name=f"{test_name_prefix}_{image}_{model}",
          run_model_cmds=(run_cmd,),
          secret_env=SECRET_ENV,
          docker_image=image_config,
          test_owner=test_scripts_details["owner"],
          cluster=test_scripts_details["cluster"],
          num_slices=test_scripts_details.get("num_slices", 1),
          use_gcluster=use_gcluster,
          priority=priority,
      ).run_with_quarantine(quarantine_task_group)
      unchained_tests.append(training_tpu)

  # stable_tpu >> nightly_tpu
  for i in range(len(unchained_tests) - 1):
    chain(unchained_tests[i], unchained_tests[i + 1])

  # Chained tests
  # assume same model chain has a single owner
  multicluster_test_models = {
      "llama4": [
          {
              "script_name": "tpu/llama4/1_test_llama4",
              "cluster": GkeClusters.CPU_M1_MEGAMEM_96_CLUSTER,
              "time_out_in_min": 240,
              "owner": test_owner.SHUNING_J,
          },
          {
              "script_name": "tpu/llama4/2_test_llama4",
              "cluster": GkeClusters.TPU_V5P_BODABORG_NAP_CLUSTER.override(
                  core_count=128,
              ),
              "time_out_in_min": 90,
              "use_gcluster": True,
              "priority": "medium",
          },
      ],
  }

  def convert_checkpoint_and_run_training(
      test_group_id_val,
      test_name_prefix_str,
      image_tag,
      docker_image_config,
      model_id,
      test_scripts_details_list,
  ):
    with TaskGroup(group_id=test_group_id_val, prefix_group_id=False):
      test_name = f"{test_name_prefix_str}_{image_tag}_{model_id}"
      shared_gcs_location = name_format.generate_gcs_folder_location.override(
          task_id=f"{test_group_id_val}_generate_gcs_folder_location"
      )(
          gcs_subfolder,
          test_group_id_val,
      )
      script_name_cpu = test_scripts_details_list[0]["script_name"]
      cmd_cpu = (
          "export BASE_OUTPUT_PATH=$GCS_OUTPUT; "
          f"bash tests/end_to_end/{script_name_cpu}.sh"
      )
      conversion_cpu = gke_config.get_maxtext_cpu_end_to_end_gke_config(
          time_out_in_min=test_scripts_details_list[0]["time_out_in_min"],
          test_name=test_name,
          run_model_cmds=(cmd_cpu,),
          secret_env=SECRET_ENV,
          docker_image=docker_image_config,
          test_owner=test_scripts_details_list[0]["owner"],
          cluster=test_scripts_details_list[0]["cluster"],
      ).run(gcs_location=shared_gcs_location)
      script_name_tpu = test_scripts_details_list[1]["script_name"]
      cmd_tpu = (
          "export BASE_OUTPUT_PATH=$GCS_OUTPUT; "
          f"bash tests/end_to_end/{script_name_tpu}.sh"
      )
      training_tpu_task = gke_config.get_gke_config(
          time_out_in_min=test_scripts_details_list[1]["time_out_in_min"],
          test_name=test_name,
          run_model_cmds=(cmd_tpu,),
          secret_env=SECRET_ENV,
          docker_image=docker_image_config,
          test_owner=test_scripts_details_list[0]["owner"],
          cluster=test_scripts_details_list[1]["cluster"],
          use_gcluster=test_scripts_details_list[1].get("use_gcluster", False),
          priority=test_scripts_details_list[1].get("priority", "medium"),
      ).run(gcs_location=shared_gcs_location)
      return conversion_cpu, training_tpu_task

  tests = []
  for model, test_scripts_details in multicluster_test_models.items():
    gcs_subfolder = (
        f"{test_owner.Team.JAX_MODELS_AND_PERFORMANCE.value}/maxtext"
    )
    for image, image_config in docker_image.items():
      test_group_id = "chained_tests" + "_" + model + "_" + image
      if QuarantineTests.is_quarantined(test_group_id):
        with quarantine_task_group:
          mode_cpu, mode_tpu = convert_checkpoint_and_run_training(
              test_group_id,
              test_name_prefix,
              image,
              image_config,
              model,
              test_scripts_details,
          )
      else:
        mode_cpu, mode_tpu = convert_checkpoint_and_run_training(
            test_group_id,
            test_name_prefix,
            image,
            image_config,
            model,
            test_scripts_details,
        )
      tests.append(mode_cpu)
      tests.append(mode_tpu)

    # stable_cpu >> stable_tpu >> nightly_cpu >> nightly_tpu
    for i in range(len(tests) - 1):
      chain(tests[i], tests[i + 1])
