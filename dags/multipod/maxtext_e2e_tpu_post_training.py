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

"""MaxText E2E TPU Post-Training Tests DAG (Stage 2).

Executes end-to-end MaxText post-training workflows
(SFT, Multimodal SFT, LoRA, RL) on Cloud TPU:
- Waits for model conversion in maxtext_e2e_checkpoint_conversion
  via ExternalTaskSensor.
- Executes post-training scripts with Pathways runtime persistence
  on TPU slices.
- Records the Pathways images that each workload runs, see
  dags/multipod/util/pathways_images.py.
- Converts post-trained checkpoints back to Hugging Face format
  to verify weight fidelity.
- With `smoke_only`, runs only the models of the smoke set
  (dags/multipod/util/test_sets.py).
"""

import datetime

from airflow import models
from airflow.models.baseoperator import chain
from airflow.models.param import Param
from airflow.sensors.external_task import ExternalTaskSensor
from airflow.utils.session import provide_session
from airflow.utils.task_group import TaskGroup

from dags.common import test_owner
from dags.common.goodput_utils import check_workload_goodput
from dags.common.vm_resource import GkeClusters
from dags.multipod.configs import gke_config
from dags.multipod.util import decode_check
from dags.multipod.util import pathways_images
from dags.multipod.util import test_sets
from xlml.utils import gke

# Environment variable -> Airflow Variable that holds its value. The value
# is read when the task runs; it must not be put in a command.
SECRET_ENV = {"HF_TOKEN": "HF_TOKEN"}

# The v6e queue only has TPU quota in a daily 4-hour window that the E2E suites
# share with other tests, so a training job can wait for quota for longer than
# the default 60 minutes before it starts.
WORKLOAD_PROVISION_TIMEOUT = datetime.timedelta(hours=3)


class ExternalTaskSensorWithBypass(ExternalTaskSensor):
  """Sensor that passes immediately if wait_for_conversion param is False."""

  @provide_session
  def poke(self, context, session=None):
    params = context.get("params") or {}
    dag_run = context.get("dag_run")
    conf = (dag_run.conf if dag_run else {}) or {}
    if not params.get("wait_for_conversion", True) or not conf.get(
        "wait_for_conversion", True
    ):
      self.log.info("Bypassing conversion sensor: wait_for_conversion is False")
      return True
    return super().poke(context, session=session)


# TODO(KevinYenky): Use the tests/end_to_end/cpu/ paths directly and remove this
# helper once all images the E2E DAGs run include AI-Hypercomputer/maxtext#6453.
def _e2e_script(rel_path: str) -> str:
  """Returns a shell command that runs a MaxText checkpoint conversion script.

  MaxText is moving the conversion scripts from tests/end_to_end/tpu/ to
  tests/end_to_end/cpu/. Until every image has the move, run the tpu/ copy
  when the image still has it and the cpu/ copy otherwise.
  """
  tpu_path = f"tests/end_to_end/tpu/{rel_path}"
  cpu_path = f"tests/end_to_end/cpu/{rel_path}"
  return (
      f'bash "$(if [ -f {tpu_path} ]; then echo {tpu_path};'
      f' else echo {cpu_path}; fi)"'
  )


with models.DAG(
    dag_id="maxtext_e2e_tpu_post_training",
    schedule=None,
    tags=[
        "maxtext",
        "post-training",
        "TPU",
    ],
    start_date=datetime.datetime(2026, 6, 10),
    catchup=False,
    params={
        "docker_image": Param(
            type="string",
            description="Docker image URI for the candidate to test",
        ),
        "run_name": Param(
            default="",
            type="string",
            description=(
                "Shared run name for checkpoints "
                "(defaults to post-{{ ts_nodash }})"
            ),
        ),
        "wait_for_conversion": Param(
            default=True,
            type="boolean",
            description=(
                "Whether to wait for Stage 1 conversion DAG via sensor. Set"
                " False when running standalone with pre-existing checkpoints."
            ),
        ),
        "smoke_only": Param(
            default=False,
            type="boolean",
            description=(
                "Whether to run only the models of the smoke set"
                " (dags/multipod/util/test_sets.py)."
            ),
        ),
    },
) as dag:
  # pylint: disable=line-too-long
  test_models = {
      "gemma3-4b": {
          "core_count": 4,
          "cpu_cluster": GkeClusters.CPU_N2_HIGHMEM_64_CLUSTER,
          "to_huggingface": _e2e_script("gemma3/4b/test_gemma3_to_hf.sh"),
          "post_training": {
              "sft": {
                  "command": "bash tests/end_to_end/tpu/gemma3/4b/test_gemma3_sft.sh",
                  "maxtext_ckpt_path": "gs://runner-maxtext-logs/gemma3-4b/sft/{run_name}/checkpoints/2/model_params",
              },
              "multimodal_sft": {
                  "command": "bash tests/end_to_end/tpu/gemma3/4b/test_gemma3_multimodal_sft.sh",
                  "maxtext_ckpt_path": "gs://runner-maxtext-logs/gemma3-4b/multimodal/sft/{run_name}/checkpoints/1/items",
                  "to_hf_flags": "true true",
              },
              "lora": {
                  "command": "bash tests/end_to_end/tpu/gemma3/4b/test_gemma3_lora.sh",
                  "maxtext_ckpt_path": "gs://runner-maxtext-logs/gemma3-4b/lora/{run_name}/checkpoints/2/model_params",
              },
              "rl": {
                  "command": "bash tests/end_to_end/tpu/gemma3/4b/test_gemma3_rl.sh",
                  "maxtext_ckpt_path": "gs://runner-maxtext-logs/gemma3-4b/rl/{run_name}/checkpoints/actor/2/model_params",
                  "core_count": 16,
                  "to_hf_flags": "false false",
              },
          },
      },
      "gemma4-26b": {
          "core_count": 32,
          "cpu_cluster": GkeClusters.CPU_N2_HIGHMEM_64_CLUSTER,
          "to_huggingface": _e2e_script("gemma4/26b/test_gemma4_to_hf.sh"),
          "post_training": {
              "sft": {
                  "command": "bash tests/end_to_end/tpu/gemma4/26b/test_gemma4_sft.sh",
                  "maxtext_ckpt_path": "gs://runner-maxtext-logs/gemma4-26b/sft/{run_name}/checkpoints/2/model_params",
                  "to_hf_flags": "false false",
              },
              "rl": {
                  "command": "bash tests/end_to_end/tpu/gemma4/26b/test_gemma4_rl.sh",
                  "maxtext_ckpt_path": "gs://runner-maxtext-logs/gemma4-26b/rl/{run_name}/checkpoints/actor/2/model_params",
                  "core_count": 64,
                  "to_hf_flags": "false false",
              },
          },
      },
      "llama3_1-70b": {
          "core_count": 32,
          "cpu_cluster": GkeClusters.CPU_N2_HIGHMEM_128_CLUSTER,
          "to_huggingface": _e2e_script(
              "llama3.1/70b/test_llama3.1_70b_to_hf.sh"
          ),
          "post_training": {
              "sft": {
                  "command": "bash tests/end_to_end/tpu/llama3.1/70b/test_llama3.1_70b_sft.sh",
                  "maxtext_ckpt_path": "gs://runner-maxtext-logs/llama3.1-70b/sft/{run_name}/checkpoints/2/model_params",
                  "to_hf_flags": "false true",
              },
              "rl": {
                  "command": "bash tests/end_to_end/tpu/llama3.1/70b/test_llama3.1_70b_rl.sh",
                  "maxtext_ckpt_path": "gs://runner-maxtext-logs/llama3.1-70b/rl/{run_name}/checkpoints/actor/2/model_params",
                  "core_count": 64,
                  "to_hf_flags": "false true",
              },
          },
      },
      "qwen3-30b": {
          "core_count": 16,
          "cpu_cluster": GkeClusters.CPU_N2_HIGHMEM_128_CLUSTER,
          "to_huggingface": _e2e_script("qwen3/30b/test_qwen3_to_hf.sh"),
          "post_training": {
              "sft": {
                  "command": "bash tests/end_to_end/tpu/qwen3/30b/test_qwen3_sft.sh",
                  "maxtext_ckpt_path": "gs://runner-maxtext-logs/qwen3-30b-a3b-base/sft/{run_name}/checkpoints/2/model_params",
                  "to_hf_flags": "true",
              },
              "rl": {
                  "command": "bash tests/end_to_end/tpu/qwen3/30b/test_qwen3_rl.sh",
                  "maxtext_ckpt_path": "gs://runner-maxtext-logs/qwen3-30b-a3b-base/rl/{run_name}/checkpoints/actor/2/model_params",
                  "core_count": 64,
                  "to_hf_flags": "true",
              },
          },
      },
      "qwen3-4b": {
          "core_count": 4,
          "cpu_cluster": GkeClusters.CPU_N2_HIGHMEM_64_CLUSTER,
          "to_huggingface": _e2e_script("qwen3/4b/test_qwen3_to_hf.sh"),
          "post_training": {
              "sft": {
                  "command": "bash tests/end_to_end/tpu/qwen3/4b/test_qwen3_sft.sh",
                  "maxtext_ckpt_path": "gs://runner-maxtext-logs/qwen3-4b/sft/{run_name}/checkpoints/2/model_params",
                  "to_hf_flags": "true",
              },
              "rl": {
                  "command": "bash tests/end_to_end/tpu/qwen3/4b/test_qwen3_rl.sh",
                  "maxtext_ckpt_path": "gs://runner-maxtext-logs/qwen3-4b/rl/{run_name}/checkpoints/actor/2/model_params",
                  "core_count": 16,
                  "to_hf_flags": "true",
              },
          },
      },
      "qwen3-vl-2b": {
          "core_count": 4,
          "cpu_cluster": GkeClusters.CPU_N2_HIGHMEM_64_CLUSTER,
          "to_huggingface": _e2e_script("qwen3/vl_2b/test_qwen3_to_hf.sh"),
          "post_training": {
              "multimodal_sft": {
                  "command": "bash tests/end_to_end/tpu/qwen3/vl_2b/test_qwen3_multimodal_sft.sh",
                  "maxtext_ckpt_path": "gs://runner-maxtext-logs/qwen3-vl-2b/multimodal/sft/{run_name}/checkpoints/1/items",
                  "to_hf_flags": "true false",
              },
          },
      },
      "gpt-oss-20b": {
          "core_count": 32,
          "cpu_cluster": GkeClusters.CPU_N2_HIGHMEM_64_CLUSTER,
          "to_huggingface": _e2e_script("gpt_oss/20b/test_gpt_oss_to_hf.sh"),
          "post_training": {
              "sft": {
                  "command": "bash tests/end_to_end/tpu/gpt_oss/20b/test_gpt_oss_sft.sh",
                  "maxtext_ckpt_path": "gs://runner-maxtext-logs/gpt-oss-20b/sft/{run_name}/checkpoints/2/model_params",
                  "to_hf_flags": "true",
              },
              "rl": {
                  "command": "bash tests/end_to_end/tpu/gpt_oss/20b/test_gpt_oss_rl.sh",
                  "maxtext_ckpt_path": "gs://runner-maxtext-logs/gpt-oss-20b/rl/{run_name}/checkpoints/actor/2/model_params",
                  "to_hf_flags": "true",
              },
          },
      },
      "qwen3_5-35b": {
          "core_count": 64,
          "cpu_cluster": GkeClusters.CPU_N2_HIGHMEM_128_CLUSTER,
          "to_huggingface": _e2e_script("qwen3.5/35b/test_qwen3.5_to_hf.sh"),
          "post_training": {
              "rl": {
                  "command": "bash tests/end_to_end/tpu/qwen3.5/35b/test_qwen3.5_rl.sh",
                  "maxtext_ckpt_path": "gs://runner-maxtext-logs/qwen3.5-35b-a3b/rl/{run_name}/checkpoints/actor/2/model_params",
                  "to_hf_flags": "true",
              },
          },
      },
  }
  # pylint: enable=line-too-long

  run_name = "{{ params.run_name if params.run_name else 'post-' ~ ts_nodash }}"
  # The Pathways images that each training workload ran, by test.
  pathways_records = {}

  for model, test_config in test_models.items():
    with TaskGroup(group_id=model) as model_group:
      wait_for_conversion = ExternalTaskSensorWithBypass(
          task_id="wait_for_conversion",
          external_dag_id="maxtext_e2e_checkpoint_conversion",
          external_task_group_id=model,
          mode="reschedule",
          poke_interval=60,
          timeout=10800,
          allowed_states=["success"],
          failed_states=["failed", "upstream_failed"],
      )
      # Before the sensor: Stage 1 doesn't convert the models that a smoke-only
      # run skips.
      chain(
          test_sets.in_test_set(suite="tpu_post_training", model=model),
          wait_for_conversion,
      )

      for mode, mode_test_config in test_config["post_training"].items():
        with TaskGroup(group_id=f"{mode}-{model}") as mode_group:
          goodput_job_name = f"{model}-{mode}-{run_name}"
          model_path = mode_test_config["maxtext_ckpt_path"].format(
              run_name=run_name
          )
          base_output_dir = model_path.split("/checkpoints/", maxsplit=1)[0]
          cleanup_cmd = (
              f"if gsutil ls {base_output_dir} >/dev/null 2>&1; then "
              f'echo "Retry detected (directory exists). Cleaning up..."; '
              f"gsutil -m rm -rf {base_output_dir} || true; "
              f"fi"
          )

          environment_variables = [
              "export M_ENABLE_GOODPUT_RECORDING=true",
              f"export M_GOODPUT_JOB_NAME={goodput_job_name}",
              "export TPU_MIN_LOG_LEVEL=0",
              "export TF_CPP_MIN_LOG_LEVEL=0",
              "export GRPC_KEEPALIVE_TIME_MS=60000",
              "export GRPC_KEEPALIVE_TIMEOUT_MS=120000",
              "export TPU_STDERR_LOG_LEVEL=0",
              "export JAX_PLATFORMS=proxy,cpu",
              "export JAX_BACKEND_TARGET=grpc://127.0.0.1:29000",
              "export ENABLE_PATHWAYS_PERSISTENCE='1'",
              cleanup_cmd,
          ]

          command = mode_test_config["command"]
          training_cmd = (
              " && ".join(
                  environment_variables + [f"{command} {run_name} true"]
              ),
          )
          base_tpu_cluster = GkeClusters.TPU_V6E_BODABORG_NAP_CLUSTER
          training_core_count = mode_test_config.get(
              "core_count",
              test_config.get("core_count", base_tpu_cluster.core_count),
          )
          training_cluster = base_tpu_cluster.override(
              core_count=training_core_count
          )
          mode_short_name = "multim" if mode == "multimodal_sft" else mode
          training_task = gke_config.get_gke_config(
              time_out_in_min=60,
              num_slices=1,
              cluster=training_cluster,
              test_name=mode_short_name,
              run_model_cmds=training_cmd,
              secret_env=SECRET_ENV,
              docker_image="{{ params.docker_image }}",
              test_owner=test_owner.SURBHI_J,
              use_pathways=True,
              priority="medium",
              max_restart=3,
              use_gcluster=True,
              workload_provision_timeout=WORKLOAD_PROVISION_TIMEOUT,
          ).run(skip_post_process=True)

          check_goodput_task = check_workload_goodput(
              workload_id=goodput_job_name,
              project_id=training_cluster.project,
              using_pathways=True,
          )

          check_decode_task = decode_check.check_decode_output(
              workload_id=decode_check.workload_id_of(training_task),
              project_id=training_cluster.project,
              cluster_name=training_cluster.name,
              namespace=training_cluster.namespace,
              test_name=f"{model} {mode}",
              blocking=True,
          )

          # Reads the Pathways images while the workload runs: its pods are
          # deleted when it ends.
          record_pathways_task = pathways_images.record_pathways_images(
              workload_id=decode_check.workload_id_of(training_task),
              project_id=training_cluster.project,
              region=gke.zone_to_region(training_cluster.zone),
              cluster_name=training_cluster.name,
              namespace=training_cluster.namespace,
          )
          chain(
              pathways_images.workload_start_of(training_task),
              record_pathways_task,
          )
          pathways_records[f"{model} {mode}"] = record_pathways_task

          to_hf_flags = mode_test_config.get("to_hf_flags", "false true")
          to_hf_script = test_config["to_huggingface"]
          convert_to_huggingface_cmd = (
              'export HF_HOME="/mnt/shm/hf_cache"',
              f"{to_hf_script} {run_name} {model_path} {to_hf_flags}",
          )
          convert_to_huggingface_task = (
              gke_config.get_maxtext_cpu_end_to_end_gke_config(
                  time_out_in_min=90,
                  test_name="to-hf",
                  run_model_cmds=convert_to_huggingface_cmd,
                  secret_env=SECRET_ENV,
                  docker_image="{{ params.docker_image }}",
                  cluster=test_config["cpu_cluster"],
                  test_owner=test_owner.SURBHI_J,
                  priority="very-high",
                  use_gcluster=True,
                  mounts="/dev/shm;/mnt/shm;rw",
              ).run(skip_post_process=True)
          )

          chain(
              wait_for_conversion,
              training_task,
              [
                  check_goodput_task,
                  check_decode_task,
                  convert_to_huggingface_task,
              ],
          )

  pathways_images.write_pathways_images(
      records=pathways_records, run_name=run_name, dag_run_id="{{ run_id }}"
  )
