# Copyright 2025 Google LLC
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
A DAG that validates the JSON output of the tpu-info CLI on TPU pods.
"""

import copy
import datetime
import json
import os
import re
import tempfile
import logging
from typing import Any

from airflow import models
from airflow.decorators import task
from airflow.exceptions import AirflowFailException
from airflow.models.baseoperator import chain
from airflow.utils.task_group import TaskGroup
from dags.common.task_group_with_timeout import TaskGroupWithTimeout
from airflow.utils.trigger_rule import TriggerRule

from dags import composer_env
from dags.common import test_owner
from dags.common.scheduling_helper.scheduling_helper import (
    SchedulingHelper,
    get_dag_timeout,
)
from dags.tpu_observability.configs.common import (
    GCS_CONFIG_PATH,
    GCS_JOBSET_CONFIG_PATH,
    MachineConfigMap,
    TpuConfig,
)
from dags.tpu_observability.utils import jobset_util as jobset
from dags.tpu_observability.utils import node_pool_util as node_pool
from dags.tpu_observability.utils import tpu_info_util as tpu_info
from dags.tpu_observability.utils.jobset_util import Workload
from xlml.utils import subprocess_utils as subprocess
from dags.common.scheduling_helper.scheduling_helper import SchedulingHelper, get_dag_timeout

DAG_ID = "tpu_info_format_validation_dag"
DAGRUN_TIMEOUT = get_dag_timeout(DAG_ID)

PRE_TEST_TIMEOUT = datetime.timedelta(minutes=20)
POST_TEST_TIMEOUT = datetime.timedelta(minutes=10)
TEST_TIMEOUT = DAGRUN_TIMEOUT - PRE_TEST_TIMEOUT - POST_TEST_TIMEOUT
SCHEDULE = SchedulingHelper.arrange_schedule_time(DAG_ID)

# Distribution metrics whose rows hold the percentiles of one transfer size.
DISTRIBUTION_METRICS = [
    "buffer_transfer_latency",
    "inbound_buffer_transfer_latency",
    "grpc_tcp_min_rtt",
    "grpc_tcp_delivery_rate",
]
QUERY_METRICS = ["tensorcore_utilization", *DISTRIBUTION_METRICS]


@task
def validate_tpu_info_format(
    info: node_pool.Info,
    tpu_config: TpuConfig,
    tpu_cores_per_pod: int,
    pod_names: list[str],
) -> None:
  """Runs tpu-info and all validations sequentially across all pods.

  A pod sees the TPU chips it requests (`tpu_cores_per_pod` of the JobSet),
  e.g. 4 on each host of a 2x4 slice of ct6e-standard-4t, and v6e has one
  TensorCore per chip, so each pod reports `tpu_cores_per_pod` devices and
  TensorCores.
  """

  failed_pods = []
  for pod_name in pod_names:
    logging.info(
        "Executing tpu-info and performing format validation for pod: %s",
        pod_name,
    )

    try:
      with tempfile.NamedTemporaryFile() as temp_config_file:
        env = os.environ.copy()
        env["KUBECONFIG"] = temp_config_file.name

        subprocess.run_exec(
            jobset.Command.get_credentials_command(info), env=env
        )
        exec_prefix = f"kubectl exec {pod_name} -n default --"
        version_output = subprocess.run_exec(
            f"{exec_prefix} {tpu_info.VERSION_COMMAND}", env=env
        )
        dashboard_output = subprocess.run_exec(
            f"{exec_prefix} {tpu_info.DASHBOARD_COMMAND}", env=env
        )
        query_output = subprocess.run_exec(
            f"{exec_prefix} {tpu_info.query_command(QUERY_METRICS)}", env=env
        )

      version = tpu_info.parse_version(version_output)
      dashboard = tpu_info.parse_dashboard(dashboard_output)
      metrics = tpu_info.parse_query(query_output, QUERY_METRICS)

      validate_accelerator_type(version, tpu_config)
      validate_chips(dashboard, tpu_cores_per_pod)
      validate_runtime(dashboard)
      validate_tensorcore(metrics["tensorcore_utilization"], tpu_cores_per_pod)
      for metric_name in DISTRIBUTION_METRICS:
        validate_distribution(metric_name, metrics[metric_name])
      logging.info("Validation succeeded for pod: %s", pod_name)
    except Exception as e:
      logging.error("Validation failed for pod: %s. Error: %s", pod_name, e)
      failed_pods.append((pod_name, e))

  if failed_pods:
    failed_pod_names = [name for name, _ in failed_pods]
    logging.error("The following pods failed validation: %s", failed_pod_names)
    raise AirflowFailException(
        f"Task failed because validation failed on pods: {failed_pod_names}"
    )


def _is_number(value: Any) -> bool:
  return isinstance(value, (int, float)) and not isinstance(value, bool)


def _raise_on_errors(section: str, errors: list[str], raw_output: Any):
  """Raises an AirflowFailException listing the errors found in a section."""
  if errors:
    error_summary = "\n".join(errors)
    raise AirflowFailException(
        f"Validation failed for {section} with {len(errors)} error(s):\n"
        f"{error_summary}\n\nRaw tpu-info output:\n"
        f"{json.dumps(raw_output, indent=2)}"
    )


def validate_accelerator_type(version: dict[str, Any], tpu_config: TpuConfig):
  """
  Validates the accelerator type reported by `tpu-info --version`.

  The dashboard of tpu-info 1.0.0 no longer reports the chip type, so it is
  checked against the version info instead.
  """
  tpu_type = tpu_config.tpu_version.value
  accelerator_type = version.get("accelerator_type")

  errors = []
  if not (isinstance(accelerator_type, str) and tpu_type in accelerator_type):
    errors.append(
        f"Unexpected accelerator_type; expect: string contains '{tpu_type}';"
        f" got: {accelerator_type!r}"
    )

  _raise_on_errors("version info", errors, version)


def validate_chips(dashboard: dict[str, Any], expected_rows: int):
  """
  Validates the device count, device paths and owner PIDs of the dashboard.
  A device on a non-first host of a slice may have no owner process.
  """
  devices = dashboard["devices"]

  if len(devices) != expected_rows:
    raise AirflowFailException(
        f"Unexpected device count; expect: {expected_rows}; got:"
        f" {len(devices)}"
    )

  # tpu-info 1.0.0 looks for the owner of device N at /dev/vfio/N or on the
  # N-th local chip. On a non-first host of a slice, the device IDs start from
  # an offset (e.g., 4-7 on the second host of a 2x4 slice) while the local
  # chips start from /dev/vfio/0, so tpu-info reports no owner there.
  offset = min(
      (d["device_id"] for d in devices if isinstance(d.get("device_id"), int)),
      default=0,
  )

  errors = []
  devices_without_owner = []
  for device in devices:
    device_id = device.get("device_id")
    device_path = device.get("device_path")
    if not (
        isinstance(device_path, str)
        and re.fullmatch(r"/dev/vfio/\d+", device_path)
    ):
      errors.append(
          f"Unexpected device_path of device {device_id}; expect:"
          f" '/dev/vfio/NNN'; got: {device_path!r}"
      )

    process = device.get("process")
    if process is None and offset > 0:
      devices_without_owner.append(device_id)
      continue
    pid = (process or {}).get("pid")
    if not (isinstance(pid, int) and not isinstance(pid, bool) and pid > 0):
      errors.append(
          f"Unexpected process pid of device {device_id}; expect: a positive"
          f" integer; got: {pid!r}"
      )

  if devices_without_owner:
    logging.info(
        "Skip the owner PID check of devices %s, which tpu-info cannot find"
        " on a non-first host of a slice (device ID offset %d).",
        devices_without_owner,
        offset,
    )
  _raise_on_errors("dashboard devices", errors, devices)


def validate_runtime(dashboard: dict[str, Any]):
  """
  Validates the HBM usage, duty cycle and HBM bandwidth utilization of each
  device in the dashboard. The HBM bandwidth utilization may be null.
  """
  devices = dashboard["devices"]

  errors = []
  for device in devices:
    device_id = device.get("device_id")
    used = device.get("memory_used_bytes")
    total = device.get("memory_total_bytes")
    if not (_is_number(used) and _is_number(total) and 0 <= used <= total):
      errors.append(
          f"Unexpected HBM usage of device {device_id}; expect: 'used HBM <="
          f" total HBM' in bytes; got: used={used!r}, total={total!r}"
      )

    for key in ("duty_cycle_pct", "hbm_bandwidth_util_pct"):
      if key not in device:
        errors.append(f"Missing {key} of device {device_id}")
        continue
      value = device[key]
      # tpu-info reports the HBM bandwidth utilization as null when libtpu
      # does not provide it, as on v6e.
      if key == "hbm_bandwidth_util_pct" and value is None:
        continue
      if not (_is_number(value) and 0.0 <= value <= 100.0):
        errors.append(
            f"Unexpected {key} of device {device_id}; expect: 'a percentage"
            f" between 0.0-100.0'; got: {value!r}"
        )

  _raise_on_errors("dashboard devices", errors, devices)


def validate_tensorcore(rows: tpu_info.MetricRows, expected_rows: int):
  """
  Validates the row count and values of metric 'tensorcore_utilization'.
  """
  if len(rows) != expected_rows:
    raise AirflowFailException(
        f"Unexpected row count; expect: {expected_rows}; got: {len(rows)}"
    )

  errors = []
  for row in rows:
    value = row.get("utilization")
    if not (_is_number(value) and 0.0 < value <= 100.0):
      errors.append(
          f"Unexpected utilization of core {row.get('core_id')}; expect: 'a"
          f" percentage > 0.0 and <= 100.0'; got: {value!r}"
      )

  _raise_on_errors("tensorcore_utilization", errors, rows)


def validate_distribution(metric_name: str, rows: tpu_info.MetricRows):
  """
  Validates that every percentile of a distribution metric is positive.
  """
  errors = []
  for row in rows:
    for percentile in ("p50", "p90", "p95", "p999"):
      value = row.get(percentile)
      if not (_is_number(value) and value > 0):
        errors.append(
            f"Unexpected {percentile} of transfer size"
            f" {row.get('transfer_size')!r}; expect: 'a positive number'; got:"
            f" {value!r}"
        )

  _raise_on_errors(metric_name, errors, rows)


# Keyword arguments are generated dynamically at runtime (pylint does not
# know this signature).
with models.DAG(  # pylint: disable=unexpected-keyword-arg
    dag_id=DAG_ID,
    start_date=datetime.datetime(2025, 8, 15),
    default_args={
        "retries": 0,
        "owner": test_owner.YUNA_T,
    },
    schedule=SCHEDULE if composer_env.is_prod_env() else None,
    dagrun_timeout=DAGRUN_TIMEOUT,
    catchup=False,
    tags=["gke", "tpu-observability", "tpu-info", "TPU", "v6e-8"],
    description=(
        "This DAG verifies the JSON output of the tpu-info CLI tool: the "
        "accelerator type, the devices of the dashboard, TensorCore "
        "utilization, and the buffer transfer latency, inbound buffer "
        "transfer latency, gRPC TCP minimum RTT and gRPC TCP delivery rate "
        "distributions."
    ),
    doc_md="""
      # Format Validation DAG
      # This DAG verifies the JSON output of tpu-info.

      ### Description
      This DAG automates the validation of the tpu-info command-line tool's
      JSON output. It verifies the accelerator type reported by
      `tpu-info --version`, the structure and content of the dashboard's
      devices (device paths, owner processes, HBM usage, duty cycle and HBM
      bandwidth utilization), TensorCore utilization, and the buffer transfer
      latency, inbound buffer transfer latency, gRPC TCP minimum RTT and gRPC
      TCP delivery rate distributions, by running the tool on a live GKE
      cluster with TPU node pools.

      ### Prerequisites
      This test requires an existing GKE cluster.
      A pre-built Docker image containing the necessary jax, libtpu, and
      tpu-info (1.0.0 or later) packages must also be available in a
      repository accessible by the GKE cluster.

      ### Procedures
      The DAG begins by creating temporary GKE TPU node pools for the test.
      Once the node pools are running, it schedules a Kubernetes JobSet and
      waits for the pods to become active. It then runs
      `tpu-info --version --format json`, `tpu-info dashboard --format json`
      and `tpu-info query --format json` within these pods, and a series of
      validation tasks check the output for the expected accelerator type,
      device and row counts, and value ranges.
      Finally, regardless of the test outcome, the DAG cleans up all created
      resources, including the JobSet and the temporary node pools.
      """,
) as dag:
  for machine in MachineConfigMap:
    config = machine.value

    # Keyword arguments are generated dynamically at runtime (pylint does not
    # know this signature).
    with TaskGroup(  # pylint: disable=unexpected-keyword-arg
        group_id=f"v{config.tpu_version.value}"
    ):
      cluster_info = node_pool.build_node_pool_info_from_gcs_yaml(
          gcs_path=GCS_CONFIG_PATH,
          dag_name=DAG_ID,
          is_prod=composer_env.is_prod_env(),
          machine_type=config.machine_version.value,
          tpu_topology=config.tpu_topology,
      )

      jobset_config = jobset.build_jobset_from_gcs_yaml(
          gcs_path=GCS_JOBSET_CONFIG_PATH,
          dag_name=DAG_ID,
      )

      selector = jobset.generate_node_pool_selector(DAG_ID)

      jobset_name = jobset.generate_jobset_name(jobset_config.dag_id_prefix)

      cluster_info_2 = copy.deepcopy(cluster_info)
      cluster_info_2.node_pool_name = f"{cluster_info.node_pool_name}-2"

      with TaskGroupWithTimeout(
          group_id="pre_test",
          timeout=PRE_TEST_TIMEOUT,
      ) as pre_test:
        create_first_node_pool = node_pool.create.override(
            task_id="node_pool_1",
            retries=2,
        )(
            node_pool=cluster_info,
            node_pool_selector=selector,
        )

        create_second_node_pool = node_pool.create.override(
            task_id="node_pool_2",
            retries=2,
        )(
            node_pool=cluster_info_2,
            node_pool_selector=selector,
        )

        startup = jobset.create_jobset_startup_tasks(
            node_pool=cluster_info,
            jobset_config=jobset_config,
            jobset_name=jobset_name,
            node_pool_selector=selector,
            workload_type=Workload.JAX_TPU_BENCHMARK,
        )

        chain([create_first_node_pool, create_second_node_pool], *startup.tasks)

      with TaskGroupWithTimeout(
          group_id="test",
          timeout=TEST_TIMEOUT,
      ) as test:
        validate_format = validate_tpu_info_format.override(
            task_id="validate_tpu_info_format"
        )(
            info=cluster_info,
            tpu_config=config,
            tpu_cores_per_pod=jobset_config.tpu_cores_per_pod,
            pod_names=startup.running_pods,
        )

      with TaskGroupWithTimeout(
          group_id="post_test",
          timeout=POST_TEST_TIMEOUT,
          is_teardown=True,
      ) as post_test:
        clean_up_workload = jobset.end_workload.override(
            task_id="clean_up_workload", trigger_rule=TriggerRule.ALL_DONE
        )(
            node_pool=cluster_info,
            jobset_config=jobset_config,
            jobset_name=jobset_name,
        )

        cleanup_first_node_pool = node_pool.delete.override(
            task_id="cleanup_node_pool_1",
            trigger_rule=TriggerRule.ALL_DONE,
            retries=2,
        )(node_pool=cluster_info)

        cleanup_second_node_pool = node_pool.delete.override(
            task_id="cleanup_node_pool_2",
            trigger_rule=TriggerRule.ALL_DONE,
            retries=2,
        )(node_pool=cluster_info_2)

        chain(
            clean_up_workload, cleanup_first_node_pool, cleanup_second_node_pool
        )

      chain(
          selector,
          jobset_name,
          pre_test,
          test,
          post_test,
      )
