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

"""Utilities to construct configs for multipod DAGs on GKE."""

from collections.abc import Iterable
import datetime
from typing import Any, Literal, overload

from dags import gcs_bucket
from dags.common.vm_resource import CpuVersion, GkeClusters, Project
from xlml.apis import gcp_config, metric_config, task, test_config
from xlml.apis.gke_cluster_config import GkeClusterConfig
from xlml.utils import gcluster, xpk

# XPK has no n2-highmem CPU device types, so clusters with these machines can
# only be used through Cluster Toolkit (gcluster).
_GCLUSTER_ONLY_CPU_VERSIONS = frozenset(
    {CpuVersion.N2_HIGHMEM_64, CpuVersion.N2_HIGHMEM_128}
)


@overload
def get_gke_config(
    time_out_in_min: int,
    test_name: str,
    docker_image: str,
    test_owner: str,
    run_model_cmds: Iterable[str],
    use_gcluster: Literal[False] = False,
    cluster: GkeClusterConfig = GkeClusters.TPU_V4_8_MAXTEXT_CLUSTER,
    num_slices: int = 1,
    dataset_name: metric_config.DatasetOption = (
        metric_config.DatasetOption.XLML_DATASET
    ),
    dataset_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    composer_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    base_output_directory: str = None,
    metric_aggregation_strategy: metric_config.AggregationStrategy = None,
    user_specified_job_metric_config: metric_config.MetricConfig = None,
    priority: str = "high",
    max_restart: int = 0,
    ramdisk_directory: str = "",
    mtc_enabled: bool = False,
    use_pathways: bool = False,
    xpk_branch: str = xpk.MAIN_BRANCH,
    restart_on_exit_codes: Iterable[int] | None = None,
    workload_provision_timeout: datetime.timedelta = (
        task.RunnerConfig.workload_provision_timeout
    ),
    secret_env: dict[str, str] | None = None,
) -> task.XpkTask:
  pass


@overload
def get_gke_config(
    time_out_in_min: int,
    test_name: str,
    docker_image: str,
    test_owner: str,
    run_model_cmds: Iterable[str],
    use_gcluster: Literal[True],
    cluster: GkeClusterConfig = GkeClusters.TPU_V4_8_MAXTEXT_CLUSTER,
    num_slices: int = 1,
    dataset_name: metric_config.DatasetOption = (
        metric_config.DatasetOption.XLML_DATASET
    ),
    dataset_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    composer_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    base_output_directory: str = None,
    metric_aggregation_strategy: metric_config.AggregationStrategy = None,
    user_specified_job_metric_config: metric_config.MetricConfig = None,
    priority: str = "high",
    max_restart: int = 0,
    ramdisk_directory: str = "",
    mtc_enabled: bool = False,
    use_pathways: bool = False,
    gcluster_version: str = gcluster.DEFAULT_GCLUSTER_VERSION,
    mounts: str | Iterable[str] | None = None,
    pathways_gcs_location: str = "",
    restart_on_exit_codes: Iterable[int] | None = None,
    workload_provision_timeout: datetime.timedelta = (
        task.RunnerConfig.workload_provision_timeout
    ),
    secret_env: dict[str, str] | None = None,
) -> task.GclusterTask:
  pass


def get_gke_config(
    time_out_in_min: int,
    test_name: str,
    docker_image: str,
    test_owner: str,
    run_model_cmds: Iterable[str],
    use_gcluster: bool = False,
    cluster: GkeClusterConfig = GkeClusters.TPU_V4_8_MAXTEXT_CLUSTER,
    num_slices: int = 1,
    dataset_name: metric_config.DatasetOption = (
        metric_config.DatasetOption.XLML_DATASET
    ),
    dataset_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    composer_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    base_output_directory: str = None,
    metric_aggregation_strategy: metric_config.AggregationStrategy = None,
    user_specified_job_metric_config: metric_config.MetricConfig = None,
    priority: str = "high",
    max_restart: int = 0,
    ramdisk_directory: str = "",
    mtc_enabled: bool = False,
    use_pathways: bool = False,
    gcluster_version: str = gcluster.DEFAULT_GCLUSTER_VERSION,
    mounts: str | Iterable[str] | None = None,
    pathways_gcs_location: str = "",
    xpk_branch: str = xpk.MAIN_BRANCH,
    restart_on_exit_codes: Iterable[int] | None = None,
    workload_provision_timeout: datetime.timedelta = (
        task.RunnerConfig.workload_provision_timeout
    ),
    secret_env: dict[str, str] | None = None,
) -> task.GclusterTask | task.XpkTask:
  """Constructs a GKE task for either Cluster Toolkit (gcluster) or XPK."""
  job_gcp_config = gcp_config.GCPConfig(
      project_name=cluster.project,
      zone=cluster.zone,
      dataset_name=dataset_name,
      dataset_project=dataset_project,
      composer_project=composer_project,
  )

  job_test_config = test_config.TpuGkeTest(
      test_config.Tpu(
          version=cluster.device_version,
          cores=cluster.core_count,
      ),
      test_name=test_name,
      run_model_cmds=run_model_cmds,
      set_up_cmds=None,
      timeout=datetime.timedelta(minutes=time_out_in_min),
      task_owner=test_owner,
      num_slices=num_slices,
      cluster_name=cluster.name,
      docker_image=docker_image,
      namespace=cluster.namespace,
      mounts=mounts if use_gcluster else None,
      secret_env=secret_env or {},
  )
  job_metric_config = user_specified_job_metric_config
  if job_metric_config is None:
    job_metric_config = (
        metric_config.MetricConfig(
            tensorboard_summary=metric_config.SummaryConfig(
                file_location=base_output_directory,
                aggregation_strategy=metric_aggregation_strategy,
                use_regex_file_location=True,
            ),
        )
        if base_output_directory and metric_aggregation_strategy
        else None
    )

  if use_gcluster:
    runner_config = task.GclusterRunnerConfig(
        task_test_config=job_test_config,
        task_gcp_config=job_gcp_config,
        task_metric_config=job_metric_config,
        priority=priority,
        max_restart=max_restart,
        restart_on_exit_codes=restart_on_exit_codes,
        gcluster_version=gcluster_version,
        ramdisk_directory=ramdisk_directory,
        mtc_enabled=mtc_enabled,
        use_pathways=use_pathways,
        pathways_gcs_location=pathways_gcs_location,
        mounts=mounts,
        queue=cluster.queue,
        workload_provision_timeout=workload_provision_timeout,
    )
    return task.GclusterTask(
        runner_config=runner_config,
    )

  runner_config = task.XpkRunnerConfig(
      task_test_config=job_test_config,
      task_gcp_config=job_gcp_config,
      task_metric_config=job_metric_config,
      priority=priority,
      max_restart=max_restart,
      restart_on_exit_codes=restart_on_exit_codes,
      xpk_branch=xpk_branch,
      ramdisk_directory=ramdisk_directory,
      mtc_enabled=mtc_enabled,
      use_pathways=use_pathways,
      workload_provision_timeout=workload_provision_timeout,
  )
  return task.XpkTask(
      runner_config=runner_config,
  )


@overload
def get_gke_config_with_interrupt(
    time_out_in_min: int,
    test_name: str,
    docker_image: str,
    test_owner: str,
    run_model_cmds: Iterable[str],
    expect_reach_to_step: int,
    use_gcluster: Literal[False] = False,
    cluster: GkeClusterConfig = GkeClusters.TPU_V4_8_MAXTEXT_CLUSTER,
    num_slices: int = 1,
    dataset_name: metric_config.DatasetOption = (
        metric_config.DatasetOption.XLML_DATASET
    ),
    dataset_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    composer_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    base_output_directory: str = None,
    metric_aggregation_strategy: metric_config.AggregationStrategy = None,
    user_specified_job_metric_config: metric_config.MetricConfig = None,
    last_node: bool = False,
    check_file_exists: bool = False,
    priority: str = "high",
    max_restart: int = 0,
    xpk_branch: str = xpk.MAIN_BRANCH,
    ramdisk_directory: str = "",
    mtc_enabled: bool = False,
    use_pathways: bool = False,
    restart_on_exit_codes: Iterable[int] | None = None,
) -> task.XpkNodeInterruptionTask:
  pass


@overload
def get_gke_config_with_interrupt(
    time_out_in_min: int,
    test_name: str,
    docker_image: str,
    test_owner: str,
    run_model_cmds: Iterable[str],
    expect_reach_to_step: int,
    use_gcluster: Literal[True],
    cluster: GkeClusterConfig = GkeClusters.TPU_V4_8_MAXTEXT_CLUSTER,
    num_slices: int = 1,
    dataset_name: metric_config.DatasetOption = (
        metric_config.DatasetOption.XLML_DATASET
    ),
    dataset_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    composer_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    base_output_directory: str = None,
    metric_aggregation_strategy: metric_config.AggregationStrategy = None,
    user_specified_job_metric_config: metric_config.MetricConfig = None,
    last_node: bool = False,
    check_file_exists: bool = False,
    priority: str = "high",
    max_restart: int = 0,
    ramdisk_directory: str = "",
    mtc_enabled: bool = False,
    use_pathways: bool = False,
    gcluster_version: str = gcluster.DEFAULT_GCLUSTER_VERSION,
    mounts: str | Iterable[str] | None = None,
    pathways_gcs_location: str = "",
    restart_on_exit_codes: Iterable[int] | None = None,
) -> task.GclusterNodeInterruptionTask:
  pass


def get_gke_config_with_interrupt(
    time_out_in_min: int,
    test_name: str,
    docker_image: str,
    test_owner: str,
    run_model_cmds: Iterable[str],
    expect_reach_to_step: int,
    use_gcluster: bool = False,
    cluster: GkeClusterConfig = GkeClusters.TPU_V4_8_MAXTEXT_CLUSTER,
    num_slices: int = 1,
    dataset_name: metric_config.DatasetOption = (
        metric_config.DatasetOption.XLML_DATASET
    ),
    dataset_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    composer_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    base_output_directory: str = None,
    metric_aggregation_strategy: metric_config.AggregationStrategy = None,
    user_specified_job_metric_config: metric_config.MetricConfig = None,
    last_node: bool = False,
    check_file_exists: bool = False,
    priority: str = "high",
    max_restart: int = 0,
    xpk_branch: str = xpk.MAIN_BRANCH,
    ramdisk_directory: str = "",
    mtc_enabled: bool = False,
    use_pathways: bool = False,
    gcluster_version: str = gcluster.DEFAULT_GCLUSTER_VERSION,
    mounts: str | Iterable[str] | None = None,
    pathways_gcs_location: str = "",
    restart_on_exit_codes: Iterable[int] | None = None,
) -> task.GclusterNodeInterruptionTask | task.XpkNodeInterruptionTask:
  """Constructs an interruption task for either Cluster Toolkit (gcluster) or XPK."""
  job_gcp_config = gcp_config.GCPConfig(
      project_name=cluster.project,
      zone=cluster.zone,
      dataset_name=dataset_name,
      dataset_project=dataset_project,
      composer_project=composer_project,
  )

  job_test_config = test_config.TpuGkeTest(
      test_config.Tpu(
          version=cluster.device_version,
          cores=cluster.core_count,
      ),
      test_name=test_name,
      run_model_cmds=run_model_cmds,
      set_up_cmds=None,
      timeout=datetime.timedelta(minutes=time_out_in_min),
      task_owner=test_owner,
      num_slices=num_slices,
      cluster_name=cluster.name,
      docker_image=docker_image,
      namespace=cluster.namespace,
      mounts=mounts if use_gcluster else None,
  )
  job_metric_config = user_specified_job_metric_config
  if job_metric_config is None:
    job_metric_config = (
        metric_config.MetricConfig(
            tensorboard_summary=metric_config.SummaryConfig(
                file_location=base_output_directory,
                aggregation_strategy=metric_aggregation_strategy,
                use_regex_file_location=True,
            ),
        )
        if base_output_directory and metric_aggregation_strategy
        else None
    )

  if use_gcluster:
    runner_config = task.GclusterRunnerConfig(
        task_test_config=job_test_config,
        task_gcp_config=job_gcp_config,
        task_metric_config=job_metric_config,
        priority=priority,
        max_restart=max_restart,
        restart_on_exit_codes=restart_on_exit_codes,
        gcluster_version=gcluster_version,
        ramdisk_directory=ramdisk_directory,
        mtc_enabled=mtc_enabled,
        use_pathways=use_pathways,
        pathways_gcs_location=pathways_gcs_location,
        mounts=mounts,
        queue=cluster.queue,
    )
    return task.GclusterNodeInterruptionTask(
        runner_config=runner_config,
        expect_reach_to_step=expect_reach_to_step,
        last_node=last_node,
        check_file_exists=check_file_exists,
    )

  runner_config = task.XpkRunnerConfig(
      task_test_config=job_test_config,
      task_gcp_config=job_gcp_config,
      task_metric_config=job_metric_config,
      priority=priority,
      max_restart=max_restart,
      restart_on_exit_codes=restart_on_exit_codes,
      xpk_branch=xpk_branch,
      ramdisk_directory=ramdisk_directory,
      mtc_enabled=mtc_enabled,
      use_pathways=use_pathways,
  )

  return task.XpkNodeInterruptionTask(
      runner_config=runner_config,
      expect_reach_to_step=expect_reach_to_step,
      last_node=last_node,
      check_file_exists=check_file_exists,
  )


@overload
def get_gke_config_with_name_gen_and_quarantine(
    time_out_in_min: int,
    test_name: str,
    docker_image: str,
    test_owner: str,
    run_model_cmds: Iterable[str],
    use_gcluster: Literal[False] = False,
    cluster: GkeClusterConfig = GkeClusters.TPU_V4_8_MAXTEXT_CLUSTER,
    num_slices: int = 1,
    dataset_name: metric_config.DatasetOption = (
        metric_config.DatasetOption.XLML_DATASET
    ),
    dataset_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    composer_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    base_output_directory: str = None,
    metric_aggregation_strategy: metric_config.AggregationStrategy = None,
    user_specified_job_metric_config: metric_config.MetricConfig = None,
    quarantine_task_group: Any = None,
    run_name_env: str = "M_RUN_NAME",
    nested_run_name_in_tb_file_location: bool = True,
    priority: str = "high",
    max_restart: int = 0,
    ramdisk_directory: str = "",
    mtc_enabled: bool = False,
    use_pathways: bool = False,
    xpk_branch: str = xpk.MAIN_BRANCH,
    restart_on_exit_codes: Iterable[int] | None = None,
) -> task.XpkNameGenAndQuarantineTask:
  pass


@overload
def get_gke_config_with_name_gen_and_quarantine(
    time_out_in_min: int,
    test_name: str,
    docker_image: str,
    test_owner: str,
    run_model_cmds: Iterable[str],
    use_gcluster: Literal[True],
    cluster: GkeClusterConfig = GkeClusters.TPU_V4_8_MAXTEXT_CLUSTER,
    num_slices: int = 1,
    dataset_name: metric_config.DatasetOption = (
        metric_config.DatasetOption.XLML_DATASET
    ),
    dataset_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    composer_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    base_output_directory: str = None,
    metric_aggregation_strategy: metric_config.AggregationStrategy = None,
    user_specified_job_metric_config: metric_config.MetricConfig = None,
    quarantine_task_group: Any = None,
    run_name_env: str = "M_RUN_NAME",
    nested_run_name_in_tb_file_location: bool = True,
    priority: str = "high",
    max_restart: int = 0,
    ramdisk_directory: str = "",
    mtc_enabled: bool = False,
    use_pathways: bool = False,
    gcluster_version: str = gcluster.DEFAULT_GCLUSTER_VERSION,
    mounts: str | Iterable[str] | None = None,
    pathways_gcs_location: str = "",
    restart_on_exit_codes: Iterable[int] | None = None,
) -> task.GclusterNameGenAndQuarantineTask:
  pass


def get_gke_config_with_name_gen_and_quarantine(
    time_out_in_min: int,
    test_name: str,
    docker_image: str,
    test_owner: str,
    run_model_cmds: Iterable[str],
    use_gcluster: bool = False,
    cluster: GkeClusterConfig = GkeClusters.TPU_V4_8_MAXTEXT_CLUSTER,
    num_slices: int = 1,
    dataset_name: metric_config.DatasetOption = (
        metric_config.DatasetOption.XLML_DATASET
    ),
    dataset_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    composer_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    base_output_directory: str = None,
    metric_aggregation_strategy: metric_config.AggregationStrategy = None,
    user_specified_job_metric_config: metric_config.MetricConfig = None,
    quarantine_task_group: Any = None,
    run_name_env: str = "M_RUN_NAME",
    nested_run_name_in_tb_file_location: bool = True,
    priority: str = "high",
    max_restart: int = 0,
    ramdisk_directory: str = "",
    mtc_enabled: bool = False,
    use_pathways: bool = False,
    gcluster_version: str = gcluster.DEFAULT_GCLUSTER_VERSION,
    mounts: str | Iterable[str] | None = None,
    pathways_gcs_location: str = "",
    xpk_branch: str = xpk.MAIN_BRANCH,
    restart_on_exit_codes: Iterable[int] | None = None,
) -> task.GclusterNameGenAndQuarantineTask | task.XpkNameGenAndQuarantineTask:
  """Constructs a GKE name-gen/quarantine task for Cluster Toolkit or XPK."""
  job_gcp_config = gcp_config.GCPConfig(
      project_name=cluster.project,
      zone=cluster.zone,
      dataset_name=dataset_name,
      dataset_project=dataset_project,
      composer_project=composer_project,
  )

  job_test_config = test_config.TpuGkeTest(
      test_config.Tpu(
          version=cluster.device_version,
          cores=cluster.core_count,
      ),
      test_name=test_name,
      run_model_cmds=run_model_cmds,
      set_up_cmds=None,
      timeout=datetime.timedelta(minutes=time_out_in_min),
      task_owner=test_owner,
      num_slices=num_slices,
      cluster_name=cluster.name,
      docker_image=docker_image,
      namespace=cluster.namespace,
      mounts=mounts if use_gcluster else None,
  )
  job_metric_config = user_specified_job_metric_config
  if job_metric_config is None:
    job_metric_config = (
        metric_config.MetricConfig(
            tensorboard_summary=metric_config.SummaryConfig(
                file_location=base_output_directory,
                aggregation_strategy=metric_aggregation_strategy,
                use_regex_file_location=True,
            ),
        )
        if base_output_directory and metric_aggregation_strategy
        else None
    )

  if use_gcluster:
    runner_config = task.GclusterRunnerConfig(
        task_test_config=job_test_config,
        task_gcp_config=job_gcp_config,
        task_metric_config=job_metric_config,
        priority=priority,
        max_restart=max_restart,
        restart_on_exit_codes=restart_on_exit_codes,
        gcluster_version=gcluster_version,
        ramdisk_directory=ramdisk_directory,
        mtc_enabled=mtc_enabled,
        use_pathways=use_pathways,
        pathways_gcs_location=pathways_gcs_location,
        mounts=mounts,
        queue=cluster.queue,
    )
    return task.GclusterNameGenAndQuarantineTask(
        runner_config=runner_config,
        quarantine_task_group=quarantine_task_group,
        run_name_env=run_name_env,
        nested_run_name_in_tb_file_location=nested_run_name_in_tb_file_location,
    )

  runner_config = task.XpkRunnerConfig(
      task_test_config=job_test_config,
      task_gcp_config=job_gcp_config,
      task_metric_config=job_metric_config,
      priority=priority,
      max_restart=max_restart,
      restart_on_exit_codes=restart_on_exit_codes,
      xpk_branch=xpk_branch,
      ramdisk_directory=ramdisk_directory,
      mtc_enabled=mtc_enabled,
      use_pathways=use_pathways,
  )
  return task.XpkNameGenAndQuarantineTask(
      runner_config=runner_config,
      quarantine_task_group=quarantine_task_group,
      run_name_env=run_name_env,
      nested_run_name_in_tb_file_location=nested_run_name_in_tb_file_location,
  )


def get_gke_maxtext_nightly_config(
    time_out_in_min: int,
    test_name: str,
    docker_image: str,
    test_owner: str,
    cluster: GkeClusterConfig = GkeClusters.TPU_V4_8_MAXTEXT_CLUSTER,
    num_slices: int = 1,
    dataset_name: metric_config.DatasetOption = (
        metric_config.DatasetOption.XLML_DATASET
    ),
    dataset_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    composer_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    restart_on_exit_codes: Iterable[int] | None = None,
) -> task.XpkTask:
  job_gcp_config = gcp_config.GCPConfig(
      project_name=cluster.project,
      zone=cluster.zone,
      dataset_name=dataset_name,
      dataset_project=dataset_project,
      composer_project=composer_project,
  )

  current_time = datetime.datetime.now()
  current_date = current_time.strftime("%Y-%m-%d")
  current_datetime = current_time.strftime("%Y-%m-%d-%H-%M-%S")
  base_output_directory = (
      f"{gcs_bucket.BASE_OUTPUT_DIR}/maxtext/nightly/automated/{current_date}"
  )
  run_name = (
      f"{num_slices}slice-V{cluster.device_version.value}_{cluster.core_count}"
      f"-maxtext-nightly-{current_datetime}"
  )

  run_model_cmds = (
      "bash src/dependencies/scripts/preflight.sh PLATFORM=GKE",
      (
          "JAX_PLATFORM_NAME=TPU XLA_FLAGS='--xla_dump_to=/tmp/xla_dump/'"
          " ENABLE_PJRT_COMPATIBILITY=true"
          " python3 -m maxtext.trainers.pre_train.train"
          " src/maxtext/configs/base.yml"
          f" run_name={run_name} base_output_directory={base_output_directory}"
          " dataset_path=gs://max-datasets-rogue dataset_type=synthetic"
          " model_name=llama3.1-8b per_device_batch_size=12"
          " reuse_example_batch=1"
          " metrics_file='metrics.txt' steps=50 enable_checkpointing=false"
          " profiler=xplane upload_all_profiler_results=true"
          " skip_first_n_steps_for_profiler=10 profiler_steps=10"
          " gcs_metrics=true"
      ),
  )

  job_test_config = test_config.TpuGkeTest(
      test_config.Tpu(
          version=cluster.device_version,
          cores=cluster.core_count,
      ),
      test_name=test_name,
      run_model_cmds=run_model_cmds,
      set_up_cmds=None,
      timeout=datetime.timedelta(minutes=time_out_in_min),
      task_owner=test_owner,
      num_slices=num_slices,
      cluster_name=cluster.name,
      docker_image=docker_image,
  )

  runner_config = task.XpkRunnerConfig(
      task_test_config=job_test_config,
      task_gcp_config=job_gcp_config,
  )

  return task.XpkTask(
      runner_config=runner_config,
  )


@overload
def get_maxtext_end_to_end_gpu_gke_test_config(
    time_out_in_min: int,
    test_name: str,
    run_model_cmds: Iterable[str],
    cluster: GkeClusterConfig,
    test_owner: str,
    docker_image: str,
    num_slices: int = 1,
    restart_on_exit_codes: Iterable[int] | None = None,
    *,
    use_gcluster: Literal[False] = False,
    secret_env: dict[str, str] | None = None,
) -> task.XpkTask:
  pass


@overload
def get_maxtext_end_to_end_gpu_gke_test_config(
    time_out_in_min: int,
    test_name: str,
    run_model_cmds: Iterable[str],
    cluster: GkeClusterConfig,
    test_owner: str,
    docker_image: str,
    num_slices: int = 1,
    restart_on_exit_codes: Iterable[int] | None = None,
    *,
    use_gcluster: Literal[True],
    priority: str = "high",
    max_restart: int = 0,
    gcluster_version: str = gcluster.DEFAULT_GCLUSTER_VERSION,
    mounts: str | Iterable[str] | None = None,
    workload_provision_timeout: datetime.timedelta = (
        task.RunnerConfig.workload_provision_timeout
    ),
    gke_scheduler: str | None = gcluster.GPU_TOPOLOGY_AWARE_SCHEDULER,
    apply_with_kubectl: bool = False,
    secret_env: dict[str, str] | None = None,
) -> task.GclusterTask:
  pass


def get_maxtext_end_to_end_gpu_gke_test_config(
    time_out_in_min: int,
    test_name: str,
    run_model_cmds: Iterable[str],
    cluster: GkeClusterConfig,
    test_owner: str,
    docker_image: str,
    num_slices: int = 1,
    restart_on_exit_codes: Iterable[int] | None = None,
    *,
    use_gcluster: bool = False,
    priority: str = "high",
    max_restart: int = 0,
    gcluster_version: str = gcluster.DEFAULT_GCLUSTER_VERSION,
    mounts: str | Iterable[str] | None = None,
    workload_provision_timeout: datetime.timedelta = (
        task.RunnerConfig.workload_provision_timeout
    ),
    gke_scheduler: str | None = gcluster.GPU_TOPOLOGY_AWARE_SCHEDULER,
    apply_with_kubectl: bool = False,
    secret_env: dict[str, str] | None = None,
) -> task.GclusterTask | task.XpkTask:
  """Constructs a GPU GKE task for either Cluster Toolkit (gcluster) or XPK.

  For GPUs `num_slices` is the number of nodes: Cluster Toolkit submits it as
  `--num-nodes` and, for more than one node, sets up the JAX rendezvous.
  `gke_scheduler` and `apply_with_kubectl` apply to Cluster Toolkit only; see
  `gcluster.run_workload`.
  """
  job_gcp_config = gcp_config.GCPConfig(
      project_name=cluster.project,
      zone=cluster.zone,
      dataset_name=metric_config.DatasetOption.XLML_DATASET,
  )

  job_test_config = test_config.GpuXpkTest(
      test_config.Gpu(
          machine_type=None,
          image_family=None,
          count=None,
          accelerator_type=cluster.device_version.value,
          runtime_version=None,
      ),
      test_name=test_name,
      set_up_cmds=None,
      run_model_cmds=run_model_cmds,
      timeout=datetime.timedelta(minutes=time_out_in_min),
      task_owner=test_owner,
      cluster_name=cluster.name,
      docker_image=docker_image,
      num_slices=num_slices,
      namespace=cluster.namespace,
      mounts=mounts if use_gcluster else None,
      secret_env=secret_env or {},
  )

  if use_gcluster:
    runner_config = task.GclusterRunnerConfig(
        task_test_config=job_test_config,
        task_gcp_config=job_gcp_config,
        priority=priority,
        max_restart=max_restart,
        restart_on_exit_codes=restart_on_exit_codes,
        gcluster_version=gcluster_version,
        mounts=mounts,
        queue=cluster.queue,
        workload_provision_timeout=workload_provision_timeout,
        gke_scheduler=gke_scheduler,
        apply_with_kubectl=apply_with_kubectl,
    )
    return task.GclusterTask(
        runner_config=runner_config,
    )

  runner_config = task.XpkRunnerConfig(
      task_test_config=job_test_config,
      task_gcp_config=job_gcp_config,
  )

  return task.XpkTask(
      runner_config=runner_config,
  )


def get_gke_gpt3_6b_nightly_config(
    time_out_in_min: int,
    test_name: str,
    docker_image: str,
    test_owner: str,
    cluster: GkeClusterConfig = GkeClusters.TPU_V4_8_MAXTEXT_CLUSTER,
    num_slices: int = 1,
    dataset_name: metric_config.DatasetOption = (
        metric_config.DatasetOption.XLML_DATASET
    ),
    dataset_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    composer_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    restart_on_exit_codes: Iterable[int] | None = None,
) -> task.XpkTask:
  job_gcp_config = gcp_config.GCPConfig(
      project_name=cluster.project,
      zone=cluster.zone,
      dataset_name=dataset_name,
      dataset_project=dataset_project,
      composer_project=composer_project,
  )

  current_time = datetime.datetime.now()
  current_date = current_time.strftime("%Y-%m-%d")
  current_datetime = current_time.strftime("%Y-%m-%d-%H-%M-%S")
  base_output_directory = (
      f"{gcs_bucket.BASE_OUTPUT_DIR}/maxtext/nightly/automated/{current_date}"
  )
  run_name = (
      f"{num_slices}slice-V{cluster.device_version.value}_{cluster.core_count}"
      f"-gpt3-6b-nightly-{current_datetime}"
  )

  run_model_cmds = (
      "bash src/dependencies/scripts/preflight.sh PLATFORM=GKE",
      (
          "JAX_PLATFORM_NAME=TPU XLA_FLAGS='--xla_dump_to=/tmp/xla_dump/'"
          " ENABLE_PJRT_COMPATIBILITY=true"
          " python3 -m maxtext.trainers.pre_train.train"
          " src/maxtext/configs/base.yml"
          f" run_name={run_name} model_name=gpt3-6b"
          f" base_output_directory={base_output_directory}"
          " dataset_path=gs://max-datasets-rogue dataset_type=synthetic"
          " per_device_batch_size=12 reuse_example_batch=1"
          " global_parameter_scale=1 metrics_file='metrics.txt' steps=50"
          " enable_checkpointing=false profiler=xplane"
          " upload_all_profiler_results=true skip_first_n_steps_for_profiler=10"
          " profiler_steps=10 gcs_metrics=true"
      ),
  )

  job_test_config = test_config.TpuGkeTest(
      test_config.Tpu(
          version=cluster.device_version,
          cores=cluster.core_count,
      ),
      test_name=test_name,
      run_model_cmds=run_model_cmds,
      set_up_cmds=None,
      timeout=datetime.timedelta(minutes=time_out_in_min),
      task_owner=test_owner,
      num_slices=num_slices,
      cluster_name=cluster.name,
      docker_image=docker_image,
  )

  runner_config = task.XpkRunnerConfig(
      task_test_config=job_test_config,
      task_gcp_config=job_gcp_config,
  )

  return task.XpkTask(
      runner_config=runner_config,
  )


@overload
def get_maxtext_cpu_end_to_end_gke_config(
    time_out_in_min: int,
    test_name: str,
    docker_image: str,
    test_owner: str,
    run_model_cmds: Iterable[str],
    use_gcluster: Literal[False] = False,
    cluster: GkeClusterConfig = GkeClusters.CPU_N2_HIGHMEM_64_CLUSTER,
    machine_count: int = 1,
    num_slices: int = 1,
    dataset_name: metric_config.DatasetOption = (
        metric_config.DatasetOption.XLML_DATASET
    ),
    dataset_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    composer_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    base_output_directory: str = None,
    metric_aggregation_strategy: metric_config.AggregationStrategy = None,
    workload_provision_timeout: datetime.timedelta = (
        task.RunnerConfig.workload_provision_timeout
    ),
    secret_env: dict[str, str] | None = None,
) -> task.XpkTask:
  pass


@overload
def get_maxtext_cpu_end_to_end_gke_config(
    time_out_in_min: int,
    test_name: str,
    docker_image: str,
    test_owner: str,
    run_model_cmds: Iterable[str],
    use_gcluster: Literal[True],
    cluster: GkeClusterConfig = GkeClusters.CPU_N2_HIGHMEM_64_CLUSTER,
    machine_count: int = 1,
    num_slices: int = 1,
    dataset_name: metric_config.DatasetOption = (
        metric_config.DatasetOption.XLML_DATASET
    ),
    dataset_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    composer_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    base_output_directory: str = None,
    metric_aggregation_strategy: metric_config.AggregationStrategy = None,
    priority: str = "high",
    max_restart: int = 0,
    gcluster_version: str = gcluster.DEFAULT_GCLUSTER_VERSION,
    mounts: str | Iterable[str] | None = None,
    restart_on_exit_codes: Iterable[int] | None = None,
    workload_provision_timeout: datetime.timedelta = (
        task.RunnerConfig.workload_provision_timeout
    ),
    secret_env: dict[str, str] | None = None,
) -> task.GclusterTask:
  pass


def get_maxtext_cpu_end_to_end_gke_config(
    time_out_in_min: int,
    test_name: str,
    docker_image: str,
    test_owner: str,
    run_model_cmds: Iterable[str],
    use_gcluster: bool = False,
    cluster: GkeClusterConfig = GkeClusters.CPU_N2_HIGHMEM_64_CLUSTER,
    machine_count: int = 1,
    num_slices: int = 1,
    dataset_name: metric_config.DatasetOption = (
        metric_config.DatasetOption.XLML_DATASET
    ),
    dataset_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    composer_project: str = Project.CLOUD_ML_AUTO_SOLUTIONS.value,
    base_output_directory: str = None,
    metric_aggregation_strategy: metric_config.AggregationStrategy = None,
    priority: str = "high",
    max_restart: int = 0,
    gcluster_version: str = gcluster.DEFAULT_GCLUSTER_VERSION,
    mounts: str | Iterable[str] | None = None,
    restart_on_exit_codes: Iterable[int] | None = None,
    workload_provision_timeout: datetime.timedelta = (
        task.RunnerConfig.workload_provision_timeout
    ),
    secret_env: dict[str, str] | None = None,
) -> task.GclusterTask | task.XpkTask:
  """Constructs a CPU GKE task for either Cluster Toolkit (gcluster) or XPK."""
  if not use_gcluster and cluster.device_version in _GCLUSTER_ONLY_CPU_VERSIONS:
    raise ValueError(
        f"{cluster.name} ({cluster.device_version.value}) is gcluster-only;"
        " pass use_gcluster=True."
    )
  job_gcp_config = gcp_config.GCPConfig(
      project_name=cluster.project,
      zone=cluster.zone,
      dataset_name=dataset_name,
      dataset_project=dataset_project,
      composer_project=composer_project,
  )

  job_test_config = test_config.CpuGkeTest(
      test_config.Cpu(
          device_type=cluster.device_version,
          machine_count=machine_count,
      ),
      test_name=test_name,
      run_model_cmds=run_model_cmds,
      set_up_cmds=None,
      timeout=datetime.timedelta(minutes=time_out_in_min),
      task_owner=test_owner,
      num_slices=num_slices,
      cluster_name=cluster.name,
      docker_image=docker_image,
      namespace=cluster.namespace,
      mounts=mounts if use_gcluster else None,
      secret_env=secret_env or {},
  )

  job_metric_config = (
      metric_config.MetricConfig(
          tensorboard_summary=metric_config.SummaryConfig(
              file_location=base_output_directory,
              aggregation_strategy=metric_aggregation_strategy,
              use_regex_file_location=True,
          ),
      )
      if base_output_directory and metric_aggregation_strategy
      else None
  )

  if use_gcluster:
    runner_config = task.GclusterRunnerConfig(
        task_test_config=job_test_config,
        task_gcp_config=job_gcp_config,
        task_metric_config=job_metric_config,
        priority=priority,
        max_restart=max_restart,
        restart_on_exit_codes=restart_on_exit_codes,
        gcluster_version=gcluster_version,
        mounts=mounts,
        queue=cluster.queue,
        workload_provision_timeout=workload_provision_timeout,
    )
    return task.GclusterTask(
        runner_config=runner_config,
    )

  runner_config = task.XpkRunnerConfig(
      task_test_config=job_test_config,
      task_gcp_config=job_gcp_config,
      task_metric_config=job_metric_config,
      workload_provision_timeout=workload_provision_timeout,
  )

  return task.XpkTask(
      runner_config=runner_config,
  )
