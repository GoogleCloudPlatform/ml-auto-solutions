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

"""Unit tests for gcluster.py and shared GKE sensor helpers."""

import datetime
import unittest
from unittest import mock

from airflow.exceptions import AirflowFailException
from dags.common.vm_resource import GpuVersion
import kubernetes
import urllib3
from xlml.utils import gcluster, gke


class GclusterTest(unittest.TestCase):

  @mock.patch("xlml.utils.gcluster.SubprocessHook")
  def test_run_command_success(self, mock_hook_cls):
    """Executes command successfully when exit code is 0."""
    mock_hook = mock.MagicMock()
    mock_result = mock.MagicMock()
    mock_result.exit_code = 0
    mock_hook.run_command.return_value = mock_result
    mock_hook_cls.return_value = mock_hook

    gcluster._run_command(["echo", "hello"], {"VAR": "value"})
    mock_hook.run_command.assert_called_once_with(
        ["echo", "hello"], env={"VAR": "value"}
    )

  @mock.patch("xlml.utils.gcluster.SubprocessHook")
  def test_run_command_failure_raises_runtime_error(self, mock_hook_cls):
    """Raises RuntimeError when subprocess command exits non-zero."""
    mock_hook = mock.MagicMock()
    mock_result = mock.MagicMock()
    mock_result.exit_code = 1
    mock_hook.run_command.return_value = mock_result
    mock_hook_cls.return_value = mock_hook

    with self.assertRaises(RuntimeError):
      gcluster._run_command(["false"], {})

  @mock.patch("os.path.exists", return_value=True)
  @mock.patch("os.chmod")
  @mock.patch("os.makedirs")
  @mock.patch("xlml.utils.gcluster._run_command")
  def test_setup_gcluster(
      self, mock_run_cmd, mock_makedirs, mock_chmod, mock_exists
  ):
    """Downloads and unpacks gcluster bundle binary into tmpdir."""
    bin_path = gcluster._setup_gcluster("/tmp/test_dir", "v1.102.0", {})
    self.assertEqual(bin_path, "/tmp/test_dir/bin/gcluster")
    mock_makedirs.assert_called_once_with("/tmp/test_dir/bin", exist_ok=True)
    self.assertEqual(mock_run_cmd.call_count, 2)
    curl_call = mock_run_cmd.call_args_list[0][0][0]
    self.assertIn("curl", curl_call)
    self.assertIn(
        "https://github.com/GoogleCloudPlatform/cluster-toolkit/releases/"
        "download/v1.102.0/gcluster_bundle_linux_amd64.tgz",
        curl_call,
    )
    tar_call = mock_run_cmd.call_args_list[1][0][0]
    self.assertEqual(
        tar_call,
        [
            "tar",
            "-xzf",
            "/tmp/test_dir/gcluster_bundle.tgz",
            "-C",
            "/tmp/test_dir/bin",
        ],
    )
    mock_chmod.assert_called_once_with("/tmp/test_dir/bin/gcluster", 0o755)

  def test_get_credentials_command(self):
    """Constructs gcloud get-credentials command."""
    cmd = gcluster._get_credentials_command(
        cluster_name="test-cluster",
        location="us-central1-a",
        project_id="test-project",
    )
    self.assertEqual(
        cmd,
        [
            "gcloud",
            "container",
            "clusters",
            "get-credentials",
            "test-cluster",
            "--location=us-central1-a",
            "--project=test-project",
        ],
    )

  def test_set_namespace_command(self):
    """Constructs kubectl set-context command with namespace."""
    cmd = gcluster._set_namespace_command("automation-testing")
    self.assertEqual(
        cmd,
        [
            "kubectl",
            "config",
            "set-context",
            "--current",
            "--namespace=automation-testing",
        ],
    )

  def test_is_valid_gpu_version(self):
    """Validates GPU accelerator types against supported models."""
    self.assertTrue(gcluster.is_valid_gpu_version(GpuVersion.H100.value))
    self.assertTrue(gcluster.is_valid_gpu_version(GpuVersion.H100_MEGA.value))
    self.assertTrue(
        gcluster.is_valid_gpu_version(GpuVersion.XPK_H100_MEGA.value)
    )
    self.assertTrue(gcluster.is_valid_gpu_version(GpuVersion.L4.value))
    self.assertFalse(gcluster.is_valid_gpu_version("v4-8"))
    self.assertFalse(gcluster.is_valid_gpu_version("v5e-16"))

  @mock.patch("uuid.uuid4")
  def test_generate_workload_id_deterministic(self, mock_uuid):
    """Generates sanitized, lowercase, RFC 1123-compliant workload IDs."""
    fake_uuid = mock.MagicMock()
    fake_uuid.hex = "abcdef123456"
    mock_uuid.return_value = fake_uuid

    res = gcluster.generate_workload_id.function("MaxText-TPU-Pre-Train-1")
    self.assertEqual(res, "maxtext-tpu-pre-tra-abcde")
    self.assertLessEqual(len(res), 28)

    res = gcluster.generate_workload_id.function("test@#$_bench!*")
    self.assertEqual(res, "test-bench-abcde")

    res_empty = gcluster.generate_workload_id.function("")
    self.assertEqual(res_empty, "job-abcde")

    res_symbols = gcluster.generate_workload_id.function("!@#$%^&*")
    self.assertEqual(res_symbols, "job-abcde")

  @mock.patch("uuid.uuid4")
  def test_generate_workload_id_trailing_hyphen_truncation(self, mock_uuid):
    """Removes trailing hyphens produced at the 19-char truncation boundary."""
    fake_uuid = mock.MagicMock()
    fake_uuid.hex = "1234567890ab"
    mock_uuid.return_value = fake_uuid

    res = gcluster.generate_workload_id.function("my-long-test-names-extra")
    self.assertEqual(res, "my-long-test-names-12345")
    self.assertFalse(res.startswith("my-long-test-names--"))

  def test_get_workload_id_prefix(self):
    """Returns the sanitized 19-char prefix shared with generate_workload_id."""
    self.assertEqual(
        gcluster.get_workload_id_prefix("max-reg-res-gcs-resume-training"),
        "max-reg-res-gcs-res",
    )
    self.assertEqual(
        gcluster.get_workload_id_prefix("max-reg-res-gcs-node"),
        "max-reg-res-gcs-nod",
    )
    self.assertEqual(
        gcluster.get_workload_id_prefix("max-res-gcs"), "max-res-gcs"
    )
    self.assertEqual(
        gcluster.get_workload_id_prefix("my-long-test-names-extra"),
        "my-long-test-names",
    )
    self.assertEqual(
        gcluster.get_workload_id_prefix("MaxText TPU"), "maxtext-tpu"
    )
    self.assertEqual(gcluster.get_workload_id_prefix(""), "job")

  @mock.patch("uuid.uuid4")
  def test_generate_workload_id_starts_with_prefix(self, mock_uuid):
    """Generated workload IDs start with get_workload_id_prefix output."""
    fake_uuid = mock.MagicMock()
    fake_uuid.hex = "abcdef123456"
    mock_uuid.return_value = fake_uuid

    benchmark_id = "max-reg-res-gcs-resume-training-re-2xv5p-128"
    workload_id = gcluster.generate_workload_id.function(benchmark_id)
    self.assertEqual(
        workload_id, f"{gcluster.get_workload_id_prefix(benchmark_id)}-abcde"
    )

  @mock.patch("tempfile.TemporaryDirectory")
  @mock.patch("xlml.utils.composer.log_metadata_for_xlml_dashboard")
  @mock.patch("xlml.utils.gcluster.SubprocessHook")
  def test_run_workload_tpu(self, mock_hook_cls, mock_log_meta, mock_tempdir):
    """Executes 'gcluster job submit' command with TPU slice parameters."""
    mock_tempdir.return_value.__enter__.return_value = "/tmp/mock_gcluster_dir"
    mock_hook = mock.MagicMock()
    mock_result = mock.MagicMock()
    mock_result.exit_code = 0
    mock_hook.run_command.return_value = mock_result
    mock_hook_cls.return_value = mock_hook

    gcluster.run_workload.function(
        task_id="run_workload",
        cluster_project="test-project",
        zone="us-central1-a",
        cluster_name="test-cluster",
        benchmark_id="test-bench",
        workload_id="test-workload-12345",
        gcs_path="gs://test-bucket/output",
        docker_image="us-docker.pkg.dev/img:latest",
        accelerator_type="v4-8",
        run_cmds="bash run.sh",
        num_slices=1,
        priority="very-high",
        namespace="automation-testing",
        mounts=["/dev/shm;/dev/shm;rw", "/local/path;/container/path;ro"],
    )

    mock_log_meta.assert_called_once()
    self.assertEqual(mock_hook.run_command.call_count, 5)
    submit_cmd = mock_hook.run_command.call_args_list[4][0][0]
    kwargs = mock_hook.run_command.call_args_list[4][1]

    self.assertIn("job", submit_cmd)
    self.assertIn("submit", submit_cmd)
    self.assertIn("--cluster=test-cluster", submit_cmd)
    self.assertIn("--location=us-central1-a", submit_cmd)
    self.assertIn("--project=test-project", submit_cmd)
    self.assertIn("--name=test-workload-12345", submit_cmd)
    self.assertIn("--command=bash run.sh", submit_cmd)
    self.assertIn("--compute-type=v4-8", submit_cmd)
    self.assertIn("--image=us-docker.pkg.dev/img:latest", submit_cmd)
    self.assertIn("--num-slices=1", submit_cmd)
    self.assertNotIn("--num-nodes=1", submit_cmd)
    self.assertIn("--priority=very-high", submit_cmd)
    self.assertIn("--env=GCS_OUTPUT=gs://test-bucket/output", submit_cmd)
    self.assertIn("--skip-prereqs", submit_cmd)
    self.assertIn("--queue=default", submit_cmd)
    self.assertIn("--gke-namespace=automation-testing", submit_cmd)
    self.assertIn("--mount=/dev/shm;/dev/shm;rw", submit_cmd)
    self.assertIn("--mount=/local/path;/container/path;ro", submit_cmd)
    self.assertEqual(
        kwargs["env"]["KUBECONFIG"],
        "/tmp/mock_gcluster_dir/gcluster_kube.conf",
    )

  @mock.patch("tempfile.TemporaryDirectory")
  @mock.patch("xlml.utils.composer.log_metadata_for_xlml_dashboard")
  @mock.patch("xlml.utils.gcluster.SubprocessHook")
  def test_run_workload_v6e_machine_type(
      self, mock_hook_cls, mock_log_meta, mock_tempdir
  ):
    """Requests ct6e-standard-4t with a topology for multi-host v6e slices."""
    del mock_log_meta
    mock_tempdir.return_value.__enter__.return_value = "/tmp/mock_gcluster_dir"
    mock_hook = mock.MagicMock()
    mock_result = mock.MagicMock()
    mock_result.exit_code = 0
    mock_hook.run_command.return_value = mock_result
    mock_hook_cls.return_value = mock_hook

    for accelerator_type, expected in (
        ("v6e-32", ["--compute-type=ct6e-standard-4t", "--topology=4x8"]),
        ("v6e-64", ["--compute-type=ct6e-standard-4t", "--topology=8x8"]),
        ("v6e-4", ["--compute-type=v6e-4"]),
    ):
      with self.subTest(accelerator_type=accelerator_type):
        mock_hook.run_command.reset_mock()
        gcluster.run_workload.function(
            task_id="run_workload",
            cluster_project="test-project",
            zone="southamerica-west1",
            cluster_name="test-cluster",
            benchmark_id="test-bench",
            workload_id="test-workload-12345",
            gcs_path="gs://test-bucket/output",
            docker_image="us-docker.pkg.dev/img:latest",
            accelerator_type=accelerator_type,
            run_cmds="bash run.sh",
        )
        submit_cmd = mock_hook.run_command.call_args_list[4][0][0]
        compute_and_topology = [
            arg
            for arg in submit_cmd
            if arg.startswith(("--compute-type=", "--topology="))
        ]
        self.assertEqual(compute_and_topology, expected)

  @mock.patch("xlml.utils.composer.log_metadata_for_xlml_dashboard")
  @mock.patch("xlml.utils.gcluster.SubprocessHook")
  def test_run_workload_gpu_and_mtc_and_restarts(
      self, mock_hook_cls, mock_log_meta
  ):
    """Formats GPU parameters, MTC ramdisk flags, and restart policy."""
    mock_hook = mock.MagicMock()
    mock_result = mock.MagicMock()
    mock_result.exit_code = 0
    mock_hook.run_command.return_value = mock_result
    mock_hook_cls.return_value = mock_hook

    gcluster.run_workload.function(
        task_id="run_workload",
        cluster_project="test-project",
        zone="us-central1-a",
        cluster_name="test-cluster",
        benchmark_id="test-bench",
        workload_id="test-workload-12345",
        gcs_path="gs://test-bucket/output",
        docker_image="us-docker.pkg.dev/img:latest",
        accelerator_type=GpuVersion.XPK_H100_MEGA.value,
        run_cmds="python3 -c \"print('hello')\"",
        num_slices=2,
        ramdisk_directory="/dev/shm/ramdisk",
        mtc_enabled=True,
        max_restart=5,
        mounts="/dev/shm;/dev/shm;rw",
    )

    mock_log_meta.assert_called_once()
    submit_cmd = mock_hook.run_command.call_args_list[4][0][0]
    self.assertIn("--num-nodes=2", submit_cmd)
    self.assertNotIn("--num-slices=2", submit_cmd)
    self.assertIn("--gke-mtc-ramdisk-dir=/dev/shm/ramdisk", submit_cmd)
    self.assertIn("--gke-mtc-enabled", submit_cmd)
    self.assertIn("--restarts=5", submit_cmd)
    self.assertIn("--gke-scheduler=gke.io/topology-aware-auto", submit_cmd)
    self.assertIn("--mount=/dev/shm;/dev/shm;rw", submit_cmd)

  @mock.patch("xlml.utils.composer.log_metadata_for_xlml_dashboard")
  @mock.patch("xlml.utils.gcluster.SubprocessHook")
  def test_run_workload_multi_node_gpu_rendezvous(
      self, mock_hook_cls, mock_log_meta
  ):
    """Supplies the JAX rendezvous variables to multi-node GPU workloads."""
    del mock_log_meta
    mock_hook = mock.MagicMock()
    mock_result = mock.MagicMock()
    mock_result.exit_code = 0
    mock_hook.run_command.return_value = mock_result
    mock_hook_cls.return_value = mock_hook

    gcluster.run_workload.function(
        task_id="run_workload",
        cluster_project="test-project",
        zone="us-east5",
        cluster_name="test-cluster",
        benchmark_id="test-bench",
        workload_id="test-workload-12345",
        gcs_path="gs://test-bucket/output",
        docker_image="us-docker.pkg.dev/img:latest",
        accelerator_type=GpuVersion.H100_MEGA.value,
        run_cmds="bash run.sh",
        num_slices=2,
    )

    submit_cmd = mock_hook.run_command.call_args_list[4][0][0]
    self.assertIn("--compute-type=nvidia-h100-mega-80gb", submit_cmd)
    self.assertIn("--num-nodes=2", submit_cmd)
    self.assertIn(
        "--command=export NODE_RANK=${JOB_COMPLETION_INDEX}; bash run.sh",
        submit_cmd,
    )
    self.assertIn(
        "--env=JAX_COORDINATOR_IP="
        "test-workload-12345-main-job-0-0.test-workload-12345",
        submit_cmd,
    )
    self.assertIn("--env=JAX_COORDINATOR_PORT=6002", submit_cmd)
    self.assertIn("--env=NNODES=2", submit_cmd)

  @mock.patch("xlml.utils.composer.log_metadata_for_xlml_dashboard")
  @mock.patch("xlml.utils.gcluster.SubprocessHook")
  def test_run_workload_no_rendezvous_for_single_node_or_tpu(
      self, mock_hook_cls, mock_log_meta
  ):
    """Leaves single-node GPU and multi-slice TPU workloads unchanged."""
    del mock_log_meta
    mock_hook = mock.MagicMock()
    mock_result = mock.MagicMock()
    mock_result.exit_code = 0
    mock_hook.run_command.return_value = mock_result
    mock_hook_cls.return_value = mock_hook

    for accelerator_type, num_slices in (
        (GpuVersion.H100_MEGA.value, 1),
        ("v6e-4", 2),
    ):
      with self.subTest(accelerator_type=accelerator_type):
        mock_hook.run_command.reset_mock()
        gcluster.run_workload.function(
            task_id="run_workload",
            cluster_project="test-project",
            zone="us-east5",
            cluster_name="test-cluster",
            benchmark_id="test-bench",
            workload_id="test-workload-12345",
            gcs_path="gs://test-bucket/output",
            docker_image="us-docker.pkg.dev/img:latest",
            accelerator_type=accelerator_type,
            run_cmds="bash run.sh",
            num_slices=num_slices,
        )
        submit_cmd = mock_hook.run_command.call_args_list[4][0][0]
        self.assertIn("--command=bash run.sh", submit_cmd)
        for arg in submit_cmd:
          self.assertFalse(arg.startswith("--env=JAX_COORDINATOR_IP="))
          self.assertFalse(arg.startswith("--env=NNODES="))

  @mock.patch("xlml.utils.composer.log_metadata_for_xlml_dashboard")
  @mock.patch("xlml.utils.gcluster.SubprocessHook")
  def test_run_workload_gpu_without_scheduler(
      self, mock_hook_cls, mock_log_meta
  ):
    """Omits --gke-scheduler for GPU workloads when gke_scheduler is None."""
    del mock_log_meta
    mock_hook = mock.MagicMock()
    mock_result = mock.MagicMock()
    mock_result.exit_code = 0
    mock_hook.run_command.return_value = mock_result
    mock_hook_cls.return_value = mock_hook

    gcluster.run_workload.function(
        task_id="run_workload",
        cluster_project="test-project",
        zone="us-east5",
        cluster_name="test-cluster",
        benchmark_id="test-bench",
        workload_id="test-workload-12345",
        gcs_path="gs://test-bucket/output",
        docker_image="us-docker.pkg.dev/img:latest",
        accelerator_type=GpuVersion.H100_MEGA.value,
        run_cmds="bash run.sh",
        num_slices=2,
        gke_scheduler=None,
    )

    submit_cmd = mock_hook.run_command.call_args_list[4][0][0]
    self.assertIn("--num-nodes=2", submit_cmd)
    for arg in submit_cmd:
      self.assertFalse(arg.startswith("--gke-scheduler"))

  @mock.patch("tempfile.TemporaryDirectory")
  @mock.patch("xlml.utils.composer.log_metadata_for_xlml_dashboard")
  @mock.patch("xlml.utils.gcluster.SubprocessHook")
  def test_run_workload_apply_with_kubectl(
      self, mock_hook_cls, mock_log_meta, mock_tempdir
  ):
    """Renders the JobSet with a gcluster dry run and applies it with kubectl."""
    del mock_log_meta
    mock_tempdir.return_value.__enter__.return_value = "/tmp/mock_gcluster_dir"
    mock_hook = mock.MagicMock()
    mock_result = mock.MagicMock()
    mock_result.exit_code = 0
    mock_hook.run_command.return_value = mock_result
    mock_hook_cls.return_value = mock_hook

    gcluster.run_workload.function(
        task_id="run_workload",
        cluster_project="test-project",
        zone="us-east5",
        cluster_name="test-cluster",
        benchmark_id="test-bench",
        workload_id="test-workload-12345",
        gcs_path="gs://test-bucket/output",
        docker_image="us-docker.pkg.dev/img:latest",
        accelerator_type=GpuVersion.H100_MEGA.value,
        run_cmds="bash run.sh",
        num_slices=2,
        namespace="default",
        apply_with_kubectl=True,
    )

    manifest = "/tmp/mock_gcluster_dir/test-workload-12345.yaml"
    self.assertEqual(mock_hook.run_command.call_count, 6)
    submit_cmd = mock_hook.run_command.call_args_list[4][0][0]
    self.assertIn("submit", submit_cmd)
    self.assertIn(f"--dry-run-out={manifest}", submit_cmd)
    self.assertEqual(
        mock_hook.run_command.call_args_list[5][0][0],
        ["kubectl", "apply", "--namespace=default", "-f", manifest],
    )

  @mock.patch("xlml.utils.composer.log_metadata_for_xlml_dashboard")
  @mock.patch("xlml.utils.gcluster.SubprocessHook")
  def test_run_workload_pathways_and_tensorboard(
      self, mock_hook_cls, mock_log_meta
  ):
    """Formats Pathways and Vertex TensorBoard CLI flags."""
    mock_hook = mock.MagicMock()
    mock_result = mock.MagicMock()
    mock_result.exit_code = 0
    mock_hook.run_command.return_value = mock_result
    mock_hook_cls.return_value = mock_hook

    gcluster.run_workload.function(
        task_id="run_workload",
        cluster_project="test-project",
        zone="us-central1-a",
        cluster_name="test-cluster",
        benchmark_id="test-bench",
        workload_id="test-workload-12345",
        gcs_path="gs://test-bucket/output",
        docker_image="us-docker.pkg.dev/img:latest",
        accelerator_type="v4-8",
        run_cmds="bash run.sh",
        use_pathways=True,
        use_vertex_tensorboard=True,
    )

    mock_log_meta.assert_called_once()
    submit_cmd = mock_hook.run_command.call_args_list[4][0][0]
    self.assertIn("--pathways", submit_cmd)
    self.assertIn(
        "--pathways-gcs-location=gs://test-bucket/output/pathways", submit_cmd
    )
    self.assertNotIn("--use-pathways", submit_cmd)
    self.assertIn("--use-vertex-tensorboard", submit_cmd)

  @mock.patch("xlml.utils.composer.log_metadata_for_xlml_dashboard")
  @mock.patch("xlml.utils.gcluster.SubprocessHook")
  def test_run_workload_custom_pathways_gcs_location(
      self, mock_hook_cls, mock_log_meta
  ):
    """Passes user-specified custom pathways GCS location."""
    mock_hook = mock.MagicMock()
    mock_result = mock.MagicMock()
    mock_result.exit_code = 0
    mock_hook.run_command.return_value = mock_result
    mock_hook_cls.return_value = mock_hook

    gcluster.run_workload.function(
        task_id="run_workload",
        cluster_project="test-project",
        zone="us-central1-a",
        cluster_name="test-cluster",
        benchmark_id="test-bench",
        workload_id="test-workload-12345",
        gcs_path="gs://test-bucket/output",
        docker_image="us-docker.pkg.dev/img:latest",
        accelerator_type="v4-8",
        run_cmds="bash run.sh",
        use_pathways=True,
        pathways_gcs_location="gs://custom-bucket/scratch",
    )

    mock_log_meta.assert_called_once()
    submit_cmd = mock_hook.run_command.call_args_list[4][0][0]
    self.assertIn("--pathways", submit_cmd)
    self.assertIn(
        "--pathways-gcs-location=gs://custom-bucket/scratch", submit_cmd
    )

  @mock.patch("xlml.utils.composer.log_metadata_for_xlml_dashboard")
  @mock.patch("xlml.utils.gcluster.SubprocessHook")
  def test_run_workload_omits_optional_arguments(
      self, mock_hook_cls, mock_log_meta
  ):
    """Omits --queue and --mount when not specified."""
    mock_hook = mock.MagicMock()
    mock_result = mock.MagicMock()
    mock_result.exit_code = 0
    mock_hook.run_command.return_value = mock_result
    mock_hook_cls.return_value = mock_hook

    gcluster.run_workload.function(
        task_id="run_workload",
        cluster_project="test-project",
        zone="us-central1-a",
        cluster_name="test-cluster",
        benchmark_id="test-bench",
        workload_id="test-workload-12345",
        gcs_path="gs://test-bucket/output",
        docker_image="us-docker.pkg.dev/img:latest",
        accelerator_type="v4-8",
        run_cmds="bash run.sh",
        queue="",
        namespace="default",
        mounts=None,
    )
    mock_log_meta.assert_called_once()
    submit_cmd = mock_hook.run_command.call_args_list[4][0][0]
    self.assertNotIn("--queue", submit_cmd)
    self.assertNotIn("--gke-namespace", submit_cmd)
    for arg in submit_cmd:
      self.assertFalse(arg.startswith("--mount"))

  @mock.patch("xlml.utils.gcluster.SubprocessHook")
  def test_run_workload_failure_raises_runtime_error(self, mock_hook_cls):
    """Raises RuntimeError when gcluster job submit command exits non-zero."""
    mock_hook = mock.MagicMock()
    mock_result = mock.MagicMock()
    mock_result.exit_code = 1
    mock_hook.run_command.return_value = mock_result
    mock_hook_cls.return_value = mock_hook

    with self.assertRaises(RuntimeError):
      gcluster.run_workload.function(
          task_id="run_workload",
          cluster_project="test-project",
          zone="us-central1-a",
          cluster_name="test-cluster",
          benchmark_id="test-bench",
          workload_id="test-workload-12345",
          gcs_path="gs://test-bucket/output",
          docker_image="us-docker.pkg.dev/img:latest",
          accelerator_type="v4-8",
          run_cmds="bash run.sh",
      )

  @mock.patch("xlml.utils.gcluster.SubprocessHook")
  def test_clean_up_workload_success(self, mock_hook_cls):
    """Issues 'gcluster job cancel' with cluster and namespace flags."""
    mock_hook = mock.MagicMock()
    mock_result = mock.MagicMock()
    mock_result.exit_code = 0
    mock_hook.run_command.return_value = mock_result
    mock_hook_cls.return_value = mock_hook

    gcluster.clean_up_workload.function(
        workload_id="test-workload",
        project_id="test-project",
        zone="us-central1-a",
        cluster_name="test-cluster",
        gcluster_version="v1.102.0",
        namespace="automation-testing",
    )

    self.assertEqual(mock_hook.run_command.call_count, 5)
    cancel_cmd = mock_hook.run_command.call_args_list[4][0][0]
    self.assertIn("job", cancel_cmd)
    self.assertIn("cancel", cancel_cmd)
    self.assertIn("test-workload", cancel_cmd)
    self.assertIn("--cluster=test-cluster", cancel_cmd)
    self.assertIn("--location=us-central1-a", cancel_cmd)
    self.assertIn("--project=test-project", cancel_cmd)
    self.assertIn("--skip-prereqs", cancel_cmd)
    self.assertIn("--gke-namespace=automation-testing", cancel_cmd)

  @mock.patch("xlml.utils.gcluster.SubprocessHook")
  def test_clean_up_workload_failure_raises_runtime_error(self, mock_hook_cls):
    """Raises RuntimeError when gcluster job cancel exits non-zero."""
    mock_hook = mock.MagicMock()
    mock_result = mock.MagicMock()
    mock_result.exit_code = 1
    mock_hook.run_command.return_value = mock_result
    mock_hook_cls.return_value = mock_hook

    with self.assertRaises(RuntimeError):
      gcluster.clean_up_workload.function(
          workload_id="test-workload",
          project_id="test-project",
          zone="us-central1-a",
          cluster_name="test-cluster",
      )

  # The tests below use the private workload classes of `gke`.
  # pylint: disable=protected-access

  # The selector of the Jobs of the current attempt of the JobSet of `_jobset`.
  _JOBS_SELECTOR = (
      "jobset.sigs.k8s.io/jobset-name=test-workload,"
      "jobset.sigs.k8s.io/restart-attempt={restarts}"
  )

  @staticmethod
  def _jobset(replicated_jobs, conditions=(), restarts=0):
    """Returns a JobSet with the given replicated jobs.

    Each replicated job is a `(name, replicas, ready, succeeded)` tuple.
    """
    return {
        "metadata": {
            "name": "test-workload",
            "namespace": "default",
            "uid": "test-workload-uid",
        },
        "spec": {
            "replicatedJobs": [
                {"name": name, "replicas": replicas}
                for name, replicas, _, _ in replicated_jobs
            ]
        },
        "status": {
            "conditions": list(conditions),
            "restarts": restarts,
            "replicatedJobsStatus": [
                {"name": name, "ready": ready, "succeeded": succeeded}
                for name, _, ready, succeeded in replicated_jobs
            ],
        },
    }

  @staticmethod
  def _job(
      name,
      parallelism=1,
      ready=0,
      succeeded=0,
      conditions=(),
      deletion_timestamp=None,
      owner_uid="test-workload-uid",
      controller=True,
  ):
    """Returns a Job with the given pod counts and True conditions.

    It is controlled by the JobSet of `_jobset`, unless `owner_uid` is another
    UID or `controller` is False.
    """
    return kubernetes.client.V1Job(
        metadata=kubernetes.client.V1ObjectMeta(
            name=name,
            namespace="default",
            uid=f"{name}-uid",
            deletion_timestamp=deletion_timestamp,
            owner_references=[
                kubernetes.client.V1OwnerReference(
                    api_version="jobset.x-k8s.io/v1alpha2",
                    kind="JobSet",
                    name="test-workload",
                    uid=owner_uid,
                    controller=controller,
                )
            ],
        ),
        spec=kubernetes.client.V1JobSpec(
            parallelism=parallelism,
            completions=parallelism,
            selector=kubernetes.client.V1LabelSelector(
                match_labels={
                    "controller-uid": f"{name}-uid",
                    "batch.kubernetes.io/controller-uid": f"{name}-uid",
                }
            ),
            template=kubernetes.client.V1PodTemplateSpec(),
        ),
        status=kubernetes.client.V1JobStatus(
            ready=ready,
            succeeded=succeeded,
            conditions=[
                kubernetes.client.V1JobCondition(type=c, status="True")
                for c in conditions
            ],
        ),
    )

  @staticmethod
  def _pods_selector(*jobs):
    """Returns the selector of the pods of the given Jobs of `_job`."""
    uids = ",".join(job.metadata.uid for job in jobs)
    return f"batch.kubernetes.io/controller-uid in ({uids})"

  @staticmethod
  def _pod(name, phase="Running", conditions=()):
    """Returns a pod, which is Ready if it is Running."""
    if phase == "Running":
      conditions = [
          *conditions,
          kubernetes.client.V1PodCondition(type="Ready", status="True"),
      ]
    return kubernetes.client.V1Pod(
        metadata=kubernetes.client.V1ObjectMeta(name=name, namespace="default"),
        spec=kubernetes.client.V1PodSpec(
            containers=[kubernetes.client.V1Container(name="main")]
        ),
        status=kubernetes.client.V1PodStatus(
            phase=phase, conditions=list(conditions)
        ),
    )

  @classmethod
  def _unscheduled_pod(cls, name):
    """Returns a Pending pod that waits for nodes."""
    return cls._pod(
        name,
        phase="Pending",
        conditions=[
            kubernetes.client.V1PodCondition(
                type="PodScheduled",
                status="False",
                reason="Unschedulable",
                message="0/4 nodes are available: 4 Insufficient "
                "google.com/tpu.",
            )
        ],
    )

  def _cluster(self, jobset=None, jobs=(), job=None):
    """Patches the Kubernetes API so the cluster holds the given objects.

    Args:
      jobset: The JobSet the cluster returns, if any.
      jobs: The `(job, pods)` pairs of the Jobs of the current attempt of the
        JobSet, which the cluster lists by the labels of that attempt.
      job: The `(job, pods)` pair of the Job the cluster returns by name.

    Returns:
      The mocked core, custom objects and batch API clients.
    """
    core_api = mock.MagicMock()
    custom_api = mock.MagicMock()
    batch_api = mock.MagicMock()
    not_found = kubernetes.client.exceptions.ApiException(status=404)
    pods_by_selector = {}
    if jobset is None:
      custom_api.get_namespaced_custom_object.side_effect = not_found
    else:
      custom_api.get_namespaced_custom_object.return_value = jobset
      batch_api.list_namespaced_job.return_value = kubernetes.client.V1JobList(
          items=[j for j, _ in jobs]
      )
      if jobs:
        pods_by_selector[self._pods_selector(*(j for j, _ in jobs))] = [
            pod for j, pods in jobs for pod in self._owned(j, pods)
        ]
    if job is None:
      batch_api.read_namespaced_job.side_effect = not_found
    else:
      batch_api.read_namespaced_job.return_value = job[0]
      pods_by_selector[self._pods_selector(job[0])] = self._owned(*job)
    core_api.list_namespaced_pod.side_effect = (
        lambda namespace, label_selector: kubernetes.client.V1PodList(
            items=pods_by_selector.get(label_selector, [])
        )
    )
    for target, client in (
        ("xlml.utils.gke.get_core_api_client", core_api),
        ("kubernetes.client.CustomObjectsApi", custom_api),
        ("kubernetes.client.BatchV1Api", batch_api),
    ):
      patcher = mock.patch(target, return_value=client)
      patcher.start()
      self.addCleanup(patcher.stop)
    return core_api, custom_api, batch_api

  @staticmethod
  def _owned(job, pods):
    """Labels the pods as those of the Job, and returns them."""
    for pod in pods:
      pod.metadata.labels = {
          "batch.kubernetes.io/controller-uid": job.metadata.uid
      }
    return list(pods)

  def _printed_pods(self):
    """Patches `_Pod.print_logs` and returns the names of the printed pods."""
    patcher = mock.patch.object(gke._Pod, "print_logs", autospec=True)
    mock_print_logs = patcher.start()
    self.addCleanup(patcher.stop)
    return lambda: [c.args[0].name for c in mock_print_logs.call_args_list]

  @staticmethod
  def _poke(sensor, workload_kind=gke.WorkloadKind.JOBSET, use_pathways=False):
    """Pokes the sensor once for the test workload.

    `use_pathways` only applies to `wait_for_workload_completion`, as
    `wait_for_workload_start` waits for every Job of the workload.
    """
    kwargs = {}
    if sensor is gke.wait_for_workload_completion:
      kwargs["use_pathways"] = use_pathways
    return sensor.function(
        workload_id="test-workload",
        project_id="test-project",
        region="us-central1",
        cluster_name="test-cluster",
        workload_kind=workload_kind,
        **kwargs,
    )

  def test_wait_for_workload_start_all_jobs_ready(self):
    """Returns True once all Jobs of the JobSet are ready."""
    job_0, job_1 = self._job("job-0", ready=1), self._job("job-1", ready=1)
    core_api, custom_api, batch_api = self._cluster(
        jobset=self._jobset([("main-job", 2, 2, 0)]),
        jobs=[
            (job_0, [self._pod("test-workload-main-job-0-0")]),
            (job_1, [self._pod("test-workload-main-job-1-0")]),
        ],
    )

    self.assertTrue(self._poke(gke.wait_for_workload_start))
    custom_api.get_namespaced_custom_object.assert_called_once_with(
        group="jobset.x-k8s.io",
        version="v1alpha2",
        namespace="default",
        plural="jobsets",
        name="test-workload",
    )
    # The workload is read top-down in three calls: the JobSet, the Jobs of
    # its current attempt, then the pods of those Jobs.
    batch_api.list_namespaced_job.assert_called_once_with(
        namespace="default",
        label_selector=self._JOBS_SELECTOR.format(restarts=0),
    )
    core_api.list_namespaced_pod.assert_called_once_with(
        namespace="default", label_selector=self._pods_selector(job_0, job_1)
    )
    batch_api.read_namespaced_job.assert_not_called()

  def test_wait_for_workload_start_some_jobs_ready(self):
    """Returns False while only some Jobs of the JobSet are ready."""
    self._cluster(
        jobset=self._jobset([("main-job", 2, 1, 0)]),
        jobs=[
            (self._job("job-0", ready=1), [self._pod("p-0")]),
            (self._job("job-1"), [self._pod("p-1", phase="Pending")]),
        ],
    )

    self.assertFalse(self._poke(gke.wait_for_workload_start))

  def test_wait_for_workload_start_succeeded_jobs_count_as_started(self):
    """Returns True when the Jobs that are not ready have already succeeded."""
    self._cluster(jobset=self._jobset([("main-job", 2, 1, 1)]))

    self.assertTrue(self._poke(gke.wait_for_workload_start))

  def test_wait_for_workload_start_no_jobset(self):
    """Returns False without listing more when the JobSet does not exist yet."""
    core_api, _, batch_api = self._cluster()

    self.assertFalse(self._poke(gke.wait_for_workload_start))
    batch_api.list_namespaced_job.assert_not_called()
    core_api.list_namespaced_pod.assert_not_called()

  def test_wait_for_workload_start_restarting_jobset(self):
    """Waits for the current attempt of a JobSet that restarted.

    The JobSet recreates its Jobs, e.g. after JAX's distributed initialization
    timed out on the pods of one slice while the other slice was not scheduled.
    Only the Jobs of the new attempt are listed, and they are not ready yet.
    """
    printed_pods = self._printed_pods()
    _, _, batch_api = self._cluster(
        jobset=self._jobset([("main-job", 2, 0, 0)], restarts=1),
        jobs=[(self._job("job-0"), [self._pod("p-0", phase="Pending")])],
    )

    self.assertFalse(self._poke(gke.wait_for_workload_start))
    batch_api.list_namespaced_job.assert_called_once_with(
        namespace="default",
        label_selector=self._JOBS_SELECTOR.format(restarts=1),
    )
    self.assertEqual(printed_pods(), [])

  def test_wait_for_workload_start_failed_pod_before_restart(self):
    """Returns False when a pod failed but the JobSet has not: it restarts."""
    printed_pods = self._printed_pods()
    self._cluster(
        jobset=self._jobset([("main-job", 2, 1, 0)]),
        jobs=[
            (self._job("job-0"), [self._pod("p-0", phase="Failed")]),
            (self._job("job-1", ready=1), [self._pod("p-1")]),
        ],
    )

    self.assertFalse(self._poke(gke.wait_for_workload_start))
    self.assertEqual(printed_pods(), [])

  def test_wait_for_workload_start_failed_jobset(self):
    """Fails once the JobSet has failed, printing the logs of Failed pods."""
    printed_pods = self._printed_pods()
    _, _, batch_api = self._cluster(
        jobset=self._jobset(
            [("main-job", 2, 1, 0)],
            conditions=[{"type": "Failed", "status": "True"}],
            restarts=3,
        ),
        jobs=[
            (self._job("job-0"), [self._pod("p-0", phase="Failed")]),
            (self._job("job-1", ready=1), [self._pod("p-1")]),
        ],
    )

    with self.assertRaises(AirflowFailException):
      self._poke(gke.wait_for_workload_start)
    batch_api.list_namespaced_job.assert_called_once_with(
        namespace="default",
        label_selector=self._JOBS_SELECTOR.format(restarts=3),
    )
    self.assertEqual(printed_pods(), ["p-0"])

  def test_wait_for_workload_start_pathways_workers_pending(self):
    """Returns False for Pathways while the head runs but workers are Pending.

    E.g. while the cluster adds the TPU nodes of the workers. Why the pods of
    the workers are not scheduled is logged.
    """
    self._cluster(
        jobset=self._jobset([("pathways-head", 1, 1, 0), ("worker", 2, 0, 0)]),
        jobs=[
            (self._job("head-0", ready=1), [self._pod("head-0-0")]),
            (self._job("worker-0"), [self._unscheduled_pod("worker-0-0")]),
            (self._job("worker-1"), [self._unscheduled_pod("worker-1-0")]),
        ],
    )

    with self.assertLogs(level="WARNING") as logs:
      self.assertFalse(self._poke(gke.wait_for_workload_start))
    self.assertIn("Insufficient google.com/tpu", "\n".join(logs.output))

  def test_wait_for_workload_start_pathways_all_ready(self):
    """Returns True for Pathways once both the head and workers are ready."""
    self._cluster(
        jobset=self._jobset([("pathways-head", 1, 1, 0), ("worker", 2, 2, 0)])
    )

    self.assertTrue(self._poke(gke.wait_for_workload_start))

  def test_wait_for_workload_start_pathways_head_not_ready(self):
    """Returns False for Pathways while the head is not ready."""
    self._cluster(
        jobset=self._jobset([("pathways-head", 1, 0, 0), ("worker", 2, 2, 0)])
    )

    self.assertFalse(self._poke(gke.wait_for_workload_start))

  def test_wait_for_workload_start_pathways_completed_before_poke(self):
    """Returns True when the JobSet completed before the sensor saw it ready.

    Once the head succeeds, the JobSet controller deletes the Jobs of the
    workers, so they are no longer ready.
    """
    self._cluster(
        jobset=self._jobset(
            [("pathways-head", 1, 0, 1), ("worker", 2, 0, 0)],
            conditions=[{"type": "Completed", "status": "True"}],
        )
    )

    self.assertTrue(self._poke(gke.wait_for_workload_start))

  def test_wait_for_workload_start_judges_without_pods_on_list_error(self):
    """Judges the JobSet even when its pods, only logged, cannot be listed."""
    core_api, _, _ = self._cluster(
        jobset=self._jobset([("main-job", 1, 1, 0)]),
        jobs=[(self._job("job-0", ready=1), [self._pod("p-0")])],
    )
    core_api.list_namespaced_pod.side_effect = (
        kubernetes.client.exceptions.ApiException(status=500)
    )

    with self.assertLogs(level="WARNING") as logs:
      self.assertTrue(self._poke(gke.wait_for_workload_start))
    self.assertIn("Could not list the pods", "\n".join(logs.output))

  def test_wait_for_workload_start_judges_without_jobs_on_list_error(self):
    """Judges the JobSet even when its Jobs, only logged, cannot be listed."""
    core_api, _, batch_api = self._cluster(
        jobset=self._jobset([("main-job", 2, 2, 0)])
    )
    batch_api.list_namespaced_job.side_effect = (
        kubernetes.client.exceptions.ApiException(status=500)
    )

    with self.assertLogs(level="WARNING") as logs:
      self.assertTrue(self._poke(gke.wait_for_workload_start))
    self.assertIn("Could not list the Jobs", "\n".join(logs.output))
    core_api.list_namespaced_pod.assert_not_called()

  def test_wait_for_workload_start_job_all_ready(self):
    """Returns True once all pods of the Job are ready."""
    job = self._job("test-workload", parallelism=2, ready=2)
    core_api, _, batch_api = self._cluster(
        job=(job, [self._pod("test-workload-0"), self._pod("test-workload-1")])
    )

    self.assertTrue(
        self._poke(
            gke.wait_for_workload_start, workload_kind=gke.WorkloadKind.JOB
        )
    )
    batch_api.read_namespaced_job.assert_called_once_with(
        name="test-workload", namespace="default"
    )
    core_api.list_namespaced_pod.assert_called_once_with(
        namespace="default", label_selector=self._pods_selector(job)
    )

  def test_wait_for_workload_start_job_some_ready(self):
    """Returns False while only some pods of the Job are ready."""
    self._cluster(
        job=(
            self._job("test-workload", parallelism=2, ready=1),
            [self._pod("p-0"), self._pod("p-1", phase="Pending")],
        )
    )

    self.assertFalse(
        self._poke(
            gke.wait_for_workload_start, workload_kind=gke.WorkloadKind.JOB
        )
    )

  def test_wait_for_workload_start_no_job(self):
    """Returns False without listing pods when the Job does not exist yet."""
    core_api, _, _ = self._cluster()

    self.assertFalse(
        self._poke(
            gke.wait_for_workload_start, workload_kind=gke.WorkloadKind.JOB
        )
    )
    core_api.list_namespaced_pod.assert_not_called()

  def test_wait_for_workload_start_job_being_deleted(self):
    """Returns False when the Job is being deleted, as it is not active."""
    self._cluster(
        job=(
            self._job(
                "test-workload",
                ready=1,
                deletion_timestamp=datetime.datetime(2026, 1, 1),
            ),
            [],
        )
    )

    self.assertFalse(
        self._poke(
            gke.wait_for_workload_start, workload_kind=gke.WorkloadKind.JOB
        )
    )

  def test_wait_for_workload_start_failed_pod_of_retrying_job(self):
    """Returns False when a pod failed but its Job has not, as it retries."""
    printed_pods = self._printed_pods()
    self._cluster(
        job=(
            self._job("test-workload"),
            [self._pod("p-0", phase="Failed"), self._pod("p-1", "Pending")],
        )
    )

    self.assertFalse(
        self._poke(
            gke.wait_for_workload_start, workload_kind=gke.WorkloadKind.JOB
        )
    )
    self.assertEqual(printed_pods(), [])

  def test_wait_for_workload_start_failed_job(self):
    """Fails once the Job has failed, printing the logs of its Failed pods."""
    printed_pods = self._printed_pods()
    self._cluster(
        job=(
            self._job("test-workload", conditions=["Failed"]),
            [self._pod("p-0", phase="Failed")],
        )
    )

    with self.assertRaises(AirflowFailException):
      self._poke(
          gke.wait_for_workload_start, workload_kind=gke.WorkloadKind.JOB
      )
    self.assertEqual(printed_pods(), ["p-0"])

  def test_wait_for_workload_completion_succeeded(self):
    """Returns True once the JobSet completed, printing the logs of its pods."""
    printed_pods = self._printed_pods()
    self._cluster(
        jobset=self._jobset(
            [("main-job", 1, 0, 1)],
            conditions=[{"type": "Completed", "status": "True"}],
        ),
        jobs=[(
            self._job("job-0", succeeded=1, conditions=["Complete"]),
            [self._pod("p-0", phase="Succeeded")],
        )],
    )

    self.assertTrue(self._poke(gke.wait_for_workload_completion))
    self.assertEqual(printed_pods(), ["p-0"])

  def test_wait_for_workload_completion_still_running(self):
    """Returns False while the Jobs of the JobSet are running."""
    self._cluster(
        jobset=self._jobset([("main-job", 1, 1, 0)]),
        jobs=[(self._job("job-0", ready=1), [self._pod("p-0")])],
    )

    self.assertFalse(self._poke(gke.wait_for_workload_completion))

  def test_wait_for_workload_completion_restarting_jobset(self):
    """Waits through a restart, e.g. after a node-interruption test."""
    printed_pods = self._printed_pods()
    _, _, batch_api = self._cluster(
        jobset=self._jobset([("main-job", 2, 0, 0)], restarts=2),
        jobs=[(self._job("job-0"), [self._pod("p-0", phase="Pending")])],
    )

    self.assertFalse(self._poke(gke.wait_for_workload_completion))
    batch_api.list_namespaced_job.assert_called_once_with(
        namespace="default",
        label_selector=self._JOBS_SELECTOR.format(restarts=2),
    )
    self.assertEqual(printed_pods(), [])

  def test_wait_for_workload_completion_pathways_head_succeeded(self):
    """Returns True for Pathways once the head succeeded, before the workers."""
    printed_pods = self._printed_pods()
    self._cluster(
        jobset=self._jobset([("pathways-head", 1, 0, 1), ("worker", 2, 2, 0)]),
        jobs=[
            (
                self._job("head-0", succeeded=1, conditions=["Complete"]),
                [self._pod("head-0-0", phase="Succeeded")],
            ),
            (self._job("worker-0", ready=1), [self._pod("worker-0-0")]),
        ],
    )

    self.assertTrue(
        self._poke(gke.wait_for_workload_completion, use_pathways=True)
    )
    self.assertEqual(printed_pods(), ["head-0-0"])

  def test_wait_for_workload_completion_pathways_head_running(self):
    """Returns False for Pathways while the head is running."""
    self._cluster(
        jobset=self._jobset([("pathways-head", 1, 1, 0), ("worker", 2, 2, 0)])
    )

    self.assertFalse(
        self._poke(gke.wait_for_workload_completion, use_pathways=True)
    )

  def test_wait_for_workload_completion_failed(self):
    """Fails once the JobSet has failed, printing the logs of Failed pods."""
    printed_pods = self._printed_pods()
    self._cluster(
        jobset=self._jobset(
            [("main-job", 2, 0, 1)],
            conditions=[{"type": "Failed", "status": "True"}],
        ),
        jobs=[
            (self._job("job-0"), [self._pod("p-0", phase="Failed")]),
            (
                self._job("job-1", succeeded=1),
                [self._pod("p-1", phase="Succeeded")],
            ),
        ],
    )

    with self.assertRaises(AirflowFailException):
      self._poke(gke.wait_for_workload_completion)
    self.assertEqual(printed_pods(), ["p-0"])

  def test_wait_for_workload_completion_condition_false(self):
    """Ignores conditions whose status is not True."""
    self._cluster(
        jobset=self._jobset(
            [("main-job", 1, 1, 0)],
            conditions=[
                {"type": "Completed", "status": "False"},
                {"type": "Failed", "status": "False"},
            ],
        )
    )

    self.assertFalse(self._poke(gke.wait_for_workload_completion))

  def test_wait_for_workload_completion_no_pods_jobset_completed(self):
    """Returns True once the JobSet completed, even if its Jobs are gone."""
    self._cluster(
        jobset=self._jobset(
            [("main-job", 1, 0, 1)],
            conditions=[{"type": "Completed", "status": "True"}],
        )
    )

    self.assertTrue(self._poke(gke.wait_for_workload_completion))

  def test_wait_for_workload_completion_no_jobset(self):
    """Returns False when the JobSet does not exist."""
    self._cluster()

    self.assertFalse(self._poke(gke.wait_for_workload_completion))

  def test_wait_for_workload_completion_job_complete(self):
    """Returns True once the Job has the Complete condition."""
    printed_pods = self._printed_pods()
    self._cluster(
        job=(
            self._job("test-workload", succeeded=1, conditions=["Complete"]),
            [self._pod("p-0", phase="Succeeded")],
        )
    )

    self.assertTrue(
        self._poke(
            gke.wait_for_workload_completion,
            workload_kind=gke.WorkloadKind.JOB,
        )
    )
    self.assertEqual(printed_pods(), ["p-0"])

  def test_wait_for_workload_completion_job_failed(self):
    """Fails once the Job has the Failed condition."""
    printed_pods = self._printed_pods()
    self._cluster(
        job=(
            self._job("test-workload", conditions=["Failed"]),
            [self._pod("p-0", phase="Failed")],
        )
    )

    with self.assertRaises(AirflowFailException):
      self._poke(
          gke.wait_for_workload_completion,
          workload_kind=gke.WorkloadKind.JOB,
      )
    self.assertEqual(printed_pods(), ["p-0"])

  def test_wait_for_workload_completion_retried_pod_of_job(self):
    """Returns False while the Job retries a Failed pod."""
    self._cluster(
        job=(
            self._job("test-workload", ready=1),
            [self._pod("p-0", phase="Failed"), self._pod("p-1")],
        )
    )

    self.assertFalse(
        self._poke(
            gke.wait_for_workload_completion,
            workload_kind=gke.WorkloadKind.JOB,
        )
    )

  @mock.patch("xlml.utils.gke.get_authenticated_client")
  @mock.patch("kubernetes.client.CoreV1Api")
  def test_gke_get_core_api_client(self, mock_core_cls, mock_get_auth_client):
    """Initializes the core API client with an authenticated client."""
    mock_auth_client = mock.MagicMock()
    mock_get_auth_client.return_value = mock_auth_client

    core_api = gke.get_core_api_client("test-proj", "us-central1", "cluster-1")
    mock_get_auth_client.assert_called_once_with(
        "test-proj", "us-central1", "cluster-1"
    )
    mock_core_cls.assert_called_once_with(mock_auth_client)
    self.assertEqual(core_api, mock_core_cls.return_value)

  def _jobset_status(self, jobset, use_pathways=False):
    return gke._JobSetWorkload(gke._JobSet(jobset, []), use_pathways).status

  def test_gke_jobset_status(self):
    """Has started, finished and failed per its Jobs and conditions."""
    self.assertEqual(
        self._jobset_status(self._jobset([("main-job", 2, 1, 1)])),
        gke._WorkloadStatus(started=True, finished=False, failed=False),
    )
    completed = self._jobset(
        [("main-job", 2, 0, 0)],
        conditions=[{"type": "Completed", "status": "True"}],
    )
    self.assertEqual(
        self._jobset_status(completed),
        gke._WorkloadStatus(started=True, finished=True, failed=False),
    )
    failed = self._jobset(
        [("main-job", 2, 0, 0)],
        conditions=[{"type": "Failed", "status": "True"}],
    )
    self.assertTrue(self._jobset_status(failed).failed)

  def test_gke_jobset_status_pathways_finishes_with_head(self):
    """Finishes with the Pathways head alone, whatever its workers."""
    jobset = self._jobset([("pathways-head", 1, 0, 1), ("worker", 2, 2, 0)])
    self.assertEqual(
        self._jobset_status(jobset, use_pathways=True),
        gke._WorkloadStatus(started=True, finished=True, failed=False),
    )
    self.assertEqual(
        self._jobset_status(jobset, use_pathways=False),
        gke._WorkloadStatus(started=True, finished=False, failed=False),
    )

  def test_gke_jobset_status_pathways_starts_with_workers(self):
    """Starts once the Pathways workers are ready too, not only the head."""
    head_only = self._jobset([("pathways-head", 1, 1, 0), ("worker", 2, 1, 0)])
    self.assertFalse(self._jobset_status(head_only, use_pathways=True).started)
    all_ready = self._jobset([("pathways-head", 1, 1, 0), ("worker", 2, 2, 0)])
    self.assertTrue(self._jobset_status(all_ready, use_pathways=True).started)

  def test_gke_jobset_status_pathways_without_head(self):
    """Never finishes for Pathways without a head, unless Completed."""
    jobset = self._jobset([("main-job", 1, 0, 1)])
    self.assertFalse(self._jobset_status(jobset, use_pathways=True).finished)

  def test_gke_jobset_status_no_status(self):
    """Has not started while the JobSet has no status yet."""
    jobset = self._jobset([("main-job", 1, 0, 0)])
    del jobset["status"]
    self.assertEqual(
        self._jobset_status(jobset),
        gke._WorkloadStatus(started=False, finished=False, failed=False),
    )

  def test_gke_workload_read_jobs_of_first_attempt(self):
    """Reads the Jobs of the first attempt of a JobSet without a status yet."""
    jobset = self._jobset([("main-job", 1, 0, 0)])
    del jobset["status"]
    _, _, batch_api = self._cluster(jobset=jobset)

    gke._Workload.read(
        gke.get_core_api_client(),
        "test-workload",
        workload_kind=gke.WorkloadKind.JOBSET,
        use_pathways=False,
    )

    batch_api.list_namespaced_job.assert_called_once_with(
        namespace="default",
        label_selector=self._JOBS_SELECTOR.format(restarts=0),
    )

  def test_gke_workload_read_without_jobs(self):
    """Lists no pods when the JobSet has no Jobs in its current attempt."""
    core_api, _, _ = self._cluster(jobset=self._jobset([("main-job", 1, 0, 0)]))

    workload = gke._Workload.read(
        core_api,
        "test-workload",
        workload_kind=gke.WorkloadKind.JOBSET,
        use_pathways=False,
    )

    self.assertEqual(workload.jobs, [])
    core_api.list_namespaced_pod.assert_not_called()

  def test_gke_workload_read_leaves_out_jobs_of_earlier_jobset(self):
    """Leaves out the Jobs of an earlier JobSet of the same name.

    E.g. those of a JobSet that was deleted and created again, which the
    garbage collector has not deleted yet. Only the owner references of the
    Jobs tell the JobSets apart, as JobSet v0.8 does not label the Jobs with
    the UID of their JobSet.
    """
    own_job = self._job("job-0", ready=1)
    core_api, _, _ = self._cluster(
        jobset=self._jobset([("main-job", 1, 1, 0)]),
        jobs=[
            (own_job, []),
            (self._job("earlier-job-0", owner_uid="earlier-uid"), []),
        ],
    )

    workload = gke._Workload.read(
        core_api,
        "test-workload",
        workload_kind=gke.WorkloadKind.JOBSET,
        use_pathways=False,
    )

    self.assertEqual([job.name for job in workload.jobs], ["job-0"])
    core_api.list_namespaced_pod.assert_called_once_with(
        namespace="default", label_selector=self._pods_selector(own_job)
    )

  def test_gke_workload_read_leaves_out_jobs_it_does_not_control(self):
    """Leaves out a Job that the JobSet owns without being its controller."""
    core_api, _, _ = self._cluster(
        jobset=self._jobset([("main-job", 1, 1, 0)]),
        jobs=[
            (self._job("job-0", ready=1), []),
            (self._job("other-job-0", controller=False), []),
        ],
    )

    workload = gke._Workload.read(
        core_api, "test-workload", workload_kind=gke.WorkloadKind.JOBSET
    )

    self.assertEqual([job.name for job in workload.jobs], ["job-0"])

  def test_gke_workload_read_leaves_out_jobs_being_deleted(self):
    """Leaves out a Job of the current attempt that is being deleted.

    E.g. the Job of a Pathways worker, which the JobSet deletes once it has
    completed with its Pathways head.
    """
    head = self._job("head-0", succeeded=1, conditions=["Complete"])
    worker = self._job(
        "worker-0", deletion_timestamp=datetime.datetime(2026, 1, 1)
    )
    core_api, _, _ = self._cluster(
        jobset=self._jobset(
            [("pathways-head", 1, 0, 1), ("worker", 1, 0, 0)],
            conditions=[{"type": "Completed", "status": "True"}],
        ),
        jobs=[(head, []), (worker, [])],
    )

    workload = gke._Workload.read(
        core_api, "test-workload", workload_kind=gke.WorkloadKind.JOBSET
    )

    self.assertEqual([job.name for job in workload.jobs], ["head-0"])
    core_api.list_namespaced_pod.assert_called_once_with(
        namespace="default", label_selector=self._pods_selector(head)
    )

  def test_gke_workload_read_gives_pods_to_their_jobs(self):
    """Gives each Job the pods it runs, including a Job without pods."""
    self._cluster(
        jobset=self._jobset([("main-job", 3, 0, 0)]),
        jobs=[
            (self._job("job-2"), []),
            (self._job("job-1"), [self._pod("p-1")]),
            (self._job("job-0"), [self._pod("p-0"), self._pod("p-2")]),
        ],
    )

    workload = gke._Workload.read(
        gke.get_core_api_client(),
        "test-workload",
        workload_kind=gke.WorkloadKind.JOBSET,
        use_pathways=False,
    )

    self.assertEqual(
        [(job.name, [pod.name for pod in job.pods]) for job in workload.jobs],
        [("job-0", ["p-0", "p-2"]), ("job-1", ["p-1"]), ("job-2", [])],
    )

  def test_gke_job_status(self):
    """Has started, finished and failed per its pod counts and conditions."""

    def status(job):
      return gke._JobWorkload(gke._Job(job, [])).status

    self.assertEqual(
        status(self._job("j", parallelism=2, ready=1, succeeded=1)),
        gke._WorkloadStatus(started=True, finished=False, failed=False),
    )
    self.assertEqual(
        status(self._job("j", parallelism=2, ready=1)),
        gke._WorkloadStatus(started=False, finished=False, failed=False),
    )
    self.assertEqual(
        status(self._job("j", succeeded=1, conditions=["Complete"])),
        gke._WorkloadStatus(started=True, finished=True, failed=False),
    )
    self.assertTrue(status(self._job("j", conditions=["Failed"])).failed)
    # A Job that runs no pods, e.g. with parallelism 0, has not started.
    self.assertFalse(status(self._job("j", parallelism=0)).started)

  def test_gke_workload_hierarchy(self):
    """Exposes the JobSet, its active Jobs and their pods."""
    self._cluster(
        jobset=self._jobset([("main-job", 2, 2, 0)]),
        jobs=[
            (self._job("job-0", ready=1), [self._pod("p-0")]),
            (self._job("job-1", ready=1), [self._pod("p-1"), self._pod("p-2")]),
        ],
    )

    workload = gke._Workload.read(
        gke.get_core_api_client(),
        "test-workload",
        workload_kind=gke.WorkloadKind.JOBSET,
        use_pathways=False,
    )

    self.assertIsInstance(workload, gke._JobSetWorkload)
    self.assertEqual(workload.jobset.name, "test-workload")
    self.assertEqual([job.name for job in workload.jobs], ["job-0", "job-1"])
    self.assertEqual(
        [pod.name for pod in workload.jobset.jobs[1].pods], ["p-1", "p-2"]
    )
    self.assertEqual([pod.name for pod in workload.pods], ["p-0", "p-1", "p-2"])

  def test_gke_workload_of_job(self):
    """Has no JobSet and only its Job for a Job workload."""
    self._cluster(job=(self._job("test-workload", ready=1), [self._pod("p")]))

    workload = gke._Workload.read(
        gke.get_core_api_client(),
        "test-workload",
        workload_kind=gke.WorkloadKind.JOB,
        use_pathways=False,
    )

    self.assertIsInstance(workload, gke._JobWorkload)
    self.assertEqual(workload.job.name, "test-workload")
    self.assertEqual([job.name for job in workload.jobs], ["test-workload"])
    self.assertEqual([pod.name for pod in workload.pods], ["p"])

  def test_gke_workload_unsupported_kind(self):
    """Raises ValueError for a kind of workload it cannot read."""
    with self.assertRaises(ValueError):
      gke._Workload.read(
          mock.MagicMock(),
          "test-workload",
          workload_kind="Deployment",
          use_pathways=False,
      )

  def test_gke_list_workload_pods(self):
    """Lists the pods of the active Jobs of the workload."""
    pod = self._pod("p-0")
    self._cluster(
        jobset=self._jobset([("main-job", 1, 1, 0)]),
        jobs=[(self._job("job-0", ready=1), [pod])],
    )

    pods = gke.list_workload_pods(
        gke.get_core_api_client(),
        "test-workload",
        workload_kind=gke.WorkloadKind.JOBSET,
    )

    self.assertEqual(pods.items, [pod])

  def test_gke_list_workload_pods_returns_empty_without_workload(self):
    """Returns no pods when the workload does not exist."""
    self._cluster()

    pods = gke.list_workload_pods(
        gke.get_core_api_client(),
        "test-workload",
        workload_kind=gke.WorkloadKind.JOBSET,
    )

    self.assertEqual(pods.items, [])

  def test_gke_list_workload_pods_raises_on_job_list_error(self):
    """Raises an error listing the Jobs, rather than returning no pods.

    Unlike the sensors, its callers act on the pods, e.g. delete the node of
    one of them.
    """
    core_api, _, batch_api = self._cluster(
        jobset=self._jobset([("main-job", 1, 1, 0)]),
        jobs=[(self._job("job-0", ready=1), [self._pod("p-0")])],
    )
    batch_api.list_namespaced_job.side_effect = (
        kubernetes.client.exceptions.ApiException(status=500)
    )

    with self.assertRaises(kubernetes.client.exceptions.ApiException):
      gke.list_workload_pods(
          core_api, "test-workload", workload_kind=gke.WorkloadKind.JOBSET
      )

  def test_gke_list_workload_pods_raises_on_pod_list_error(self):
    """Raises an error listing the pods, rather than returning no pods."""
    core_api, _, _ = self._cluster(
        jobset=self._jobset([("main-job", 1, 1, 0)]),
        jobs=[(self._job("job-0", ready=1), [self._pod("p-0")])],
    )
    core_api.list_namespaced_pod.side_effect = (
        kubernetes.client.exceptions.ApiException(status=500)
    )

    with self.assertRaises(kubernetes.client.exceptions.ApiException):
      gke.list_workload_pods(
          core_api, "test-workload", workload_kind=gke.WorkloadKind.JOBSET
      )

  def test_gke_pod_log_status(self):
    """Logs why the pod is not scheduled and the state of its containers."""
    pod = self._unscheduled_pod("p-0")
    pod.status.container_statuses = [
        kubernetes.client.V1ContainerStatus(
            name="main",
            image="image",
            image_id="",
            ready=False,
            restart_count=1,
            state=kubernetes.client.V1ContainerState(
                waiting=kubernetes.client.V1ContainerStateWaiting(
                    reason="CrashLoopBackOff", message="back-off"
                )
            ),
        )
    ]

    with self.assertLogs(level="INFO") as logs:
      gke._Pod(pod).log_status()

    output = "\n".join(logs.output)
    self.assertIn("Pod p-0: Pending", output)
    self.assertIn("Insufficient google.com/tpu", output)
    self.assertIn("CrashLoopBackOff", output)

  def test_gke_pod_print_logs_all_containers(self):
    """Streams and decodes logs of every container of the pod."""
    mock_core_api = mock.MagicMock()
    responses = []
    for _ in range(2):
      response = mock.MagicMock()
      response.__iter__.return_value = iter([b"line 1\n", b"line 2\n"])
      responses.append(response)
    mock_core_api.read_namespaced_pod_log.side_effect = responses
    pod = self._pod("test-workload-0")
    pod.metadata.namespace = "test-ns"
    pod.spec.containers = [
        kubernetes.client.V1Container(name="main"),
        kubernetes.client.V1Container(name="sidecar"),
    ]

    with self.assertLogs(level="INFO") as logs:
      gke._Pod(pod).print_logs(mock_core_api)

    self.assertEqual(mock_core_api.read_namespaced_pod_log.call_count, 2)
    for container in ("main", "sidecar"):
      mock_core_api.read_namespaced_pod_log.assert_any_call(
          name="test-workload-0",
          namespace="test-ns",
          container=container,
          _preload_content=False,
      )
    for response in responses:
      response.release_conn.assert_called_once()
    self.assertIn("line 1", "\n".join(logs.output))

  def test_gke_pod_print_logs_without_container_spec(self):
    """Warns and skips when the pod has no container spec."""
    mock_core_api = mock.MagicMock()
    pod = self._pod("test-workload-0")
    pod.spec = None

    with self.assertLogs(level="WARNING"):
      gke._Pod(pod).print_logs(mock_core_api)
    mock_core_api.read_namespaced_pod_log.assert_not_called()

  def test_gke_pod_print_logs_api_exception(self):
    """Logs a warning instead of raising when the logs cannot be read."""
    mock_core_api = mock.MagicMock()
    mock_core_api.read_namespaced_pod_log.side_effect = (
        kubernetes.client.exceptions.ApiException(status=500)
    )

    with self.assertLogs(level="WARNING") as logs:
      gke._Pod(self._pod("test-workload-0")).print_logs(mock_core_api)

    self.assertIn("Could not retrieve logs", "\n".join(logs.output))

  def test_gke_pod_print_logs_interrupted_stream(self):
    """Logs a warning and releases the connection when the stream breaks."""
    mock_core_api = mock.MagicMock()
    mock_response = mock.MagicMock()
    mock_response.__iter__.side_effect = urllib3.exceptions.ProtocolError(
        "broken"
    )
    mock_core_api.read_namespaced_pod_log.return_value = mock_response

    with self.assertLogs(level="WARNING") as logs:
      gke._Pod(self._pod("test-workload-0")).print_logs(mock_core_api)

    self.assertIn("was interrupted", "\n".join(logs.output))
    mock_response.release_conn.assert_called_once()

  # pylint: enable=protected-access

  def test_gke_extract_numbers_xpk_and_gcluster_pod_names(self):
    """Parses slice and pod index from both XPK and gcluster pod names."""
    self.assertEqual(
        gke.extract_numbers("test-workload-slice-job-1-12-abcde"), (1, 12)
    )
    self.assertEqual(
        gke.extract_numbers("max-res-gcs-emc-2xv-d05e4-main-job-0-0-m7tgv"),
        (0, 0),
    )
    self.assertEqual(
        gke.extract_numbers("max-res-gcs-emc-2xv-d05e4-main-job-1-15-x7k2p"),
        (1, 15),
    )
    self.assertEqual(gke.extract_numbers("unrelated-pod-name"), (0, 0))

  @staticmethod
  def _mock_pod(name, node, phase="Running"):
    pod = mock.MagicMock()
    pod.metadata.name = name
    pod.spec.node_name = node
    pod.status.phase = phase
    return pod

  @mock.patch("xlml.utils.gke.list_workload_pods")
  @mock.patch("xlml.utils.gke.get_core_api_client")
  def test_gke_find_target_pod_node_gcluster_pod_names(
      self, mock_get_client, mock_list_pods
  ):
    """Finds first/last node for gcluster-style `main-job` pod names."""
    prefix = "max-res-gcs-emc-2xv-d05e4-main-job"
    mock_pod_list = mock.MagicMock()
    mock_pod_list.items = [
        self._mock_pod(f"{prefix}-1-3-aaaaa", "node-1-3"),
        self._mock_pod(f"{prefix}-0-0-bbbbb", "node-0-0"),
        self._mock_pod(f"{prefix}-1-15-ccccc", "node-1-15"),
        self._mock_pod(f"{prefix}-0-7-ddddd", "node-0-7", phase="Pending"),
    ]
    mock_list_pods.return_value = mock_pod_list
    mock_core_api = mock.MagicMock()
    mock_core_api.read_node.return_value.metadata.labels = {
        "topology.kubernetes.io/zone": "europe-west4-b"
    }
    mock_get_client.return_value = mock_core_api

    first = gke._find_target_pod_node(
        "test-project", "europe-west4", "test-cluster", "test-workload"
    )
    self.assertEqual(first["pod"], f"{prefix}-0-0-bbbbb")
    self.assertEqual(first["node"], "node-0-0")
    self.assertEqual(first["zone"], "europe-west4-b")

    last = gke._find_target_pod_node(
        "test-project",
        "europe-west4",
        "test-cluster",
        "test-workload",
        last_node=True,
    )
    self.assertEqual(last["pod"], f"{prefix}-1-15-ccccc")
    self.assertEqual(last["node"], "node-1-15")

  @mock.patch("xlml.utils.gke.list_workload_pods")
  @mock.patch("xlml.utils.gke.get_core_api_client")
  def test_gke_find_target_pod_node_xpk_pod_names(
      self, mock_get_client, mock_list_pods
  ):
    """Still finds nodes for XPK-style `slice-job` pod names."""
    mock_pod_list = mock.MagicMock()
    mock_pod_list.items = [
        self._mock_pod("test-workload-slice-job-0-1-aaaaa", "node-0-1"),
        self._mock_pod("test-workload-slice-job-0-0-bbbbb", "node-0-0"),
    ]
    mock_list_pods.return_value = mock_pod_list
    mock_core_api = mock.MagicMock()
    mock_core_api.read_node.return_value.metadata.labels = {
        "topology.kubernetes.io/zone": "us-central2-b"
    }
    mock_get_client.return_value = mock_core_api

    result = gke._find_target_pod_node(
        "test-project", "us-central2", "test-cluster", "test-workload"
    )
    self.assertEqual(result["pod"], "test-workload-slice-job-0-0-bbbbb")
    self.assertEqual(result["node"], "node-0-0")

  @mock.patch("xlml.utils.gke.list_workload_pods")
  @mock.patch("xlml.utils.gke.get_core_api_client")
  def test_gke_find_target_pod_node_no_running_pods(
      self, mock_get_client, mock_list_pods
  ):
    """Fails when no Running pod matches the workload pod-name pattern."""
    mock_pod_list = mock.MagicMock()
    mock_pod_list.items = [
        self._mock_pod("w-main-job-0-0-aaaaa", "node-0-0", phase="Pending"),
        self._mock_pod("w-sidecar-0", "node-0-1"),
    ]
    mock_list_pods.return_value = mock_pod_list
    mock_get_client.return_value = mock.MagicMock()

    with self.assertRaises(AirflowFailException):
      gke._find_target_pod_node(
          "test-project", "europe-west4", "test-cluster", "w"
      )

  def test_gke_is_zone(self):
    self.assertTrue(gke.is_zone("europe-west4-b"))
    self.assertTrue(gke.is_zone("us-central1-a"))
    self.assertFalse(gke.is_zone("europe-west4"))
    self.assertFalse(gke.is_zone("us-central1"))
    self.assertFalse(gke.is_zone(""))

  @mock.patch("xlml.utils.gke.list_workload_pods")
  @mock.patch("xlml.utils.gke.get_core_api_client")
  def test_gke_find_target_pod_node_falls_back_to_zonal_location(
      self, mock_get_client, mock_list_pods
  ):
    """Uses the cluster location as the zone only when it is a zone."""
    mock_pod_list = mock.MagicMock()
    mock_pod_list.items = [self._mock_pod("w-main-job-0-0-aaaaa", "node-0-0")]
    mock_list_pods.return_value = mock_pod_list
    mock_core_api = mock.MagicMock()
    mock_core_api.read_node.return_value.metadata.labels = {}
    mock_get_client.return_value = mock_core_api

    info = gke._find_target_pod_node(
        "test-project",
        "europe-west4",
        "test-cluster",
        "w",
        cluster_location="europe-west4-b",
    )
    self.assertEqual(info["zone"], "europe-west4-b")

    with self.assertRaisesRegex(AirflowFailException, "is not a zone"):
      gke._find_target_pod_node(
          "test-project",
          "europe-west4",
          "test-cluster",
          "w",
          cluster_location="europe-west4",
      )

  @mock.patch("xlml.utils.gke.list_workload_pods")
  @mock.patch("xlml.utils.gke.get_core_api_client")
  def test_gke_wait_for_workload_reach_step_reports_failed_pod_over_pending(
      self, mock_get_client, mock_list_pods
  ):
    """A Failed pod fails the sensor even while another pod is Pending."""
    mock_pod_list = mock.MagicMock()
    mock_pod_list.items = [
        self._mock_pod("w-main-job-0-0-aaaaa", "node-0-0", phase="Pending"),
        self._mock_pod("w-main-job-0-1-bbbbb", "node-0-1", phase="Failed"),
    ]
    mock_list_pods.return_value = mock_pod_list
    mock_get_client.return_value = mock.MagicMock()

    with self.assertRaises(AirflowFailException):
      gke.wait_for_workload_reach_step.function(
          "test-project", "europe-west4", "test-cluster", "w", "40"
      )

  def _running_pod_list(self):
    mock_pod_list = mock.MagicMock()
    mock_pod_list.items = [self._mock_pod("w-main-job-0-0-aaaaa", "node-0-0")]
    return mock_pod_list

  @mock.patch("xlml.utils.gke.list_workload_pods")
  @mock.patch("xlml.utils.gke.get_core_api_client")
  def test_gke_wait_for_workload_reach_step_reads_log_tail_only(
      self, mock_get_client, mock_list_pods
  ):
    """Finds the latest step in the log tail without reading the full log."""
    mock_list_pods.return_value = self._running_pod_list()
    mock_core_api = mock.MagicMock()
    mock_core_api.read_namespaced_pod_log.return_value = (
        "completed step: 39, loss: 0.1\ncompleted step: 40, loss: 0.1\n"
    )
    mock_get_client.return_value = mock_core_api

    reached = gke.wait_for_workload_reach_step.function(
        "test-project", "europe-west4", "test-cluster", "w", "40"
    )

    self.assertTrue(reached)
    mock_core_api.read_namespaced_pod_log.assert_called_once_with(
        name="w-main-job-0-0-aaaaa",
        namespace=mock.ANY,
        tail_lines=gke.STEP_LOG_TAIL_LINES,
    )

  @mock.patch("xlml.utils.gke.list_workload_pods")
  @mock.patch("xlml.utils.gke.get_core_api_client")
  def test_gke_wait_for_workload_reach_step_falls_back_to_full_log(
      self, mock_get_client, mock_list_pods
  ):
    """Reads the full log only when the tail has no step marker."""
    mock_list_pods.return_value = self._running_pod_list()
    mock_core_api = mock.MagicMock()
    mock_core_api.read_namespaced_pod_log.side_effect = [
        "saving checkpoint...\n" * 5,  # tail: no step marker
        "completed step: 40, loss: 0.1\nsaving checkpoint...\n",  # full log
    ]
    mock_get_client.return_value = mock_core_api

    reached = gke.wait_for_workload_reach_step.function(
        "test-project", "europe-west4", "test-cluster", "w", "40"
    )

    self.assertTrue(reached)
    calls = mock_core_api.read_namespaced_pod_log.call_args_list
    self.assertEqual(len(calls), 2)
    self.assertEqual(calls[0].kwargs["tail_lines"], gke.STEP_LOG_TAIL_LINES)
    self.assertNotIn("tail_lines", calls[1].kwargs)

  @mock.patch("xlml.utils.gke.list_workload_pods")
  @mock.patch("xlml.utils.gke.get_core_api_client")
  def test_gke_wait_for_workload_reach_step_keeps_waiting_below_step(
      self, mock_get_client, mock_list_pods
  ):
    mock_list_pods.return_value = self._running_pod_list()
    mock_core_api = mock.MagicMock()
    mock_core_api.read_namespaced_pod_log.return_value = (
        "completed step: 12, loss: 0.1\n"
    )
    mock_get_client.return_value = mock_core_api

    self.assertFalse(
        gke.wait_for_workload_reach_step.function(
            "test-project", "europe-west4", "test-cluster", "w", "40"
        )
    )
    # A marker was found in the tail, so the full log is not re-read.
    self.assertEqual(mock_core_api.read_namespaced_pod_log.call_count, 1)

  @mock.patch("xlml.utils.gke.compute_v1.InstancesClient")
  @mock.patch("xlml.utils.gke._find_target_pod_node")
  def test_gke_delete_node_waits_for_operation(
      self, mock_find_target, mock_instances_client_cls
  ):
    """delete_node blocks on the deletion operation and passes the location."""
    mock_find_target.return_value = {
        "pod": "w-main-job-0-0-aaaaa",
        "node": "node-0-0",
        "zone": "europe-west4-b",
    }
    operation = mock.MagicMock()
    operation.error_code = None
    operation.warnings = []
    mock_instances_client_cls.return_value.delete.return_value = operation

    gke.delete_node.function(
        cluster_name="test-cluster",
        workload_id="w",
        zone="europe-west4",
        project="test-project",
    )

    mock_find_target.assert_called_once_with(
        "test-project",
        "europe-west4",
        "test-cluster",
        "w",
        False,
        namespace="default",
        cluster_location="europe-west4",
    )
    mock_instances_client_cls.return_value.delete.assert_called_once_with(
        project="test-project", zone="europe-west4-b", instance="node-0-0"
    )
    operation.result.assert_called_once_with(
        timeout=gke.NODE_DELETE_TIMEOUT_SECONDS
    )

  @mock.patch("xlml.utils.gke.compute_v1.InstancesClient")
  @mock.patch("xlml.utils.gke._find_target_pod_node")
  def test_gke_delete_node_fails_when_operation_reports_error(
      self, mock_find_target, mock_instances_client_cls
  ):
    mock_find_target.return_value = {
        "pod": "w-main-job-0-0-aaaaa",
        "node": "node-0-0",
        "zone": "europe-west4-b",
    }
    operation = mock.MagicMock()
    operation.error_code = "RESOURCE_NOT_FOUND"
    operation.error_message = "instance not found"
    mock_instances_client_cls.return_value.delete.return_value = operation

    with self.assertRaisesRegex(AirflowFailException, "RESOURCE_NOT_FOUND"):
      gke.delete_node.function(
          cluster_name="test-cluster",
          workload_id="w",
          zone="europe-west4",
          project="test-project",
      )

  @mock.patch("xlml.utils.gke.compute_v1.InstancesClient")
  @mock.patch("xlml.utils.gke._find_target_pod_node")
  def test_gke_delete_node_dry_run_does_not_call_compute(
      self, mock_find_target, mock_instances_client_cls
  ):
    mock_find_target.return_value = {
        "pod": "w-main-job-0-0-aaaaa",
        "node": "node-0-0",
        "zone": "europe-west4-b",
    }

    gke.delete_node.function(
        cluster_name="test-cluster",
        workload_id="w",
        zone="europe-west4",
        project="test-project",
        dry_run=True,
    )

    mock_instances_client_cls.assert_not_called()


class GclusterSecretEnvTest(unittest.TestCase):

  @mock.patch("xlml.utils.gcluster.secret.resolve_env")
  @mock.patch("tempfile.TemporaryDirectory")
  @mock.patch("xlml.utils.composer.log_metadata_for_xlml_dashboard")
  @mock.patch("xlml.utils.gcluster.SubprocessHook")
  def test_run_workload_passes_secret_as_env(
      self, mock_hook_cls, _, mock_tempdir, mock_resolve
  ):
    """The secret is an --env argument and is not in the workload command."""
    mock_tempdir.return_value.__enter__.return_value = "/tmp/mock_gcluster_dir"
    mock_resolve.return_value = {"HF_TOKEN": "hf_canary"}
    mock_hook = mock_hook_cls.return_value
    mock_hook.run_command.return_value.exit_code = 0

    gcluster.run_workload.function(
        task_id="run_workload",
        cluster_project="test-project",
        zone="us-central1-a",
        cluster_name="test-cluster",
        benchmark_id="test-bench",
        workload_id="test-workload-12345",
        gcs_path="gs://test-bucket/output",
        docker_image="us-docker.pkg.dev/img:latest",
        accelerator_type="v4-8",
        run_cmds="set -xue;bash run.sh",
        secret_env={"HF_TOKEN": "HF_TOKEN_MOE"},
    )

    mock_resolve.assert_called_once_with({"HF_TOKEN": "HF_TOKEN_MOE"})
    submit_cmd = mock_hook.run_command.call_args_list[-1][0][0]
    self.assertIn("--env=HF_TOKEN=hf_canary", submit_cmd)
    self.assertIn("--command=set -xue;bash run.sh", submit_cmd)

  @mock.patch("xlml.utils.gcluster.SubprocessHook")
  def test_run_command_error_hides_secret(self, mock_hook_cls):
    mock_hook_cls.return_value.run_command.return_value.exit_code = 1

    with self.assertRaises(RuntimeError) as ctx:
      gcluster._run_command(
          ["gcluster", "--env=HF_TOKEN=hf_canary"], {}, redact=["hf_canary"]
      )

    self.assertNotIn("hf_canary", str(ctx.exception))
    self.assertIn("--env=HF_TOKEN=***", str(ctx.exception))


if __name__ == "__main__":
  unittest.main()
