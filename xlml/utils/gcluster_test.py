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

  @staticmethod
  def _start_pod(name, phase="Running", deletion_timestamp=None):
    pod = mock.MagicMock()
    pod.metadata.name = name
    pod.metadata.deletion_timestamp = deletion_timestamp
    pod.status.phase = phase
    return pod

  @staticmethod
  def _jobset(replicas, parallelism):
    return {
        "spec": {
            "replicatedJobs": [{
                "name": "main-job",
                "replicas": replicas,
                "template": {"spec": {"parallelism": parallelism}},
            }]
        }
    }

  @mock.patch("xlml.utils.gke.get_workload_jobset")
  @mock.patch("xlml.utils.gke.get_custom_objects_api_client")
  @mock.patch("xlml.utils.gke.list_workload_pods")
  @mock.patch("xlml.utils.gke.get_core_api_client")
  def test_wait_for_workload_start_all_running(
      self, mock_get_client, mock_list_pods, mock_custom_api, mock_get_jobset
  ):
    """Returns True when all workload pods are in Running phase."""
    mock_pod_list = mock.MagicMock()
    mock_pod_list.items = [
        self._start_pod("test-workload-0"),
        self._start_pod("test-workload-1"),
    ]
    mock_list_pods.return_value = mock_pod_list
    mock_get_jobset.return_value = self._jobset(replicas=1, parallelism=2)

    started = gke.wait_for_workload_start.function(
        workload_id="test-workload",
        project_id="test-project",
        region="us-central1",
        cluster_name="test-cluster",
        use_pathways=False,
        workload_kind=gke.WorkloadKind.JOBSET,
    )
    mock_get_client.assert_called_once()
    mock_custom_api.assert_called_once()
    self.assertTrue(started)

  @mock.patch("xlml.utils.gke.get_workload_jobset")
  @mock.patch("xlml.utils.gke.get_custom_objects_api_client")
  @mock.patch("xlml.utils.gke.list_workload_pods")
  @mock.patch("xlml.utils.gke.get_core_api_client")
  def test_wait_for_workload_start_only_some_jobset_pods_listed(
      self, mock_get_client, mock_list_pods, mock_custom_api, mock_get_jobset
  ):
    """Returns False when the Running pods are only part of the JobSet's pods.

    While the JobSet restarts, the Job of one slice can be listed with all of
    its pods Running while the Job of the other slice is being recreated.
    """
    mock_pod_list = mock.MagicMock()
    mock_pod_list.items = [
        self._start_pod("test-workload-main-job-1-0"),
        self._start_pod("test-workload-main-job-1-1"),
    ]
    mock_list_pods.return_value = mock_pod_list
    mock_get_jobset.return_value = self._jobset(replicas=2, parallelism=2)

    started = gke.wait_for_workload_start.function(
        workload_id="test-workload",
        project_id="test-project",
        region="us-central1",
        cluster_name="test-cluster",
        use_pathways=False,
        workload_kind=gke.WorkloadKind.JOBSET,
    )
    mock_get_client.assert_called_once()
    mock_custom_api.assert_called_once()
    self.assertFalse(started)

  @mock.patch("xlml.utils.gke.get_workload_jobset")
  @mock.patch("xlml.utils.gke.get_custom_objects_api_client")
  @mock.patch("xlml.utils.gke.list_workload_pods")
  @mock.patch("xlml.utils.gke.get_core_api_client")
  def test_wait_for_workload_start_skips_pods_being_deleted(
      self, mock_get_client, mock_list_pods, mock_custom_api, mock_get_jobset
  ):
    """Returns False when one of the Running pods is being deleted."""
    mock_pod_list = mock.MagicMock()
    mock_pod_list.items = [
        self._start_pod("test-workload-0"),
        self._start_pod(
            "test-workload-1",
            deletion_timestamp=datetime.datetime(2026, 11, 28, 18, 36),
        ),
    ]
    mock_list_pods.return_value = mock_pod_list
    mock_get_jobset.return_value = self._jobset(replicas=1, parallelism=2)

    started = gke.wait_for_workload_start.function(
        workload_id="test-workload",
        project_id="test-project",
        region="us-central1",
        cluster_name="test-cluster",
        use_pathways=False,
        workload_kind=gke.WorkloadKind.JOBSET,
    )
    mock_get_client.assert_called_once()
    mock_custom_api.assert_called_once()
    self.assertFalse(started)

  @mock.patch("xlml.utils.gke.list_workload_pods")
  @mock.patch("xlml.utils.gke.get_core_api_client")
  def test_wait_for_workload_start_mixed_running_and_pending(
      self, mock_get_client, mock_list_pods
  ):
    """Returns False when at least one pod remains in Pending phase."""
    mock_pod1 = mock.MagicMock()
    mock_pod1.metadata.name = "test-workload-0"
    mock_pod1.status.phase = "Running"

    mock_pod2 = mock.MagicMock()
    mock_pod2.metadata.name = "test-workload-1"
    mock_pod2.status.phase = "Pending"

    mock_pod_list = mock.MagicMock()
    mock_pod_list.items = [mock_pod1, mock_pod2]
    mock_list_pods.return_value = mock_pod_list

    started = gke.wait_for_workload_start.function(
        workload_id="test-workload",
        project_id="test-project",
        region="us-central1",
        cluster_name="test-cluster",
        use_pathways=False,
        workload_kind=gke.WorkloadKind.JOBSET,
    )
    mock_get_client.assert_called_once()
    self.assertFalse(started)

  @mock.patch("xlml.utils.gke.list_workload_pods")
  @mock.patch("xlml.utils.gke.get_core_api_client")
  def test_wait_for_workload_start_no_pods(
      self, mock_get_client, mock_list_pods
  ):
    """Returns False when no workload pods have been created yet."""
    mock_pod_list = mock.MagicMock()
    mock_pod_list.items = []
    mock_list_pods.return_value = mock_pod_list

    started = gke.wait_for_workload_start.function(
        workload_id="test-workload",
        project_id="test-project",
        region="us-central1",
        cluster_name="test-cluster",
        use_pathways=False,
        workload_kind=gke.WorkloadKind.JOBSET,
    )
    mock_get_client.assert_called_once()
    self.assertFalse(started)

  @mock.patch("xlml.utils.gke.list_workload_pods")
  @mock.patch("xlml.utils.gke.get_core_api_client")
  def test_wait_for_workload_start_failed_pod(
      self, mock_get_client, mock_list_pods
  ):
    """Fails fast with AirflowFailException when a pod is in Failed phase."""
    mock_pod = mock.MagicMock()
    mock_pod.metadata.name = "test-workload-0"
    mock_pod.status.phase = "Failed"
    mock_pod_list = mock.MagicMock()
    mock_pod_list.items = [mock_pod]
    mock_list_pods.return_value = mock_pod_list

    with self.assertRaises(AirflowFailException):
      gke.wait_for_workload_start.function(
          workload_id="test-workload",
          project_id="test-project",
          region="us-central1",
          cluster_name="test-cluster",
          use_pathways=False,
          workload_kind=gke.WorkloadKind.JOBSET,
      )
    mock_get_client.assert_called_once()

  @mock.patch("xlml.utils.gke.list_workload_pods")
  @mock.patch("xlml.utils.gke.get_core_api_client")
  def test_wait_for_workload_completion_succeeded(
      self, mock_get_client, mock_list_pods
  ):
    """Returns True when all workload pods reach Succeeded phase."""
    mock_pod1 = mock.MagicMock()
    mock_pod1.metadata.name = "test-workload-0"
    mock_pod1.status.phase = "Succeeded"
    mock_pod1.status.container_statuses = []
    mock_pod2 = mock.MagicMock()
    mock_pod2.metadata.name = "test-workload-1"
    mock_pod2.status.phase = "Succeeded"
    mock_pod2.status.container_statuses = []
    mock_pod_list = mock.MagicMock()
    mock_pod_list.items = [mock_pod1, mock_pod2]
    mock_list_pods.return_value = mock_pod_list

    completed = gke.wait_for_workload_completion.function(
        workload_id="test-workload",
        project_id="test-project",
        region="us-central1",
        cluster_name="test-cluster",
        use_pathways=False,
        workload_kind=gke.WorkloadKind.JOBSET,
    )
    mock_get_client.assert_called_once()
    self.assertTrue(completed)

  @mock.patch("xlml.utils.gke.list_workload_pods")
  @mock.patch("xlml.utils.gke.get_core_api_client")
  def test_wait_for_workload_completion_failed_container_exit_code(
      self, mock_get_client, mock_list_pods
  ):
    """Raises AirflowFailException when container has non-zero exit code."""
    mock_pod = mock.MagicMock()
    mock_pod.metadata.name = "test-workload-0"
    mock_pod.status.phase = "Succeeded"

    mock_container = mock.MagicMock()
    mock_container.name = "main"
    mock_container.state.terminated.exit_code = 1
    mock_pod.status.container_statuses = [mock_container]

    mock_pod_list = mock.MagicMock()
    mock_pod_list.items = [mock_pod]
    mock_list_pods.return_value = mock_pod_list

    mock_core_api = mock.MagicMock()
    # `_preload_content=False` returns a raw urllib3 response that yields
    # `bytes` lines.
    mock_log_response = mock.MagicMock()
    mock_log_response.__iter__.return_value = iter([b"Error traceback\n"])
    mock_core_api.read_namespaced_pod_log.return_value = mock_log_response
    mock_get_client.return_value = mock_core_api

    with self.assertRaises(AirflowFailException):
      gke.wait_for_workload_completion.function(
          workload_id="test-workload",
          project_id="test-project",
          region="us-central1",
          cluster_name="test-cluster",
          use_pathways=False,
          workload_kind=gke.WorkloadKind.JOBSET,
      )
    mock_get_client.assert_called_once()
    mock_core_api.read_namespaced_pod_log.assert_called_once()

  @mock.patch("xlml.utils.gke.list_workload_pods")
  @mock.patch("xlml.utils.gke.get_core_api_client")
  def test_wait_for_workload_completion_still_running(
      self, mock_get_client, mock_list_pods
  ):
    """Returns False while workload pods are still active in Running phase."""
    mock_pod = mock.MagicMock()
    mock_pod.metadata.name = "test-workload-0"
    mock_pod.status.phase = "Running"
    mock_pod_list = mock.MagicMock()
    mock_pod_list.items = [mock_pod]
    mock_list_pods.return_value = mock_pod_list

    completed = gke.wait_for_workload_completion.function(
        workload_id="test-workload",
        project_id="test-project",
        region="us-central1",
        cluster_name="test-cluster",
        use_pathways=False,
        workload_kind=gke.WorkloadKind.JOBSET,
    )
    mock_get_client.assert_called_once()
    self.assertFalse(completed)

  @mock.patch("xlml.utils.gke.get_core_api_client")
  def test_wait_for_workload_completion_failed_pod_while_other_running(
      self, mock_get_client
  ):
    """Returns False when a pod is Failed while another is still Running."""
    mock_core_api = mock.MagicMock()
    mock_get_client.return_value = mock_core_api
    mock_batch_api = mock.MagicMock()

    main_job = mock.MagicMock()
    main_job.metadata.name = "test-workload-main-job-0"
    main_job.metadata.deletion_timestamp = None
    mock_job_list = mock.MagicMock()
    mock_job_list.items = [main_job]
    mock_batch_api.list_namespaced_job.return_value = mock_job_list

    failed_pod = mock.MagicMock()
    failed_pod.metadata.name = "test-workload-main-job-0-0-abc"
    failed_pod.status.phase = "Failed"
    failed_pod.status.container_statuses = []

    running_pod = mock.MagicMock()
    running_pod.metadata.name = "test-workload-main-job-0-1-def"
    running_pod.status.phase = "Running"
    running_pod.status.container_statuses = []

    mock_pod_list = mock.MagicMock()
    mock_pod_list.items = [failed_pod, running_pod]
    mock_core_api.list_namespaced_pod.return_value = mock_pod_list

    with mock.patch.object(
        kubernetes.client, "BatchV1Api", return_value=mock_batch_api
    ):
      completed = gke.wait_for_workload_completion.function(
          workload_id="test-workload",
          project_id="test-project",
          region="us-central1",
          cluster_name="test-cluster",
          use_pathways=False,
          workload_kind=gke.WorkloadKind.JOBSET,
      )

    self.assertFalse(completed)
    mock_batch_api.list_namespaced_job.assert_called_once_with(
        label_selector="jobset.sigs.k8s.io/jobset-name=test-workload",
        namespace="default",
    )
    mock_core_api.list_namespaced_pod.assert_called_once_with(
        namespace="default",
        label_selector="job-name in (test-workload-main-job-0)",
    )

  @mock.patch("xlml.utils.gke.get_core_api_client")
  def test_wait_for_workload_completion_pathways_head_succeeded_workers_failed(
      self, mock_get_client
  ):
    """Returns True for Pathways when head Succeeded and workers Failed."""
    mock_core_api = mock.MagicMock()
    mock_get_client.return_value = mock_core_api
    mock_batch_api = mock.MagicMock()

    head_job = mock.MagicMock()
    head_job.metadata.name = "test-workload-pathways-head-0"
    head_job.metadata.deletion_timestamp = None
    worker_job = mock.MagicMock()
    worker_job.metadata.name = "test-workload-worker-0"
    worker_job.metadata.deletion_timestamp = None

    def list_jobs(label_selector, namespace):
      del namespace
      job_list = mock.MagicMock()
      if (
          "jobset.sigs.k8s.io/replicatedjob-name=pathways-head"
          in label_selector
      ):
        job_list.items = [head_job]
      else:
        job_list.items = [head_job, worker_job]
      return job_list

    mock_batch_api.list_namespaced_job.side_effect = list_jobs

    head_pod = mock.MagicMock()
    head_pod.metadata.name = "test-workload-pathways-head-0-0-abc"
    head_pod.status.phase = "Succeeded"
    head_pod.status.container_statuses = []

    worker_pod = mock.MagicMock()
    worker_pod.metadata.name = "test-workload-worker-0-0-def"
    worker_pod.status.phase = "Failed"
    worker_pod.status.container_statuses = []

    def list_pods(namespace, label_selector):
      del namespace
      pod_list = mock.MagicMock()
      if label_selector == "job-name in (test-workload-pathways-head-0)":
        pod_list.items = [head_pod]
      else:
        pod_list.items = [head_pod, worker_pod]
      return pod_list

    mock_core_api.list_namespaced_pod.side_effect = list_pods

    with mock.patch.object(
        kubernetes.client, "BatchV1Api", return_value=mock_batch_api
    ):
      completed = gke.wait_for_workload_completion.function(
          workload_id="test-workload",
          project_id="test-project",
          region="us-central1",
          cluster_name="test-cluster",
          use_pathways=True,
          workload_kind=gke.WorkloadKind.JOBSET,
      )

    self.assertTrue(completed)
    mock_batch_api.list_namespaced_job.assert_called_once_with(
        label_selector=(
            "jobset.sigs.k8s.io/jobset-name=test-workload,"
            "jobset.sigs.k8s.io/replicatedjob-name=pathways-head"
        ),
        namespace="default",
    )
    mock_core_api.list_namespaced_pod.assert_called_once_with(
        namespace="default",
        label_selector="job-name in (test-workload-pathways-head-0)",
    )

  @mock.patch("xlml.utils.gke.list_workload_pods")
  @mock.patch("xlml.utils.gke.get_core_api_client")
  def test_wait_for_workload_completion_failed(
      self, mock_get_client, mock_list_pods
  ):
    """Raises AirflowFailException when a pod enters Failed phase."""
    mock_pod = mock.MagicMock()
    mock_pod.metadata.name = "test-workload-0"
    mock_pod.status.phase = "Failed"
    mock_pod_list = mock.MagicMock()
    mock_pod_list.items = [mock_pod]
    mock_list_pods.return_value = mock_pod_list

    with self.assertRaises(AirflowFailException):
      gke.wait_for_workload_completion.function(
          workload_id="test-workload",
          project_id="test-project",
          region="us-central1",
          cluster_name="test-cluster",
          use_pathways=False,
          workload_kind=gke.WorkloadKind.JOBSET,
      )
    mock_get_client.assert_called_once()

  @mock.patch("xlml.utils.gke.get_workload_jobs")
  @mock.patch("xlml.utils.gke.get_batch_api_client")
  @mock.patch("xlml.utils.gke.list_workload_pods")
  @mock.patch("xlml.utils.gke.get_core_api_client")
  def test_wait_for_workload_completion_no_pods_job_completed(
      self, mock_get_client, mock_list_pods, mock_get_batch, mock_get_jobs
  ):
    """Checks batch Job status Complete when pod list is empty for JOB."""
    mock_pod_list = mock.MagicMock()
    mock_pod_list.items = []
    mock_list_pods.return_value = mock_pod_list

    mock_condition = mock.MagicMock()
    mock_condition.type = "Complete"
    mock_condition.status = "True"
    mock_job = mock.MagicMock()
    mock_job.status.conditions = [mock_condition]
    mock_get_jobs.return_value = [mock_job]

    completed = gke.wait_for_workload_completion.function(
        workload_id="test-workload",
        project_id="test-project",
        region="us-central1",
        cluster_name="test-cluster",
        use_pathways=False,
        workload_kind=gke.WorkloadKind.JOB,
    )
    mock_get_client.assert_called_once()
    mock_get_batch.assert_called_once()
    self.assertTrue(completed)

  @mock.patch("xlml.utils.gke.get_workload_jobs")
  @mock.patch("xlml.utils.gke.get_batch_api_client")
  @mock.patch("xlml.utils.gke.list_workload_pods")
  @mock.patch("xlml.utils.gke.get_core_api_client")
  def test_wait_for_workload_completion_no_pods_job_failed(
      self, mock_get_client, mock_list_pods, mock_get_batch, mock_get_jobs
  ):
    """Raises AirflowFailException on batch Job Failed status for JOB."""
    mock_pod_list = mock.MagicMock()
    mock_pod_list.items = []
    mock_list_pods.return_value = mock_pod_list

    mock_condition = mock.MagicMock()
    mock_condition.type = "Failed"
    mock_condition.status = "True"
    mock_job = mock.MagicMock()
    mock_job.status.conditions = [mock_condition]
    mock_get_jobs.return_value = [mock_job]

    with self.assertRaises(AirflowFailException):
      gke.wait_for_workload_completion.function(
          workload_id="test-workload",
          project_id="test-project",
          region="us-central1",
          cluster_name="test-cluster",
          use_pathways=False,
          workload_kind=gke.WorkloadKind.JOB,
      )
    mock_get_client.assert_called_once()
    mock_get_batch.assert_called_once()

  @mock.patch("xlml.utils.gke.get_workload_jobs")
  @mock.patch("xlml.utils.gke.get_batch_api_client")
  @mock.patch("xlml.utils.gke.list_workload_pods")
  @mock.patch("xlml.utils.gke.get_core_api_client")
  def test_wait_for_workload_completion_no_pods_job_condition_false(
      self,
      mock_get_client,
      mock_list_pods,
      mock_get_batch,
      mock_get_jobs,
  ):
    """Returns False when Job condition Complete has status False."""
    mock_pod_list = mock.MagicMock()
    mock_pod_list.items = []
    mock_list_pods.return_value = mock_pod_list

    mock_condition = mock.MagicMock()
    mock_condition.type = "Complete"
    mock_condition.status = "False"
    mock_job = mock.MagicMock()
    mock_job.status.conditions = [mock_condition]
    mock_get_jobs.return_value = [mock_job]

    completed = gke.wait_for_workload_completion.function(
        workload_id="test-workload",
        project_id="test-project",
        region="us-central1",
        cluster_name="test-cluster",
        use_pathways=False,
        workload_kind=gke.WorkloadKind.JOB,
    )
    mock_get_client.assert_called_once()
    mock_get_batch.assert_called_once()
    self.assertFalse(completed)

  @mock.patch("xlml.utils.gke.get_workload_jobset")
  @mock.patch("xlml.utils.gke.get_custom_objects_api_client")
  @mock.patch("xlml.utils.gke.list_workload_pods")
  @mock.patch("xlml.utils.gke.get_core_api_client")
  def test_wait_for_workload_completion_no_pods_jobset_completed(
      self,
      mock_get_client,
      mock_list_pods,
      mock_get_custom,
      mock_get_jobset,
  ):
    """Checks JobSet CRD status Completed when pod list is empty for JOBSET."""
    mock_pod_list = mock.MagicMock()
    mock_pod_list.items = []
    mock_list_pods.return_value = mock_pod_list

    mock_jobset = {
        "status": {"conditions": [{"type": "Completed", "status": "True"}]}
    }
    mock_get_jobset.return_value = mock_jobset

    completed = gke.wait_for_workload_completion.function(
        workload_id="test-workload",
        project_id="test-project",
        region="us-central1",
        cluster_name="test-cluster",
        use_pathways=False,
        workload_kind=gke.WorkloadKind.JOBSET,
    )
    mock_get_client.assert_called_once()
    mock_get_custom.assert_called_once()
    self.assertTrue(completed)

  @mock.patch("xlml.utils.gke.get_workload_jobset")
  @mock.patch("xlml.utils.gke.get_custom_objects_api_client")
  @mock.patch("xlml.utils.gke.list_workload_pods")
  @mock.patch("xlml.utils.gke.get_core_api_client")
  def test_wait_for_workload_completion_no_pods_jobset_failed(
      self,
      mock_get_client,
      mock_list_pods,
      mock_get_custom,
      mock_get_jobset,
  ):
    """Raises AirflowFailException on JobSet CRD status Failed for JOBSET."""
    mock_pod_list = mock.MagicMock()
    mock_pod_list.items = []
    mock_list_pods.return_value = mock_pod_list

    mock_jobset = {
        "status": {"conditions": [{"type": "Failed", "status": "True"}]}
    }
    mock_get_jobset.return_value = mock_jobset

    with self.assertRaises(AirflowFailException):
      gke.wait_for_workload_completion.function(
          workload_id="test-workload",
          project_id="test-project",
          region="us-central1",
          cluster_name="test-cluster",
          use_pathways=False,
          workload_kind=gke.WorkloadKind.JOBSET,
      )
    mock_get_client.assert_called_once()
    mock_get_custom.assert_called_once()

  @mock.patch("xlml.utils.gke.get_workload_jobset")
  @mock.patch("xlml.utils.gke.get_custom_objects_api_client")
  @mock.patch("xlml.utils.gke.list_workload_pods")
  @mock.patch("xlml.utils.gke.get_core_api_client")
  def test_wait_for_workload_completion_no_pods_jobset_status_false(
      self,
      mock_get_client,
      mock_list_pods,
      mock_get_custom,
      mock_get_jobset,
  ):
    """Returns False when JobSet conditions have status False."""
    mock_pod_list = mock.MagicMock()
    mock_pod_list.items = []
    mock_list_pods.return_value = mock_pod_list

    mock_jobset = {
        "status": {
            "conditions": [
                {"type": "Completed", "status": "False"},
                {"type": "Failed", "status": "False"},
            ]
        }
    }
    mock_get_jobset.return_value = mock_jobset

    completed = gke.wait_for_workload_completion.function(
        workload_id="test-workload",
        project_id="test-project",
        region="us-central1",
        cluster_name="test-cluster",
        use_pathways=False,
        workload_kind=gke.WorkloadKind.JOBSET,
    )
    mock_get_client.assert_called_once()
    mock_get_custom.assert_called_once()
    self.assertFalse(completed)

  @mock.patch("xlml.utils.gke.get_authenticated_client")
  @mock.patch("kubernetes.client.CustomObjectsApi")
  @mock.patch("kubernetes.client.BatchV1Api")
  @mock.patch("kubernetes.client.CoreV1Api")
  def test_gke_get_api_clients(
      self,
      mock_core_cls,
      mock_batch_cls,
      mock_custom_cls,
      mock_get_auth_client,
  ):
    """Initializes and verifies authenticated Kubernetes API clients."""
    mock_auth_client = mock.MagicMock()
    mock_get_auth_client.return_value = mock_auth_client

    core_api = gke.get_core_api_client("test-proj", "us-central1", "cluster-1")
    mock_get_auth_client.assert_called_with(
        "test-proj", "us-central1", "cluster-1"
    )
    mock_core_cls.assert_called_once_with(mock_auth_client)
    self.assertEqual(core_api, mock_core_cls.return_value)

    batch_api = gke.get_batch_api_client(
        "test-proj", "us-central1", "cluster-1"
    )
    mock_batch_cls.assert_called_once_with(mock_auth_client)
    self.assertEqual(batch_api, mock_batch_cls.return_value)

    custom_api = gke.get_custom_objects_api_client(
        "test-proj", "us-central1", "cluster-1"
    )
    mock_custom_cls.assert_called_once_with(mock_auth_client)
    self.assertEqual(custom_api, mock_custom_cls.return_value)

    self.assertEqual(mock_get_auth_client.call_count, 3)

  def test_gke_list_workload_pods_from_latest_job(self):
    """Lists pods belonging to all active Jobs by job-name."""
    mock_core_api = mock.MagicMock()
    mock_batch_api = mock.MagicMock()

    mock_job0 = mock.MagicMock()
    mock_job0.metadata.name = "test-workload-slice-job-0"
    mock_job0.metadata.deletion_timestamp = None
    mock_job1 = mock.MagicMock()
    mock_job1.metadata.name = "test-workload-slice-job-1"
    mock_job1.metadata.deletion_timestamp = None
    mock_job_list = mock.MagicMock()
    mock_job_list.items = [mock_job0, mock_job1]
    mock_batch_api.list_namespaced_job.return_value = mock_job_list

    matched_pods = mock.MagicMock()
    matched_pods.items = [mock.MagicMock()]
    mock_core_api.list_namespaced_pod.return_value = matched_pods

    with mock.patch.object(
        kubernetes.client, "BatchV1Api", return_value=mock_batch_api
    ):
      result = gke.list_workload_pods(
          mock_core_api,
          "test-workload",
          use_pathways=False,
          workload_kind=gke.WorkloadKind.JOBSET,
          namespace="test-ns",
      )
    self.assertEqual(result, matched_pods)
    mock_core_api.list_namespaced_pod.assert_called_once_with(
        namespace="test-ns",
        label_selector=(
            "job-name in (test-workload-slice-job-0,test-workload-slice-job-1)"
        ),
    )

  def test_gke_list_workload_pods_returns_empty_when_no_job(self):
    """Returns empty V1PodList when no active Job exists for the workload."""
    mock_core_api = mock.MagicMock()
    mock_batch_api = mock.MagicMock()
    mock_job_list = mock.MagicMock()
    mock_job_list.items = []
    mock_batch_api.list_namespaced_job.return_value = mock_job_list

    with mock.patch.object(
        kubernetes.client, "BatchV1Api", return_value=mock_batch_api
    ):
      result = gke.list_workload_pods(
          mock_core_api,
          "test-workload",
          use_pathways=False,
          workload_kind=gke.WorkloadKind.JOBSET,
          namespace="test-ns",
      )
    self.assertEqual(result.items, [])
    mock_core_api.list_namespaced_pod.assert_not_called()

  def test_gke_get_workload_jobs(self):
    """Lists Jobs by jobset-name label selector when workload_kind is JOBSET."""
    mock_batch_api = mock.MagicMock()

    mock_job = mock.MagicMock()
    mock_job.metadata.deletion_timestamp = None
    mock_job_list = mock.MagicMock()
    mock_job_list.items = [mock_job]
    mock_batch_api.list_namespaced_job.return_value = mock_job_list

    result = gke.get_workload_jobs(
        mock_batch_api,
        "test-workload",
        use_pathways=False,
        workload_kind=gke.WorkloadKind.JOBSET,
        namespace="test-ns",
    )
    self.assertEqual(result, [mock_job])
    mock_batch_api.read_namespaced_job.assert_not_called()
    mock_batch_api.list_namespaced_job.assert_called_once_with(
        label_selector="jobset.sigs.k8s.io/jobset-name=test-workload",
        namespace="test-ns",
    )

  def test_gke_get_workload_jobs_kind_job(self):
    """Reads Job directly by name when workload_kind is JOB."""
    mock_batch_api = mock.MagicMock()
    mock_job = mock.MagicMock()
    mock_job.metadata.deletion_timestamp = None
    mock_batch_api.read_namespaced_job.return_value = mock_job

    result = gke.get_workload_jobs(
        mock_batch_api,
        "test-workload",
        use_pathways=False,
        workload_kind=gke.WorkloadKind.JOB,
        namespace="test-ns",
    )
    self.assertEqual(result, [mock_job])
    mock_batch_api.read_namespaced_job.assert_called_once_with(
        name="test-workload", namespace="test-ns"
    )
    mock_batch_api.list_namespaced_job.assert_not_called()

  def test_gke_get_workload_jobs_excludes_deleting_jobs(self):
    """Excludes deleting Jobs and returns the active Jobs."""
    mock_batch_api = mock.MagicMock()

    deleting_job = mock.MagicMock()
    deleting_job.metadata.name = "test-workload-main-job-0"
    deleting_job.metadata.deletion_timestamp = datetime.datetime(
        2026, 3, 28, 3, 5, tzinfo=datetime.timezone.utc
    )

    active_job = mock.MagicMock()
    active_job.metadata.name = "test-workload-main-job-0"
    active_job.metadata.deletion_timestamp = None

    mock_job_list = mock.MagicMock()
    mock_job_list.items = [deleting_job, active_job]
    mock_batch_api.list_namespaced_job.return_value = mock_job_list

    result = gke.get_workload_jobs(
        mock_batch_api,
        "test-workload",
        use_pathways=False,
        workload_kind=gke.WorkloadKind.JOBSET,
        namespace="test-ns",
    )
    self.assertEqual(result, [active_job])

  def test_gke_get_workload_jobs_use_pathways(self):
    """Scopes Job query to pathways-head when use_pathways is True."""
    mock_batch_api = mock.MagicMock()

    head_job = mock.MagicMock()
    head_job.metadata.name = "test-workload-pathways-head-0"
    head_job.metadata.deletion_timestamp = None

    mock_job_list = mock.MagicMock()
    mock_job_list.items = [head_job]
    mock_batch_api.list_namespaced_job.return_value = mock_job_list

    result = gke.get_workload_jobs(
        mock_batch_api,
        "test-workload",
        use_pathways=True,
        workload_kind=gke.WorkloadKind.JOBSET,
        namespace="test-ns",
    )
    self.assertEqual(result, [head_job])
    mock_batch_api.list_namespaced_job.assert_called_once_with(
        label_selector=(
            "jobset.sigs.k8s.io/jobset-name=test-workload,"
            "jobset.sigs.k8s.io/replicatedjob-name=pathways-head"
        ),
        namespace="test-ns",
    )

  def test_gke_get_workload_jobset_uses_x_k8s_io_group(self):
    """Queries JobSet custom objects using the jobset.x-k8s.io API group."""
    mock_custom_api = mock.MagicMock()
    expected = {"metadata": {"name": "test-workload"}}
    mock_custom_api.get_namespaced_custom_object.return_value = expected

    result = gke.get_workload_jobset(
        mock_custom_api, "test-workload", namespace="test-ns"
    )
    self.assertEqual(result, expected)
    mock_custom_api.get_namespaced_custom_object.assert_called_once_with(
        group="jobset.x-k8s.io",
        version="v1alpha2",
        namespace="test-ns",
        plural="jobsets",
        name="test-workload",
    )

  def test_gke_print_pod_logs_all_containers(self):
    """Streams and decodes logs of every container of the pod."""
    mock_core_api = mock.MagicMock()
    responses = []
    for _ in range(2):
      response = mock.MagicMock()
      response.__iter__.return_value = iter([b"line 1\n", b"line 2\n"])
      responses.append(response)
    mock_core_api.read_namespaced_pod_log.side_effect = responses

    mock_pod = mock.MagicMock()
    mock_pod.metadata.name = "test-workload-0"
    mock_pod.metadata.namespace = "test-ns"
    main_container = mock.MagicMock()
    main_container.name = "main"
    sidecar_container = mock.MagicMock()
    sidecar_container.name = "sidecar"
    mock_pod.spec.containers = [main_container, sidecar_container]

    with self.assertLogs(level="INFO") as logs:
      gke.print_pod_logs(mock_core_api, mock_pod)

    self.assertEqual(mock_core_api.read_namespaced_pod_log.call_count, 2)
    mock_core_api.read_namespaced_pod_log.assert_any_call(
        name="test-workload-0",
        namespace="test-ns",
        container="main",
        _preload_content=False,
    )
    mock_core_api.read_namespaced_pod_log.assert_any_call(
        name="test-workload-0",
        namespace="test-ns",
        container="sidecar",
        _preload_content=False,
    )
    for response in responses:
      response.release_conn.assert_called_once()
    self.assertIn("line 1", "\n".join(logs.output))

  def test_gke_print_pod_logs_without_container_spec(self):
    """Skips log fetching when the pod has no container spec."""
    mock_core_api = mock.MagicMock()
    mock_pod = mock.MagicMock()
    mock_pod.metadata.name = "test-workload-0"
    mock_pod.spec = None

    with self.assertLogs(level="WARNING"):
      gke.print_pod_logs(mock_core_api, mock_pod)

    mock_core_api.read_namespaced_pod_log.assert_not_called()

  def test_gke_print_container_logs_api_exception(self):
    """Logs a warning instead of raising when the log API call fails."""
    mock_core_api = mock.MagicMock()
    mock_core_api.read_namespaced_pod_log.side_effect = (
        kubernetes.client.exceptions.ApiException(status=404)
    )

    with self.assertLogs(level="WARNING") as logs:
      gke.print_container_logs(
          mock_core_api,
          namespace="test-ns",
          pod_name="test-workload-0",
          container_name="main",
      )

    self.assertIn("Could not retrieve logs", "\n".join(logs.output))

  def test_gke_print_container_logs_interrupted_stream(self):
    """Releases the connection when the log stream breaks midway."""
    mock_core_api = mock.MagicMock()
    mock_response = mock.MagicMock()
    mock_response.__iter__.side_effect = urllib3.exceptions.ProtocolError(
        "connection broken"
    )
    mock_core_api.read_namespaced_pod_log.return_value = mock_response

    with self.assertLogs(level="WARNING") as logs:
      gke.print_container_logs(
          mock_core_api,
          namespace="test-ns",
          pod_name="test-workload-0",
          container_name="main",
      )

    self.assertIn("was interrupted", "\n".join(logs.output))
    mock_response.release_conn.assert_called_once()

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
