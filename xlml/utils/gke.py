"""Utilities for GKE."""

import abc
import base64
import concurrent.futures
import dataclasses
import datetime
import enum
import logging
import re
import tempfile
import time
from typing import Any, Dict, Optional, Tuple

from airflow.decorators import task, task_group
from airflow.exceptions import AirflowFailException
from airflow.models.baseoperator import chain
import google.auth
import google.auth.transport.requests
from google.cloud import compute_v1
from google.cloud import container_v1
import kubernetes
import urllib3

from xlml.apis import gcp_config, test_config
from xlml.utils import composer


class PodsNotReadyError(Exception):
  """Exception raised when pods are not ready within the expected timeout."""

  def __init__(self, message):
    super().__init__(message)


class WorkloadKind(enum.Enum):
  """Kubernetes workload resource kinds."""

  JOB = "Job"
  JOBSET = "JobSet"


def get_authenticated_client(
    project_name: str, region: str, cluster_name: str
) -> kubernetes.client.ApiClient:
  container_client = container_v1.ClusterManagerClient()
  cluster_path = (
      f"projects/{project_name}/locations/{region}/clusters/{cluster_name}"
  )
  response = container_client.get_cluster(name=cluster_path)
  creds, _ = google.auth.default()
  auth_req = google.auth.transport.requests.Request()
  creds.refresh(auth_req)
  configuration = kubernetes.client.Configuration()
  configuration.host = f"https://{response.endpoint}"

  ca_cert_content = base64.b64decode(
      response.master_auth.cluster_ca_certificate
  )
  with tempfile.NamedTemporaryFile(delete=False) as ca_cert:
    ca_cert.write(ca_cert_content)
    configuration.ssl_ca_cert = ca_cert.name
  configuration.api_key_prefix["authorization"] = "Bearer"
  configuration.api_key["authorization"] = creds.token

  return kubernetes.client.ApiClient(configuration)


def get_core_api_client(
    project_id: str, region: str, cluster_name: str
) -> kubernetes.client.CoreV1Api:
  """Create a core API client for the given cluster."""
  client = get_authenticated_client(project_id, region, cluster_name)
  core_api = kubernetes.client.CoreV1Api(client)
  logging.info(
      "Successfully initialized k8s core API client from cluster response."
  )
  return core_api


# The errors of reading from the Kubernetes API: the Kubernetes client only
# converts SSL errors into `ApiException`, so connection errors surface as raw
# urllib3 errors.
_READ_ERRORS = (
    kubernetes.client.exceptions.ApiException,
    urllib3.exceptions.HTTPError,
)


@dataclasses.dataclass
class _WorkloadStatus:
  """Whether a workload has started, finished or failed."""

  started: bool
  finished: bool
  failed: bool


@dataclasses.dataclass
class _Pod:
  """A pod of an active Job of a workload."""

  resource: kubernetes.client.V1Pod

  @property
  def name(self) -> str:
    return self.resource.metadata.name

  @property
  def phase(self) -> str:
    return self.resource.status.phase

  def log_status(self) -> None:
    """Logs the phase of the pod, why it is not scheduled, and its containers.

    A Pending pod without containers yet is often waiting for nodes, e.g. the
    TPU nodes of the Pathways workers while the Pathways head already runs.
    """
    logging.info(f"    Pod {self.name}: {self.phase}")
    status = self.resource.status
    for condition in status.conditions or []:
      if condition.type == "PodScheduled" and condition.status == "False":
        logging.warning(
            f"      Not scheduled. Reason: {condition.reason}."
            f" Message: {condition.message}"
        )
    for container in status.container_statuses or []:
      if waiting := container.state.waiting:
        logging.warning(
            f"      Container '{container.name}' WAITING."
            f" Reason: {waiting.reason}. Message: {waiting.message}"
        )
      elif terminated := container.state.terminated:
        logging.error(
            f"      Container '{container.name}' TERMINATED."
            f" Reason: {terminated.reason}. Exit Code: {terminated.exit_code}"
        )

  def print_logs(self, core_api: kubernetes.client.CoreV1Api) -> None:
    """Prints the full logs of all containers of the pod."""
    containers = self.resource.spec.containers if self.resource.spec else None
    if not containers:
      logging.warning("No containers found for pod %s.", self.name)
      return
    for container in containers:
      self._print_container_logs(core_api, container.name)

  def _print_container_logs(
      self, core_api: kubernetes.client.CoreV1Api, container_name: str
  ) -> None:
    """Prints the full logs of a single container of the pod."""
    try:
      # `tail_lines` is intentionally omitted so that the whole log is
      # returned. `_preload_content=False` streams the logs instead of
      # buffering the whole response in memory. It returns the raw
      # `urllib3.HTTPResponse`, which yields one `bytes` line per iteration,
      # hence the decoding below.
      response = core_api.read_namespaced_pod_log(
          name=self.name,
          namespace=self.resource.metadata.namespace,
          container=container_name,
          _preload_content=False,
      )
    except _READ_ERRORS as e:
      logging.warning(
          "Could not retrieve logs for pod %s, container %s: %s",
          self.name,
          container_name,
          e,
      )
      return

    logging.info(
        "--- Logs for pod %s, container %s ---", self.name, container_name
    )
    try:
      for line in response:
        logging.info(line.decode("utf-8", "replace").rstrip("\n"))
    except urllib3.exceptions.HTTPError as e:
      logging.warning(
          "Log stream of pod %s, container %s was interrupted: %s",
          self.name,
          container_name,
          e,
      )
    finally:
      # The connection is not returned to the pool automatically when the
      # response is streamed.
      response.release_conn()


@dataclasses.dataclass
class _Job:
  """An active Job of a workload, with its pods."""

  resource: kubernetes.client.V1Job
  pods: list[_Pod]

  @property
  def name(self) -> str:
    return self.resource.metadata.name

  @property
  def conditions(self) -> set[str]:
    """The types of the conditions of the Job that are True."""
    return {
        c.type
        for c in self.resource.status.conditions or []
        if c.status == "True"
    }

  @property
  def expected_pods(self) -> int:
    """The number of pods the Job runs at a time.

    That is `parallelism`, but no more than `completions`.
    """
    spec = self.resource.spec
    return min(spec.parallelism, spec.completions or spec.parallelism)

  @property
  def ready_pods(self) -> int:
    return self.resource.status.ready or 0

  @property
  def succeeded_pods(self) -> int:
    return self.resource.status.succeeded or 0

  @property
  def failed_pods(self) -> int:
    return self.resource.status.failed or 0

  def log_status(self) -> None:
    """Logs the pod counts of the Job, then the status of each of its pods."""
    logging.info(
        f"  Job {self.name}: {self.ready_pods} of {self.expected_pods} pod(s)"
        f" ready, {self.succeeded_pods} succeeded, {self.failed_pods} failed."
    )
    for pod in self.pods:
      pod.log_status()


@dataclasses.dataclass
class _JobSet:
  """The JobSet of a workload, with the Jobs of its current attempt."""

  resource: dict[str, Any]
  jobs: list[_Job]

  @property
  def name(self) -> str:
    return self.resource["metadata"]["name"]

  @property
  def _status(self) -> dict[str, Any]:
    return self.resource.get("status", {})

  @property
  def conditions(self) -> set[str]:
    """The types of the conditions of the JobSet that are True."""
    return {
        c.get("type")
        for c in self._status.get("conditions", [])
        if c.get("status") == "True"
    }

  @property
  def restarts(self) -> int:
    return self._status.get("restarts", 0)

  @property
  def replicas(self) -> dict[str, int]:
    """The number of Jobs of each replicated job of the JobSet."""
    return {
        rj.get("name"): rj.get("replicas", 1)
        for rj in self.resource.get("spec", {}).get("replicatedJobs", [])
    }

  def job_counts(self, replicated_job: str) -> tuple[int, int]:
    """The numbers of ready and succeeded Jobs of the replicated job.

    The JobSet controller counts only the Jobs of the current attempt here,
    where a Job is ready once all the pods it runs at a time are Ready or have
    succeeded. Only the Jobs that have not finished can count as ready, and
    only those with the Complete condition as succeeded, so no Job counts as
    both (see `calculateReplicatedJobStatuses`).
    """
    for s in self._status.get("replicatedJobsStatus", []):
      if s.get("name") == replicated_job:
        return s.get("ready", 0), s.get("succeeded", 0)
    return 0, 0

  def log_status(self) -> None:
    """Logs the Job counts of the JobSet, then the status of its Jobs."""
    logging.info(f"JobSet {self.name}: {self.restarts} restart(s).")
    for name, replicas in self.replicas.items():
      ready, succeeded = self.job_counts(name)
      logging.info(
          f"  Replicated job {name}: {ready} of {replicas} Job(s) ready,"
          f" {succeeded} succeeded."
      )
    for job in self.jobs:
      job.log_status()


# The label the Job controller puts on the pods of a Job, with the UID of the
# Job: the pods of the active Jobs are selected and grouped by it.
_JOB_UID_LABEL = "batch.kubernetes.io/controller-uid"


class _Workload(abc.ABC):
  """A workload of the GKE sensors, read with `_Workload.read`.

  Its parts form a hierarchy of what is active in it:
  `workload.jobset.jobs[i].pods[j]` for a `_JobSetWorkload`, or
  `workload.job.pods[j]` for a `_JobWorkload`. The workload judges itself by
  the status of its JobSet or Job, and its parts only hold what was read; none
  of them calls the API.
  """

  @classmethod
  def read(
      cls,
      core_api: kubernetes.client.CoreV1Api,
      workload_id: str,
      workload_kind: WorkloadKind,
      use_pathways: bool = False,
      namespace: str = "default",
      raise_list_errors: bool = False,
  ) -> "_Workload | None":
    """Reads what is active in the workload, or returns None if it is missing.

    The sensors wait for the status of the workload, and only what is active
    in it has a say in that status: what is not active, e.g. a Job of an
    earlier attempt of the JobSet, is no longer part of the workload. So each
    level is read in one API call, as only what is active in it, and the next
    level is read from that:

    1. The JobSet, or the active Job of a Job workload, see `_read_job`.
    2. The active Jobs of the JobSet, see `_list_active_jobs`.
    3. The pods of the active Jobs, see `_list_pods`.

    Args:
      core_api: The client of the core API of the cluster.
      workload_id: The name of the JobSet or Job.
      workload_kind: Whether the workload is a JobSet or a Job.
      use_pathways: Whether a JobSet finishes with its Pathways head alone, see
        `_JobSetWorkload.status`. It does not change what is read.
      namespace: The Kubernetes namespace of the workload.
      raise_list_errors: Whether an error listing the active Jobs or their
        pods is raised, for the callers that act on the pods, see
        `list_workload_pods`. Otherwise, none are read if they cannot be
        listed, as the sensors only log them.
    """
    match workload_kind:
      case WorkloadKind.JOBSET:
        jobset = cls._read_jobset(core_api, workload_id, namespace)
        if jobset is None:
          return None
        jobs = cls._list_active_jobs(core_api, jobset, raise_list_errors)
        pods = cls._list_pods(core_api, jobs, raise_list_errors)
        return _JobSetWorkload(
            _JobSet(jobset, cls._assemble_jobs(jobs, pods)), use_pathways
        )
      case WorkloadKind.JOB:
        job = cls._read_job(core_api, workload_id, namespace)
        if job is None:
          return None
        pods = cls._list_pods(core_api, [job], raise_list_errors)
        return _JobWorkload(cls._assemble_jobs([job], pods)[0])
      case _:
        raise ValueError(f"Unsupported workload_kind: {workload_kind}")

  @staticmethod
  def _read_jobset(
      core_api: kubernetes.client.CoreV1Api, name: str, namespace: str
  ) -> dict[str, Any] | None:
    """Reads the JobSet of the workload, or returns None if it is missing.

    What is active in the JobSet is its current attempt, whose Jobs
    `_list_active_jobs` reads.
    """
    custom_api = kubernetes.client.CustomObjectsApi(core_api.api_client)
    try:
      return custom_api.get_namespaced_custom_object(
          group="jobset.x-k8s.io",
          version="v1alpha2",
          namespace=namespace,
          plural="jobsets",
          name=name,
      )
    except kubernetes.client.exceptions.ApiException as e:
      logging.info(f"Could not read JobSet {name}: {e}")
      return None

  @staticmethod
  def _read_job(
      core_api: kubernetes.client.CoreV1Api, name: str, namespace: str
  ) -> kubernetes.client.V1Job | None:
    """Reads the Job of the workload, or returns None if it is not active.

    A Job workload is a single Job, which runs its pods, and retries them, by
    itself: there are no attempts to tell apart as in a JobSet. So the Job is
    active as long as it exists and is not being deleted, while it runs and
    once it has finished, when its Complete or Failed condition tells how.
    """
    batch_api = kubernetes.client.BatchV1Api(core_api.api_client)
    try:
      job = batch_api.read_namespaced_job(name=name, namespace=namespace)
    except kubernetes.client.exceptions.ApiException as e:
      logging.info(f"Could not read Job {name}: {e}")
      return None
    if job.metadata.deletion_timestamp:
      logging.info(f"Job {name} is being deleted.")
      return None
    return job

  @staticmethod
  def _list_active_jobs(
      core_api: kubernetes.client.CoreV1Api,
      jobset: dict[str, Any],
      raise_list_errors: bool,
  ) -> list[kubernetes.client.V1Job]:
    """Lists the active Jobs of the JobSet, i.e. those of its current attempt.

    The JobSet controller labels each Job it creates with the name of the
    JobSet and with the `status.restarts` of the JobSet at the time. When it
    restarts the JobSet, it bumps `status.restarts`, then treats the Jobs
    labeled with a lower restart attempt as previous ones, which it leaves out
    of `replicatedJobsStatus` and deletes (see `getChildJobs` in the JobSet
    controller and KEP-262). So the API server selects the active Jobs by these
    labels, even before the previous attempt is deleted. Of those, only the
    Jobs whose controller reference, which `getChildJobs` goes by too, has the
    UID of the JobSet are kept. This leaves out the Jobs of an earlier JobSet
    of the same name: only JobSet v0.9.0 and later also label the Jobs with
    the UID of their JobSet, but every version sets it in their owner
    references. The Jobs being deleted are left out too, as in `_read_job`:
    e.g. those that still ran when the JobSet finished, which it then deletes.
    The sensors only log the Jobs, so unless `raise_list_errors`, none are
    returned if they cannot be listed.

    This assumes that the `RestartJob` feature gate of the JobSet controller
    (alpha, off by default) is off: the `RestartJob` failure policy action
    recreates a single Job without bumping `status.restarts`.
    """
    metadata = jobset["metadata"]
    restarts = jobset.get("status", {}).get("restarts", 0)
    batch_api = kubernetes.client.BatchV1Api(core_api.api_client)
    try:
      jobs = batch_api.list_namespaced_job(
          namespace=metadata["namespace"],
          label_selector=(
              f"jobset.sigs.k8s.io/jobset-name={metadata['name']},"
              f"jobset.sigs.k8s.io/restart-attempt={restarts}"
          ),
      )
    except _READ_ERRORS as e:
      if raise_list_errors:
        raise
      logging.warning(
          f"Could not list the Jobs of JobSet {metadata['name']}: {e}"
      )
      return []
    return [
        job
        for job in jobs.items
        if not job.metadata.deletion_timestamp
        and any(
            ref.controller and ref.uid == metadata["uid"]
            for ref in job.metadata.owner_references or []
        )
    ]

  @staticmethod
  def _list_pods(
      core_api: kubernetes.client.CoreV1Api,
      jobs: list[kubernetes.client.V1Job],
      raise_list_errors: bool,
  ) -> list[kubernetes.client.V1Pod]:
    """Lists the pods of the active Jobs in one call.

    The API server selects them by the UIDs of the Jobs, so they are the pods
    of these very Jobs, and not of an earlier Job of the same name. The
    sensors only log the pods, so unless `raise_list_errors`, none are
    returned if they cannot be listed.
    """
    if not jobs:
      return []
    uids = ",".join(job.metadata.uid for job in jobs)
    try:
      pods = core_api.list_namespaced_pod(
          namespace=jobs[0].metadata.namespace,
          label_selector=f"{_JOB_UID_LABEL} in ({uids})",
      )
    except _READ_ERRORS as e:
      if raise_list_errors:
        raise
      logging.warning(f"Could not list the pods of the Jobs: {e}")
      return []
    return pods.items

  @staticmethod
  def _assemble_jobs(
      jobs: list[kubernetes.client.V1Job],
      pods: list[kubernetes.client.V1Pod],
  ) -> list[_Job]:
    """Gives each Job the pods it runs, ordered by the name of the Job.

    The pods are matched to their Job by the label they were selected by.
    """
    pods_by_job = {}
    for pod in pods:
      job_uid = (pod.metadata.labels or {}).get(_JOB_UID_LABEL)
      pods_by_job.setdefault(job_uid, []).append(_Pod(pod))
    return [
        _Job(job, pods_by_job.get(job.metadata.uid, []))
        for job in sorted(jobs, key=lambda job: job.metadata.name)
    ]

  @property
  @abc.abstractmethod
  def name(self) -> str:
    """The name of the JobSet or Job."""

  @property
  @abc.abstractmethod
  def jobs(self) -> list[_Job]:
    """The active Jobs of the workload."""

  @property
  @abc.abstractmethod
  def status(self) -> _WorkloadStatus:
    """Whether the workload has started, finished or failed."""

  @abc.abstractmethod
  def _log_parts(self) -> None:
    """Logs the status of the JobSet or Job, and of its parts."""

  @property
  def pods(self) -> list[_Pod]:
    """The pods of the active Jobs of the workload."""
    return [pod for job in self.jobs for pod in job.pods]

  def log_status(self) -> None:
    """Logs the status of the workload, its active Jobs and their pods."""
    logging.info(f"{f' Status of Workload {self.name} ':-^80}")
    self._log_parts()
    logging.info("-" * 80)

  def print_pod_logs(
      self, core_api: kubernetes.client.CoreV1Api, phase: str
  ) -> None:
    """Prints the logs of the pods of the active Jobs in the given phase."""
    for pod in self.pods:
      if pod.phase == phase:
        pod.print_logs(core_api)


@dataclasses.dataclass
class _JobSetWorkload(_Workload):
  """A JobSet workload.

  Attributes:
    jobset: The JobSet, with the Jobs of its current attempt.
    use_pathways: Whether the JobSet finishes with its Pathways head alone.
  """

  jobset: _JobSet
  use_pathways: bool

  @property
  def name(self) -> str:
    return self.jobset.name

  @property
  def jobs(self) -> list[_Job]:
    return self.jobset.jobs

  @property
  def status(self) -> _WorkloadStatus:
    """The status of the workload, from the status of its JobSet.

    - Started: every Job of every replicated job is ready or has succeeded, or
      the workload has finished. So with `use_pathways` too, the Pathways
      workers must be ready, not only the head.
    - Finished: the JobSet has the Completed condition, or all of its Jobs have
      succeeded. With `use_pathways`, only the Jobs of the Pathways head must
      have succeeded, as its workers keep serving it until the JobSet ends.
    - Failed: the JobSet has the Failed condition, e.g. after running out of
      restarts. Until then, it recreates its Jobs when one of them fails.
    """
    jobset = self.jobset
    replicas = jobset.replicas
    ending = ["pathways-head"] if self.use_pathways else list(replicas)
    finished = "Completed" in jobset.conditions or (
        bool(ending)
        and all(
            name in replicas and jobset.job_counts(name)[1] >= replicas[name]
            for name in ending
        )
    )
    started = finished or (
        bool(replicas)
        and all(
            sum(jobset.job_counts(name)) >= n for name, n in replicas.items()
        )
    )
    return _WorkloadStatus(
        started=started,
        finished=finished,
        failed="Failed" in jobset.conditions,
    )

  def _log_parts(self) -> None:
    self.jobset.log_status()


@dataclasses.dataclass
class _JobWorkload(_Workload):
  """A Job workload.

  Attributes:
    job: The Job, with its pods.
  """

  job: _Job

  @property
  def name(self) -> str:
    return self.job.name

  @property
  def jobs(self) -> list[_Job]:
    return [self.job]

  @property
  def status(self) -> _WorkloadStatus:
    """The status of the workload, from the status of its Job.

    The workload has started once all the pods the Job runs at a time are
    Ready or have succeeded, or it has finished; has finished once the Job has
    the Complete condition; and has failed once the Job has the Failed
    condition, e.g. after running out of retries.
    """
    job = self.job
    finished = "Complete" in job.conditions
    started = finished or (
        job.expected_pods > 0
        and job.ready_pods + job.succeeded_pods >= job.expected_pods
    )
    return _WorkloadStatus(
        started=started, finished=finished, failed="Failed" in job.conditions
    )

  def _log_parts(self) -> None:
    self.job.log_status()


def list_workload_pods(
    core_api: kubernetes.client.CoreV1Api,
    workload_id: str,
    workload_kind: WorkloadKind,
    namespace: str = "default",
) -> kubernetes.client.V1PodList:
  """Lists the pods of the active Jobs of the workload, see `_Workload.read`.

  Unlike the sensors, the callers act on the pods, e.g. delete the node of one
  of them, so an error listing the Jobs or the pods is raised, rather than
  taken for a workload without pods.
  """
  logging.info(
      f"Getting pods for workload_id: {workload_id} in namespace: {namespace}"
  )
  workload = _Workload.read(
      core_api,
      workload_id,
      workload_kind=workload_kind,
      namespace=namespace,
      raise_list_errors=True,
  )
  pods = [pod.resource for pod in workload.pods] if workload else []
  return kubernetes.client.V1PodList(items=pods)


@dataclasses.dataclass
class PodsByPhase:
  """The pods of a workload bucketed by phase, collected in a single pass."""

  pending: list[kubernetes.client.V1Pod] = dataclasses.field(
      default_factory=list
  )
  running: list[kubernetes.client.V1Pod] = dataclasses.field(
      default_factory=list
  )
  unknown: list[kubernetes.client.V1Pod] = dataclasses.field(
      default_factory=list
  )
  failed: list[kubernetes.client.V1Pod] = dataclasses.field(
      default_factory=list
  )
  succeeded: list[kubernetes.client.V1Pod] = dataclasses.field(
      default_factory=list
  )


def group_pods_by_phase(pods: kubernetes.client.V1PodList) -> PodsByPhase:
  """Buckets the pods by phase."""
  pods_by_phase = PodsByPhase()
  buckets = {
      "Pending": pods_by_phase.pending,
      "Running": pods_by_phase.running,
      "Unknown": pods_by_phase.unknown,
      "Failed": pods_by_phase.failed,
      "Succeeded": pods_by_phase.succeeded,
  }
  for pod in pods.items:
    # A phase outside the five Kubernetes defines is treated as Unknown.
    buckets.get(pod.status.phase, pods_by_phase.unknown).append(pod)
  return pods_by_phase


LOGGING_URL_FORMAT = (
    "https://console.cloud.google.com/logs/viewer"
    "?project={project}&resource=k8s_container"
    "&minLogLevel=0&expandAll=false"
    "&customFacets=&limitCustomFacetWidth=true"
    "&filters=text:job-name%3D{workload_id}"
)


@task.sensor(poke_interval=60, timeout=7200, mode="reschedule")
def wait_for_workload_start(
    workload_id: str,
    project_id: str,
    region: str,
    cluster_name: str,
    workload_kind: WorkloadKind,
    namespace: str = "default",
) -> bool:
  """Wait for workload to start running.

  The workload is judged by the status of its JobSet, or of its Job for a Job
  workload, see `_JobSetWorkload.status` and `_JobWorkload.status`: it has
  started once all of its pods are Ready, including the TPU workers of a
  Pathways workload. The workload is read once per poke, see `_Workload.read`.
  Its active Jobs and their pods are only logged, and on failure, the logs of
  the Failed pods are printed. A JobSet that recreates its Jobs after a pod
  failed is waited for, until it runs out of restarts and fails.
  """
  core_api = get_core_api_client(project_id, region, cluster_name)
  workload = _Workload.read(
      core_api,
      workload_id,
      workload_kind=workload_kind,
      namespace=namespace,
  )
  if workload is None:
    logging.info(
        f"Waiting for {workload_kind.value} {workload_id} to be created."
    )
    return False
  workload.log_status()
  status = workload.status
  if status.failed:
    workload.print_pod_logs(core_api, "Failed")
    url = LOGGING_URL_FORMAT.format(project=project_id, workload_id=workload_id)
    raise AirflowFailException(
        f"Workload {workload_id} {workload_kind.value} failed during startup."
        f" Link to logs: {url}"
    )
  if not status.started:
    logging.info(f"Waiting for workload {workload_id} to start.")
    return False

  logging.info(f"Workload {workload_id} {workload_kind.value} has started.")
  return True


@task.sensor(poke_interval=60, timeout=18000, mode="reschedule")
def wait_for_workload_completion(
    workload_id: str,
    project_id: str,
    region: str,
    cluster_name: str,
    use_pathways: bool,
    workload_kind: WorkloadKind,
    namespace: str = "default",
) -> bool:
  """Wait for workload to finish successfully.

  The workload is judged by the status of its JobSet, or of its Job for a Job
  workload, see `_JobSetWorkload.status` and `_JobWorkload.status`. The
  workload is read once per poke, see `_Workload.read`. Its active Jobs and
  their pods are only logged, and the logs of the Failed pods are printed on
  failure, and those of the Succeeded pods on completion. A JobSet that
  recreates its Jobs after a pod failed, e.g. after a node-interruption test
  deleted a node, is waited for, until it runs out of restarts and fails.
  """
  core_api = get_core_api_client(project_id, region, cluster_name)
  workload = _Workload.read(
      core_api,
      workload_id,
      workload_kind=workload_kind,
      use_pathways=use_pathways,
      namespace=namespace,
  )
  # The link is the same whatever state the workload is in.
  url = LOGGING_URL_FORMAT.format(project=project_id, workload_id=workload_id)
  if workload is None:
    logging.info(f"{workload_kind.value} {workload_id} not found.")
    return False
  workload.log_status()
  status = workload.status
  if status.failed:
    workload.print_pod_logs(core_api, "Failed")
    raise AirflowFailException(
        f"Workload {workload_id} {workload_kind.value} failed. Logs: {url}"
    )
  if not status.finished:
    logging.info(f"Waiting for workload {workload_id} to finish. Logs: {url}")
    return False

  workload.print_pod_logs(core_api, "Succeeded")
  logging.info(
      f"Workload {workload_id} {workload_kind.value} completed successfully."
  )
  return True


@task_group
def run_job(
    body: Dict[str, Any],
    gcp: gcp_config.GCPConfig,
    gke_test_config: test_config.GpuGkeTest,
    cluster_name: str,
    job_create_timeout: datetime.timedelta,
    task_owner: str,
    gcs_location: str = "",
):
  """Run a batch job directly on a GKE cluster.

  Args:
    body: Dict that defines a Kubernetes `Job`.
    gcp: GCP config with the project name and zone of the GKE cluster.
    gke_test_config: Test config with the accelerator information of the GKE
      cluster.
    cluster_name: Name of the GCP cluster.
    job_create_timeout: Amount of time to wait for all pods to become active.
    task_owner: Task owner username or link.
    gcs_location: GCS path for all artifacts of the test.
  """

  @task
  def deploy_job(gcs_location):
    # Log required info for XLML PLX Dashboard
    composer.log_metadata_for_xlml_dashboard({
        "cluster_project": gcp.project_name,
        "zone": gcp.zone,
        "dataset_name": gcp.dataset_name.value,
        "composer_project": gcp.composer_project,
        "dataset_project": gcp.dataset_project,
        "cluster_name": cluster_name,
        "accelerator_type": gke_test_config.accelerator.machine_type,
    })

    body["spec"]["template"]["spec"]["containers"][0]["env"].append(
        {"name": "GCS_OUTPUT", "value": gcs_location}
    )
    client = get_authenticated_client(gcp.project_name, gcp.zone, cluster_name)

    jobs_client = kubernetes.client.BatchV1Api(client)

    resp = jobs_client.create_namespaced_job(namespace="default", body=body)

    logging.info(f"response: {resp}")

    return resp.metadata.name

  @task.sensor(
      poke_interval=60,
      timeout=job_create_timeout.total_seconds(),
      mode="reschedule",
  )
  def wait_all_pods_ready(name: str):
    client = get_authenticated_client(gcp.project_name, gcp.zone, cluster_name)

    batch_api = kubernetes.client.BatchV1Api(client)
    job = batch_api.read_namespaced_job(namespace="default", name=name)

    # TODO(wcromar): Handle other conditions (e.g. unschedulablility)
    logging.info(f"Job status: {job.status}")
    if job.status.failed:
      raise RuntimeError(f"Job has {job.status.failed} failed pods.")

    core_api = kubernetes.client.CoreV1Api(client)
    pod_label_selector = f"batch.kubernetes.io/job-name={name}"
    pods = core_api.list_namespaced_pod(
        namespace="default", label_selector=pod_label_selector
    )

    if len(pods.items) != body["spec"]["parallelism"]:
      logging.info("Waiting for all pods to be created...")
      return False

    return True

  @task(retries=6)
  def stream_logs(name: str):
    def _watch_pod(name, namespace) -> Optional[int]:
      logs_watcher = kubernetes.watch.Watch()

      logging.info(f"Waiting for pod {name} to start...")
      pod_watcher = kubernetes.watch.Watch()
      for event in pod_watcher.stream(
          core_api.list_namespaced_pod,
          namespace,
          field_selector=f"metadata.name={name}",
      ):
        status = event["object"].status
        logging.info(
            f'Pod {event["object"].metadata.name} status: {status.phase}'
        )
        if status.phase != "Pending":
          break

      logging.info(f"Streaming pod logs for {name}...")
      for line in logs_watcher.stream(
          core_api.read_namespaced_pod_log,
          name,
          namespace,
          _request_timeout=3600,
      ):
        logging.info(f"{name}] {line}")

      logging.warning(f"Lost logs stream for {name}.")

      pod = core_api.read_namespaced_pod(namespace="default", name=name)
      if pod.status.container_statuses:
        container_status = pod.status.container_statuses[0]
        if pod.status.container_statuses[0].state.terminated:
          exit_code = container_status.state.terminated.exit_code
          if exit_code:
            logging.error(f"Pod {name} had non-zero exit code {exit_code}")

          return exit_code

      logging.warning(f"Unknown status for pod {name}")
      return None

    # We need to re-authenticate if the stream_logs fail. This can happen when
    # the job runs for too long and the credential expire.
    client = get_authenticated_client(gcp.project_name, gcp.zone, cluster_name)

    core_api = kubernetes.client.CoreV1Api(client)
    pod_label_selector = f"batch.kubernetes.io/job-name={name}"
    pods = core_api.list_namespaced_pod(
        namespace="default", label_selector=pod_label_selector
    )
    # TODO(piz): Use time.sleep may not be a good solution here. However, I
    # expect resources are all ready in wait_all_pods_ready stage. This just in
    # case authentication takes time. Check with Will for better solutions.
    time.sleep(30)
    if len(pods.items) != body["spec"]["parallelism"]:
      logging.info("Waiting for all pods to be re-connected...")
      raise PodsNotReadyError("pods are not ready after refreshing credential.")

    with concurrent.futures.ThreadPoolExecutor() as executor:
      futures = []
      for pod in pods.items:
        f = executor.submit(
            _watch_pod, pod.metadata.name, pod.metadata.namespace
        )
        futures.append(f)

      # Wait for pods to complete, and exit with the first non-zero exit code.
      for f in concurrent.futures.as_completed(futures):
        try:
          # TODO(piz/wcromar): it looks like there is a delay between
          # as_completed and update of f.result(). exit_code can be None even
          # task is complete.
          exit_code = f.result()
        except kubernetes.client.ApiException as e:
          logging.error("Kubernetes error. Retrying...", exc_info=e)
          exit_code = None

        # Retry if status is unknown
        if exit_code is None:
          raise RuntimeError("unknown exit code")
        if exit_code:
          raise RuntimeError("Non-zero exit code")

  name = deploy_job.override(owner=task_owner)(gcs_location)
  chain(wait_all_pods_ready(name), stream_logs(name))


def zone_to_region(zone: str) -> str:
  zone_terms = zone.split("-")
  return zone_terms[0] + "-" + zone_terms[1]


# Compute Engine zones look like `europe-west4-b`; regions like `europe-west4`.
_ZONE_PATTERN = re.compile(r"^[a-z]+-[a-z]+\d+-[a-z]$")


def is_zone(location: str) -> bool:
  """Whether `location` is a Compute Engine zone (rather than a region)."""
  return bool(location) and _ZONE_PATTERN.match(location) is not None


@task.sensor(poke_interval=3, timeout=3600, mode="reschedule")
def wait_for_workload_reach_step(
    project_id: str,
    region: str,
    cluster_name: str,
    workload_id: str,
    expect_reach_to_step: str,
    namespace: str = "default",
) -> bool:
  """
  Watch any given training pod, check the given step is already reach before
  deleting a node
  """
  core_api = get_core_api_client(project_id, region, cluster_name)
  pods = list_workload_pods(
      core_api,
      workload_id,
      workload_kind=WorkloadKind.JOBSET,
      namespace=namespace,
  )

  if not pods.items:
    logging.info("No pods found for workload selector: %s.", workload_id)
    return False

  pods_by_phase = group_pods_by_phase(pods)

  # Report a dead pod before waiting on the others: a Pending peer must not
  # keep the sensor polling until its timeout when the workload has already
  # failed.
  if pods_by_phase.failed:
    # Don't keep retrying if the pod has failed
    raise AirflowFailException(
        f"Bad pod phase: Failed ({len(pods_by_phase.failed)} of"
        f" {len(pods.items)} pod(s))"
    )
  if pods_by_phase.unknown:
    raise RuntimeError(
        f"Bad pod phase: {pods_by_phase.unknown[0].status.phase}"
    )

  if pods_by_phase.pending:
    logging.info("Some of the pods is still pending. Waiting to start")
    return False

  if len(pods_by_phase.running) == len(pods.items):
    # Pick last one running pod
    pod = pods_by_phase.running[-1]
    current_step = _latest_completed_step(core_api, pod)
    if current_step is not None and current_step >= int(expect_reach_to_step):
      logging.info(
          "Reached to the expected step %s. Current step is %s.",
          expect_reach_to_step,
          current_step,
      )
      return True

  logging.info("Waiting for reaching expected step %s.", expect_reach_to_step)

  return False


# Trailing log lines scanned for the latest `completed step:` marker on each
# poll. MaxText logs one marker per step, so this spans the chatty stretches
# around checkpoint saves; the full log is only read if the tail has none.
STEP_LOG_TAIL_LINES = 1000
_COMPLETED_STEP_PATTERN = re.compile(r"completed step: (\d+)")


def _latest_completed_step(
    core_api: kubernetes.client.CoreV1Api, pod: kubernetes.client.V1Pod
) -> Optional[int]:
  """Returns the last step `pod` logged as completed, or None if none yet.

  The sensor polls every few seconds, so this reads only the tail of the log
  rather than the whole log each time, falling back to the full log when the
  tail holds no step marker.
  """
  for tail_lines in (STEP_LOG_TAIL_LINES, None):
    log_kwargs = {} if tail_lines is None else {"tail_lines": tail_lines}
    logs = core_api.read_namespaced_pod_log(
        name=pod.metadata.name, namespace=pod.metadata.namespace, **log_kwargs
    )
    completed_step_matches = _COMPLETED_STEP_PATTERN.findall(logs)
    if completed_step_matches:
      return int(completed_step_matches[-1])
  return None


# Workload pod names are `<workload>-slice-job-<slice>-<index>-<hash>` on XPK
# and `<workload>-main-job-<slice>-<index>-<hash>` on gcluster.
_WORKLOAD_POD_NAME_PATTERN = re.compile(r"-(?:slice|main)-job-(\d+)-(\d+)-\w+")


def extract_numbers(pod_name: str) -> Tuple[int, int]:
  """Extract slice and pod numbers from pod name."""
  match = _WORKLOAD_POD_NAME_PATTERN.search(pod_name)
  if match:
    return int(match.group(1)), int(match.group(2))
  return (0, 0)


def _find_target_pod_node(
    project_id: str,
    region: str,
    cluster_name: str,
    workload_id: str,
    last_node: bool = False,
    namespace: str = "default",
    cluster_location: Optional[str] = None,
) -> str:
  """find the node name for the workload.

  Args:
    cluster_location: The location the caller addressed the cluster by. Used
      as the node's zone only if the node carries no zone label and the
      location is itself a zone (zonal cluster); a region is never used.
  """
  core_api = get_core_api_client(project_id, region, cluster_name)
  pods = list_workload_pods(
      core_api,
      workload_id,
      workload_kind=WorkloadKind.JOBSET,
      namespace=namespace,
  )

  pod_node_pairs = [
      (pod.metadata.name, pod.spec.node_name)
      for pod in pods.items
      if pod.status.phase == "Running"
      and _WORKLOAD_POD_NAME_PATTERN.search(pod.metadata.name)
  ]
  if not pod_node_pairs:
    raise AirflowFailException(
        f"No running pods found for workload {workload_id} matching pattern"
        f" {_WORKLOAD_POD_NAME_PATTERN.pattern}."
    )

  # Find the pod with the highest slice and pod numbers.
  # Sort by slice number, then by pod number, and get the last (highest) one
  sorted_pairs = sorted(pod_node_pairs, key=lambda x: extract_numbers(x[0]))
  target_pod, target_node = sorted_pairs[0]
  if last_node:
    target_pod, target_node = sorted_pairs[-1]

  # The node's own topology label is the authoritative source for its zone.
  # The cluster location is only a substitute when it is itself a zone: for a
  # regional cluster it is a region (gcluster clusters carry a region in their
  # zone field), which Compute Engine rejects, so in that case fail rather
  # than guess.
  node = core_api.read_node(name=target_node)
  labels = (node.metadata.labels or {}) if node.metadata else {}
  target_zone = labels.get("topology.kubernetes.io/zone") or labels.get(
      "failure-domain.beta.kubernetes.io/zone"
  )
  if not target_zone and cluster_location and is_zone(cluster_location):
    logging.warning(
        "Node %s (pod %s) has no zone label; using the zonal cluster"
        " location %s.",
        target_node,
        target_pod,
        cluster_location,
    )
    target_zone = cluster_location
  if not target_zone:
    raise AirflowFailException(
        f"Node {target_node} (pod {target_pod}) has no zone label and the"
        f" cluster location {cluster_location!r} is not a zone; refusing to"
        " delete without a verified zone."
    )

  logging.info("Identified Pod for node deletion:")
  logging.info(f"  Pod Name:   {target_pod}")
  logging.info(f"  Node Name:  {target_node}")
  logging.info(f"  Node Zone:  {target_zone}")
  logging.info("-" * 72)

  delete_info = {
      "pod": target_pod,
      "node": target_node,
      "zone": target_zone,
  }
  return delete_info


# Upper bound on how long `delete_node` waits for Compute Engine to finish
# deleting the instance. Node deletion normally completes within minutes.
NODE_DELETE_TIMEOUT_SECONDS = 600


@task
def delete_node(
    cluster_name: str,
    workload_id: str,
    zone: str,
    project: str,
    dry_run: bool = False,
    last_node: bool = False,
    namespace: str = "default",
) -> None:
  """Deletes one of the workload's nodes and waits for the deletion to finish.

  `zone` is the location the cluster is addressed by. It is a region for
  gcluster clusters, so the instance zone comes from the node's own label and
  `zone` is only used as a fallback when it is itself a zone.
  """
  delete_info = _find_target_pod_node(
      project,
      zone_to_region(zone),
      cluster_name,
      workload_id,
      last_node,
      namespace=namespace,
      cluster_location=zone,
  )
  node_name = delete_info["node"]
  node_zone = delete_info["zone"]
  # Delete the specified compute instance.
  if dry_run:
    logging.info(
        f"DRY RUN: Would delete node: {node_name}"
        f"in zone: {node_zone} (project: {project})"
    )
    return

  logging.info(f"Proceeding to delete node: {node_name}")
  try:
    # Initialize the Compute Engine client
    instances_client = compute_v1.InstancesClient()

    # Delete the instance
    operation = instances_client.delete(
        project=project, zone=node_zone, instance=node_name
    )
    logging.info(f"Deletion operation started for node: {node_name}")
    logging.info(f"Operation: {operation.name}")

    # `delete` only submits a long-running operation. Wait for it so the
    # interruption flow does not continue with the node still alive, and
    # surface a failed deletion instead of reporting success.
    operation.result(timeout=NODE_DELETE_TIMEOUT_SECONDS)
    if operation.error_code:
      raise AirflowFailException(
          f"Deleting node {node_name} failed: [{operation.error_code}]"
          f" {operation.error_message}"
      )
    for warning in getattr(operation, "warnings", None) or []:
      logging.warning(
          f"Deleting node {node_name}: {warning.code}: {warning.message}"
      )
    logging.info(f"Deleted node: {node_name}")
  except Exception:
    logging.error(f"Error deleting node {node_name}")
    raise
