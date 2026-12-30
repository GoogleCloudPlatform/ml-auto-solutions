"""Utilities for running the 'tpu-info' command with JSON output."""

import json
from typing import Any

# The rows tpu-info reports for one metric, e.g.
# [{"device_id": 0, "duty_cycle_pct": 100.0}, ...].
MetricRows = list[dict[str, Any]]

DASHBOARD_COMMAND = "tpu-info dashboard --format json"
VERSION_COMMAND = "tpu-info --version --format json"


def query_command(metric_names: list[str]) -> str:
  """Returns the tpu-info command that prints the given metrics as JSON."""
  return f"tpu-info query --format json --metric {','.join(metric_names)}"


def parse_version(output: str) -> dict[str, Any]:
  """Parses the output of VERSION_COMMAND.

  Args:
    output: The standard output of VERSION_COMMAND.

  Returns:
    The version info, e.g. {"tpu_info_version": "1.0.0", "libtpu_version":
    "0.0.55", "accelerator_type": "v6e"}.

  Raises:
    ValueError: If the output is not JSON.
  """
  return _load_json(output)


def parse_dashboard(output: str) -> dict[str, Any]:
  """Parses the output of DASHBOARD_COMMAND.

  Args:
    output: The standard output of DASHBOARD_COMMAND.

  Returns:
    The dashboard, e.g. {"tpu_info_version": "1.0.0", "devices": [{
    "device_id": 0, "device_path": "/dev/vfio/0", "memory_used_bytes": ...,
    "memory_total_bytes": ..., "duty_cycle_pct": ...,
    "hbm_bandwidth_util_pct": ..., "process": {"pid": ..., "name": ...}},
    ...]}.

  Raises:
    ValueError: If the output is not JSON or reports no devices.
  """
  dashboard = _load_json(output)
  if not dashboard.get("devices"):
    raise ValueError(f"tpu-info dashboard reported no devices:\n{output}")
  return dashboard


def parse_query(output: str, metric_names: list[str]) -> dict[str, MetricRows]:
  """Parses the output of query_command(metric_names).

  tpu-info reports a metric it cannot read as an "ERROR: ..." string in place
  of its rows.

  Args:
    output: The standard output of query_command(metric_names).
    metric_names: The metrics that were queried.

  Returns:
    The rows of each queried metric, keyed by metric name.

  Raises:
    ValueError: If the output is not JSON, or a queried metric is missing,
      reported as an error, or has no rows.
  """
  metrics = _load_json(output).get("metrics", {})
  rows_by_metric = {}
  for name in metric_names:
    rows = metrics.get(name)
    if isinstance(rows, str):
      raise ValueError(
          f"tpu-info reported an error for metric {name!r}: {rows}"
      )
    if not rows:
      raise ValueError(f"tpu-info returned no rows for metric {name!r}")
    rows_by_metric[name] = rows
  return rows_by_metric


def _load_json(output: str) -> dict[str, Any]:
  try:
    return json.loads(output)
  except json.JSONDecodeError as e:
    raise ValueError(f"tpu-info output is not JSON:\n{output}") from e
