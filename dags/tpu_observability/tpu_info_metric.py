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
"""Metric verification strategies for the tpu-info CLI tool."""

import enum
import logging
import textwrap
from abc import ABC, abstractmethod
from typing import Any

from airflow.exceptions import AirflowException
from google.cloud import monitoring_v3
from google.cloud.monitoring_v3 import types as monitoring_types

from dags.tpu_observability.utils import tpu_info_util as tpu_info
from xlml.utils.gcp_util import (
    list_time_series,
    query_time_series,
)
from xlml.utils.time_util import TimeUtil


class _Percentiles(enum.Enum):
  P50 = 50
  P90 = 90
  P95 = 95
  P999 = 99.9


class BaseMetricStrategy(ABC):
  """Abstract Base Class (Interface) for a metric verification strategy.

  It defines the contract that all concrete metric strategies must follow.
  """

  metric_name: str
  tpu_info_metric_name: str
  dag_id_suffix: str
  tolerance_percent: float = 3.0
  # The number of tpu-info readings to average, and the seconds between them.
  # A single reading by default.
  tpu_info_samples: int = 1
  tpu_info_sample_interval_seconds: int = 0

  @abstractmethod
  def list_or_query_metric(
      self,
      project_id: str,
      cluster_name: str,
      pod_name: str,
      start_time: TimeUtil,
      end_time: TimeUtil,
  ) -> list[monitoring_types.TimeSeries]:
    """Fetches metric data from Cloud Monitoring via ListTimeSeries or MQL."""
    pass

  @abstractmethod
  def parse_from_monitoring(
      self, time_series_data: list[monitoring_types.TimeSeries], **kwargs
  ) -> list[float]:
    """Parses the desired value from a list of TimeSeries objects."""
    pass

  @abstractmethod
  def parse_from_tpu_info(self, rows: tpu_info.MetricRows) -> list[float]:
    """Parses the values to compare from the JSON rows tpu-info reports.

    Args:
      rows: The rows of `tpu_info_metric_name` in the output of `tpu-info
        query --format json`.

    Returns:
      The values in the same order as `parse_from_monitoring` returns them.
    """
    pass


class _BaseSimplePointStrategy(BaseMetricStrategy):
  """Base strategy for parsing single numeric data points from Cloud Monitoring.

  This abstract base class encapsulates the common logic for processing metrics
  that consist of scalar values (int64 or double). It handles iterating through
  time series, extracting the value from the latest point (or the average of
  the latest `monitoring_points_to_average` points), type checking,
  and formatting the final output. On the tpu-info side, each row of the metric
  holds one value under `_tpu_info_value_key`, identified by `_tpu_info_id_key`.
  """

  _tpu_info_id_key: str
  _tpu_info_value_key: str
  # The number of the latest Cloud Monitoring points to average for each chip.
  # The latest point only by default.
  monitoring_points_to_average: int = 1

  def _process_value(self, raw_value: int | float) -> float:
    """(Optional) Processes the extracted raw value.

    Default behavior: Simply converts it to float.

    Args:
      raw_value: The raw value extracted from the monitoring data.

    Returns:
      The processed value as a float.
    """
    return float(raw_value)

  def list_or_query_metric(
      self,
      project_id: str,
      cluster_name: str,
      pod_name: str,
      start_time: TimeUtil,
      end_time: TimeUtil,
  ) -> list[monitoring_types.TimeSeries]:
    filter_string = [
        f'metric.type = "{self.metric_name}"',
        f'resource.labels.cluster_name = "{cluster_name}"',
        f'resource.labels.pod_name = "{pod_name}"',
    ]

    return list_time_series(
        project_id=project_id,
        filter_str=" AND ".join(filter_string),
        start_time=start_time,
        end_time=end_time,
        view=monitoring_types.ListTimeSeriesRequest.TimeSeriesView.FULL,
    )

  def parse_from_monitoring(
      self, time_series_data: list[monitoring_types.TimeSeries]
  ) -> list[float]:
    """Parses raw time series data into a sorted list of float values.

    This method iterates through the provided time series, averages the
    `monitoring_points_to_average` most recent data points (the points are
    ordered from the newest, so 1 takes index 0 only), and handles type
    conversion for both `int64` and `double` value types.

    The results are collected into a map keyed by 'accelerator_id' and then
    returned as a list, sorted by the numeric suffix of the accelerator ID
    (e.g., ensuring 'chip-10' comes after 'chip-2').

    Args:
      time_series_data: A list of TimeSeries objects returned from the
        Cloud Monitoring API.

    Returns:
      A list of processed metric values (floats rounded to 2 decimal places),
      ordered by the accelerator ID.

    Raises:
      AirflowException: If the metric value type is neither 'int64_value' nor
        'double_value'.
    """
    metric_values = {}

    for ts in time_series_data:
      if not ts.points:
        continue

      accelerator_id = ts.metric.labels["accelerator_id"]
      points = list(ts.points)
      if self.monitoring_points_to_average > 1:
        # Drop the oldest points while they are zero, i.e. from before the
        # workload started, so that they do not pull the average down.
        while len(points) > 1 and self._raw_value(points[-1]) == 0:
          points.pop()
      values = [
          self._process_value(self._raw_value(point))
          for point in points[: self.monitoring_points_to_average]
      ]
      metric_values[accelerator_id] = round(sum(values) / len(values), 2)

    return [
        metric_values[key]
        for key in sorted(
            metric_values.keys(), key=lambda x: int(x.split("-")[-1])
        )
    ]

  def _raw_value(self, point: monitoring_types.Point) -> int | float:
    """Returns the int64 or double value of a Cloud Monitoring point."""
    match monitoring_v3.TypedValue.pb(point.value).WhichOneof("value"):
      case "int64_value":
        return point.value.int64_value
      case "double_value":
        return point.value.double_value
      case _:
        raise AirflowException(
            f"Unexpected metric value type of {self.metric_name}"
        )

  def parse_from_tpu_info(self, rows: tpu_info.MetricRows) -> list[float]:
    """Parses one value per device or core from the tpu-info JSON rows.

    The values are read from `_tpu_info_value_key`, ordered by
    `_tpu_info_id_key`, and go through `_process_value` and the 2-decimal
    rounding the same way as the values from Cloud Monitoring.

    Args:
      rows: The rows of `tpu_info_metric_name` reported by tpu-info.

    Returns:
      The processed values, ordered by device or core ID.
    """
    return [
        round(self._process_value(row[self._tpu_info_value_key]), 2)
        for row in sorted(rows, key=lambda row: row[self._tpu_info_id_key])
    ]


class _BaseDistributionStrategy(BaseMetricStrategy):
  """Base strategy for parsing distribution (histogram) data and calculating
  percentiles.

  This abstract base class handles the common logic for processing metrics
  represented as distributions in Cloud Monitoring. It calculates specific
  percentiles (e.g., P50, P99) from the raw histogram data and reads the
  corresponding percentile values from the tpu-info JSON output, where each row
  holds the percentiles (p50, p90, p95, p999) of one transfer size.
  """

  _monitoring_group_by_label: str
  _tpu_info_group_by_key = "transfer_size"
  percentiles_to_check = list(_Percentiles)
  uses_mql = True

  def list_or_query_metric(
      self,
      project_id: str,
      cluster_name: str,
      pod_name: str,
      start_time: TimeUtil,
      end_time: TimeUtil,
  ) -> list[monitoring_types.TimeSeries]:
    aggregators = []
    for p in self.percentiles_to_check:
      aggregators.append(f"{p.name}: percentile(val(), {p.value})")

    aggregator_str = ",\n        ".join(aggregators)
    target_group_label = f"metric.{self._monitoring_group_by_label}"

    query = textwrap.dedent(
        f"""
        fetch k8s_container
        | metric '{self.metric_name}'
        | filter (
            resource.cluster_name == '{cluster_name}'
            && resource.pod_name == '{pod_name}'
        )
        | within {start_time.to_mql_string()}, {end_time.to_mql_string()}
        | align delta(1m)
        | every 1m
        | group_by [resource.pod_name, {target_group_label}],
            [{aggregator_str}]
        """
    ).strip()

    logging.info("Executing MQL Query:\n%s", query)
    return query_time_series(project_id, query)

  def parse_from_monitoring(
      self, time_series_data: list[monitoring_types.TimeSeries]
  ) -> list[float]:
    """Parses distribution data from Monitoring and calculates requested
    percentiles.

    This method iterates through time series data, extracting distribution
    values (count, bucket bounds, bucket counts). It groups these distributions
    by a specific label (defined in subclasses) and calculates the target
    percentiles for each group using the histogram data.

    Args:
      time_series_data: A list of TimeSeries objects containing distribution
      data.

    Returns:
      A flattened list of calculated percentile values (floats). The list is
      ordered first by the sorted group key, and then by the sorted percentiles
      for each group.
    """

    if not time_series_data:
      return []

    parsed_data = {}

    for ts_data in time_series_data:
      if len(ts_data.label_values) < 2:
        continue

      group_key_value = ts_data.label_values[1].string_value

      if not ts_data.point_data:
        continue

      latest_point = ts_data.point_data[0]

      parsed_data[group_key_value] = {}

      for idx, p in enumerate(self.percentiles_to_check):
        val = latest_point.values[idx].double_value
        parsed_data[group_key_value][p.name] = val

    monitoring_values = []
    for group_key in sorted(parsed_data.keys()):
      for p in self.percentiles_to_check:
        monitoring_values.append(parsed_data[group_key][p.name])

    return monitoring_values

  def parse_from_tpu_info(self, rows: tpu_info.MetricRows) -> list[float]:
    """Parses the pre-calculated percentile values from the tpu-info JSON rows.

    Args:
      rows: The rows of `tpu_info_metric_name` reported by tpu-info.

    Returns:
      A flattened list of percentile values (floats, rounded to 2 decimal
      places). The list is ordered first by the sorted group key, and then by
      the sorted percentiles for each group.
    """
    rows_by_group = {
        row[self._tpu_info_group_by_key]: row
        for row in rows
        if row.get(self._tpu_info_group_by_key)
    }

    return [
        round(float(rows_by_group[group_value][p.name.lower()]), 2)
        for group_value in sorted(rows_by_group.keys())
        for p in self.percentiles_to_check
    ]


class MemoryUsedStrategy(_BaseSimplePointStrategy):
  """Strategy for verifying Used HBM Memory."""

  metric_name = "kubernetes.io/container/accelerator/memory_used"
  tpu_info_metric_name = "hbm_usage"
  dag_id_suffix = "memory_used"
  tolerance_percent = 1.0
  _monitoring_value_type_key = "int64_value"
  _tpu_info_id_key = "device_id"
  _tpu_info_value_key = "memory_usage"

  def _process_value(self, raw_value: Any) -> float:
    return raw_value / (1024**3)


class MemoryTotalStrategy(_BaseSimplePointStrategy):
  """Strategy for verifying Total HBM Memory."""

  metric_name = "kubernetes.io/container/accelerator/memory_total"
  tpu_info_metric_name = "hbm_usage"
  dag_id_suffix = "memory_total"
  tolerance_percent = 0.0
  _monitoring_value_type_key = "int64_value"
  _tpu_info_id_key = "device_id"
  _tpu_info_value_key = "total_memory"

  def _process_value(self, raw_value: Any) -> float:
    return raw_value / (1024**3)


class DutyCycleStrategy(_BaseSimplePointStrategy):
  """Strategy for verifying Duty Cycle."""

  metric_name = "kubernetes.io/container/accelerator/duty_cycle"
  tpu_info_metric_name = "duty_cycle_percent"
  dag_id_suffix = "duty_cycle"
  tolerance_percent = 1.0
  _monitoring_value_type_key = "int64_value"
  _tpu_info_id_key = "device_id"
  _tpu_info_value_key = "duty_cycle_pct"


class TensorcoreUtilizationStrategy(_BaseSimplePointStrategy):
  """Strategy for verifying TensorCore Utilization.

  The utilization of the test workload is low (about 11%) and moves by more
  than the tolerance from one moment to the next, so a single tpu-info reading
  and the latest per-minute Cloud Monitoring point, taken at different
  moments, often differ by more than 15%. Both sides are averaged instead:
  tpu-info over several readings, and Cloud Monitoring over its latest points,
  so that the check compares the utilization of the last few minutes. Like the
  other tolerances in this file, the tolerance and the sample counts come from
  observed runs, not from a specification.
  """

  metric_name = "kubernetes.io/container/accelerator/tensorcore_utilization"
  tpu_info_metric_name = "tensorcore_utilization"
  dag_id_suffix = "tensorcore_utilization"
  tolerance_percent = 15.0
  tpu_info_samples = 5
  tpu_info_sample_interval_seconds = 10
  monitoring_points_to_average = 3
  _monitoring_value_type_key = "double_value"
  _tpu_info_id_key = "core_id"
  _tpu_info_value_key = "utilization"


class BufferTransferLatencyStrategy(_BaseDistributionStrategy):
  """Strategy for verifying Buffer Transfer Latency from distribution data."""

  metric_name = (
      "kubernetes.io/container/multislice/network/dcn_transfer_latencies"
  )
  tpu_info_metric_name = "buffer_transfer_latency"
  dag_id_suffix = "buffer_transfer_latency"
  tolerance_percent = 3.0
  _monitoring_group_by_label = "buffer_size"


class HostToDeviceTransferLatenciesStrategy(_BaseDistributionStrategy):
  """Strategy for verifying Host to Device Transfer Latency from distribution
  data."""

  metric_name = (
      "kubernetes.io/container/multislice/accelerator/"
      "host_to_device_transfer_latencies"
  )
  tpu_info_metric_name = "host_to_device_transfer_latency"
  dag_id_suffix = "host_to_device_transfer_latency"
  tolerance_percent = 3.0
  _monitoring_group_by_label = "buffer_size"


class DeviceToHostTransferLatenciesStrategy(_BaseDistributionStrategy):
  """
  Strategy for verifying Device to Host Transfer Latency from distribution data.
  """

  metric_name = (
      "kubernetes.io/container/multislice/accelerator/"
      "device_to_host_transfer_latencies"
  )
  tpu_info_metric_name = "device_to_host_transfer_latency"
  dag_id_suffix = "device_to_host_transfer_latency"
  tolerance_percent = 3.0
  _monitoring_group_by_label = "buffer_size"


class CollectiveEndToEndLatencyLatenciesStrategy(_BaseDistributionStrategy):
  """
  Strategy for verifying Collective End to End Latency from distribution data.
  """

  metric_name = (
      "kubernetes.io/container/multislice/network/"
      "collective_end_to_end_latencies"
  )
  tpu_info_metric_name = "collective_e2e_latency"
  dag_id_suffix = "collective_e2e_latency"
  tolerance_percent = 3.0
  _monitoring_group_by_label = "collective_type"

  def parse_from_tpu_info(self, rows: tpu_info.MetricRows) -> list[float]:
    # tpu-info reports no collective type (e.g., ALL_GATHER / ALL_REDUCE) for
    # this metric, which prevents us from explicitly filtering and
    # distinguishing the two different operations.
    #
    # As a temporary solution, we are fetching the values based on the
    # transfer size (e.g., '16MB+') and the position of the row.
    # TODO: b/454457878 - This logic must be updated to filter on the
    # collective type as soon as tpu-info reports it, to ensure correctness.
    rows_by_name = {
        f"{row[self._tpu_info_group_by_key]}({i})": row
        for i, row in enumerate(rows)
        if row.get(self._tpu_info_group_by_key)
    }

    return [
        round(float(rows_by_name[name][p.name.lower()]), 2)
        for name in sorted(rows_by_name.keys())
        for p in self.percentiles_to_check
    ]


ALL_METRIC_STRATEGIES = [
    MemoryUsedStrategy(),
    MemoryTotalStrategy(),
    DutyCycleStrategy(),
    TensorcoreUtilizationStrategy(),
    # TODO(b/481177412): Re-enable and validate latency metrics.
    # Current Monitoring API aggregation differs from tpu-info, making it
    # unsuitable as a Source of Truth. Investigation for a valid verification
    # method is ongoing.
    # BufferTransferLatencyStrategy(),
    # HostToDeviceTransferLatenciesStrategy(),
    # DeviceToHostTransferLatenciesStrategy(),
    # CollectiveEndToEndLatencyLatenciesStrategy(),
]
