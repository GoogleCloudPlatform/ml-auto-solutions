"""
A DAG to run MaxText multi-tier checkpointing with replicator enabled
validates the local checkpoints are replicated (copy) to bucket
with HNS (Hierarchical Namespace)
"""

import datetime

from airflow import models
from airflow.utils.trigger_rule import TriggerRule

from dags import composer_env
from dags.common import test_owner
from dags.common.vm_resource import GkeClusters
from dags.multipod.configs import gke_config
from dags.orbax.util import checkpoint_util
from dags.orbax.util import test_config_util
from dags.orbax.util import validation_util
from xlml.utils.gke import zone_to_region


SCHEDULE = "30 12 * * *" if composer_env.is_prod_env() else None
DAG_TEST_NAME = "maxtext_mtc_orbax_save_gcs"


with models.DAG(
    dag_id=DAG_TEST_NAME,
    start_date=datetime.datetime(2025, 6, 30),
    schedule_interval=SCHEDULE,
    catchup=False,
    tags=[
        "multipod_team",
        "maxtext",
        "multitier_checkpointing",
        "nightly",
        "orbax",
        "TPU",
        "v5p-128",
    ],
    description=(
        "DAG that verifies the orbax multi-tier checkpointing saving"
        " functionality with replicator to GCS bucket"
    ),
    doc_md="""
      # Multi-tier Checkpoint Validation DAG

      ### Description
      This DAG (Directed Acyclic Graph) automates the process of validating
      checkpoint saving when using **Multi-tier Checkpoint** features.
      The flag that controls the behaviour of using MTC is **user_replicatior**.
      Also the steps flag controls how many steps the job will run.

      ### Prerequisites
      To run this test, you need an existing cluster with the Multi-tier
      Checkpointing configuration enabled, as well as a bucket with HNS
      (Hierarchical Namespace) enabled.

      ### Procedures
      1.  **Apply Configuration:** A Checkpoint Configuration YAML file is
      applied to the cluster, enabling Multi-tier Checkpoint (MTC) features.
      2.  **Run Maxtext Jobsets:** The DAG runs a Maxtext jobset.
      3.  **Validate Checkpoints:** The DAG validates that **local checkpoints**
      are being saved correctly in the `local/` directory.
      4.  The DAG validates that **GCS checkpoints** are being saved correctly
      in the `GCS bucket` by checking the replicator logs.
    """,
    concurrency=2,
) as dag:
  checkpointing = test_config_util.Checkpointing(
      name="mtc", enable_multi_tier_checkpointing=True
  )
  test_configs = [
      test_config_util.TestConfig(
          cluster=GkeClusters.TPU_V5P_BODABORG_NAP_CLUSTER.override(
              core_count=128
          ),
          machine_type="ct5p-hightpu-4t",
          accelerator="v5p-128",
          slices=[2],
          model_name="llama3.1-8b",
          short_id="max-sv-gcs",
          multi_tier_checkpointing_backup_interval_minutes=1,
          steps=200,
          checkpoint_period=300,
          local_checkpoint_period=20,
          base_dir=test_config_util.DEFAULT_BUCKET,
      ),
  ]
  for mode, image in test_config_util.DOCKER_IMAGES:
    for test_config in test_configs:
      for slice_num in test_config.slices:
        # We conditionally set the trigger_rule on the first task.
        # If first task group failed the next one can execute.
        wait_delete_cpc = checkpoint_util.wait_for_cpc_deletion.override(
            trigger_rule=TriggerRule.ALL_DONE
        )(test_config.cpc_config)
        apply_cpc = checkpoint_util.apply_cpc(test_config.cpc_config)

        # Generate consistent run name.
        run_name = validation_util.generate_run_name(
            short_id=test_config.short_id,
            checkpointing_type=checkpointing.name,
            slice_number=slice_num,
            accelerator=test_config.accelerator,
        )

        workload_command = test_config.generate_workload_command(
            checkpoint_dir=test_config_util.DEFAULT_RAM_DISK,
            run_name=run_name,
            slice_num=slice_num,
            out_folder="maxtext_mtc_orbax_save_gcs",
            enable_multi_tier_checkpointing=(
                checkpointing.enable_multi_tier_checkpointing
            ),
        )

        start_time = validation_util.generate_timestamp()

        maxtext_chkpt_run_test = gke_config.get_gke_config(
            use_gcluster=True,
            num_slices=slice_num,
            cluster=test_config.cluster,
            time_out_in_min=60,
            test_name=f"{test_config.short_id}-mtc",
            run_model_cmds=workload_command,
            docker_image=image.value,
            test_owner=test_owner.CAMILO_Q,
            ramdisk_directory=test_config_util.DEFAULT_RAM_DISK,
            mtc_enabled=True,
            max_restart=15,
            priority="medium",
        ).run(skip_post_process=True)

        steps_to_validate = test_config.generate_step_to_validate(is_local=True)

        end_time = validation_util.generate_timestamp()

        validate_steps = validation_util.validate_checkpoint_at_steps_are_saved(
            project_id=test_config.cluster.project,
            location=zone_to_region(test_config.cluster.zone),
            cluster_name=test_config.cluster.name,
            ram_disk=test_config_util.DEFAULT_RAM_DISK,
            start_time=start_time,
            end_time=end_time,
            steps_to_validate=steps_to_validate,
        )

        validate_gcs_bucket = validation_util.validate_log_with_gcs(
            project_id=test_config.cluster.project,
            location=zone_to_region(test_config.cluster.zone),
            cluster_name=test_config.cluster.name,
            text_filter="Successful: backup for step",
            namespace="gke-managed-checkpointing",
            container_name="replication-worker",
            pod_pattern="multitier-driver",
            start_time=start_time,
            end_time=end_time,
            checkpoint_dir=f"{test_config_util.DEFAULT_BUCKET}/{run_name}",
        )

        # Final CPC cleanup to ensure symmetric start/end
        wait_delete_cpc_final = checkpoint_util.wait_for_cpc_deletion.override(
            trigger_rule=TriggerRule.ALL_DONE,
            task_id="wait_delete_cpc_final",
        )(test_config.cpc_config).as_teardown(setups=apply_cpc)

        # Airflow uses >> for task chaining, which is pointless for pylint.
        # pylint: disable=pointless-statement
        (
            wait_delete_cpc
            >> apply_cpc
            >> run_name
            >> start_time
            >> maxtext_chkpt_run_test
            >> end_time
            >> validate_steps
            >> validate_gcs_bucket
            >> wait_delete_cpc_final
        )
        # pylint: enable=pointless-statement
