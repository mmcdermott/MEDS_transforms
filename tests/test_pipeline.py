"""Tests a multi-stage pre-processing pipeline via the Runner utility. Only checks final outputs.

In this test, the following stages are run:
  - filter_subjects
  - add_time_derived_measurements
  - fit_outlier_detection
  - occlude_outliers
  - fit_normalization
  - fit_vocabulary_indices
  - normalization

The stage configuration arguments will be as given in the yaml block below:
"""

import subprocess
import tempfile
import time
from pathlib import Path

import pytest
from filelock import FileLock

from MEDS_transforms.pytest_plugin import pipeline_tester

PIPELINE_YAML = """
input_dir: {input_dir}
output_dir: {output_dir}

description: "A test pipeline for the MEDS-transforms pipeline runner."

stages:
  - filter_subjects:
      min_events_per_subject: 5
  - add_time_derived_measurements:
      age:
        DOB_code: "MEDS_BIRTH"
        age_code: "AGE"
        age_unit: "years"
      time_of_day:
        time_of_day_code: "TIME_OF_DAY"
        endpoints: [6, 12, 18, 24]
  - fit_outlier_detection:
      _base_stage: "aggregate_code_metadata"
      aggregations:
        - "values/n_occurrences"
        - "values/sum"
        - "values/sum_sqd"
  - occlude_outliers:
      stddev_cutoff: 1
  - fit_normalization:
      _base_stage: "aggregate_code_metadata"
      aggregations:
        - "code/n_occurrences"
        - "code/n_subjects"
        - "values/n_occurrences"
        - "values/sum"
        - "values/sum_sqd"
  - fit_vocabulary_indices
  - normalization
"""

STAGE_SCENARIO_SEQUENCE = [
    "filter_subjects",
    "add_time_derived_measurements/in_example_pipeline",
    "aggregate_code_metadata/in_example_pipeline/fit_outlier_detection",
    "occlude_outliers/in_example_pipeline",
    "aggregate_code_metadata/in_example_pipeline/fit_normalization",
    "fit_vocabulary_indices/in_example_pipeline",
    "normalization/in_example_pipeline",
]


# Normally, you wouldn't need to specify all of these scripts, but in testing with local scripts we need to
# specify them all as they need to point to their python paths.
PARALLEL_STAGE_RUNNER_YAML = """
parallelize:
  n_workers: 2
  launcher: "joblib"
"""


def test_example_pipeline():
    pipeline_tester(PIPELINE_YAML, None, STAGE_SCENARIO_SEQUENCE)


def _run_twice_concurrently(cmd, **kwargs) -> subprocess.CompletedProcess:
    """Launch the same pipeline command twice at once, as a user re-launching it to add workers would."""
    procs = [subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE) for _ in range(2)]
    outs = [proc.communicate() for proc in procs]
    returncode = next((proc.returncode for proc in procs if proc.returncode != 0), 0)
    return subprocess.CompletedProcess(
        cmd, returncode, stdout=b"\n".join(o for o, _ in outs), stderr=b"\n".join(e for _, e in outs)
    )


def test_example_pipeline_concurrent_launches():
    """Two launches of the same pipeline share its work, and both finish only once every stage is done."""
    pipeline_tester(PIPELINE_YAML, None, STAGE_SCENARIO_SEQUENCE, run_fn=_run_twice_concurrently)


def _interrupt_after_first_reduce_and_relaunch(cmd, **kwargs) -> subprocess.CompletedProcess:
    """Run the pipeline, then relaunch it as if it had been interrupted right after a reduce step wrote.

    Deleting the `.done` markers from ``fit_outlier_detection`` on leaves that stage's reduced metadata in
    place but unrecorded, which is what killing the runner between the reduce and its marker would do.
    """
    first = subprocess.run(cmd, **kwargs)
    if first.returncode != 0:
        return first
    log_dir = Path(cmd[1]).parent / "output" / ".logs"
    stages = ["fit_outlier_detection", "occlude_outliers", "fit_normalization", "fit_vocabulary_indices"]
    for name in [*stages, "normalization", "_all_stages"]:
        (log_dir / f"{name}.done").unlink()
    return subprocess.run(cmd, **kwargs)


def test_example_pipeline_relaunch_after_interrupted_reduce():
    """A relaunch reuses a reduce output its interrupted predecessor wrote, and warns that it did."""
    log = pipeline_tester(
        PIPELINE_YAML, None, STAGE_SCENARIO_SEQUENCE, run_fn=_interrupt_after_first_reduce_and_relaunch
    )
    assert "fit_outlier_detection/metadata/codes.parquet, which already exists, rather than reducing" in log


def _run_while_a_peer_holds_a_shard(cmd, **kwargs) -> subprocess.CompletedProcess:
    """Run the pipeline while a peer, as another launch would, holds a shard's lock and then dies.

    The run must wait for the shard rather than finish the stage without it, then compute it itself once the
    lock is released.
    """
    shard = Path(cmd[1]).parent / "output" / "filter_subjects" / "data" / "train" / "0.parquet"
    shard.parent.mkdir(parents=True)
    peer = FileLock(f"{shard}.lock")
    peer.acquire()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    time.sleep(3)
    still_waiting = proc.poll() is None
    peer.release()
    stdout, stderr = proc.communicate()
    assert still_waiting, "The run finished while a shard it skipped was still locked."
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout=stdout, stderr=stderr)


def test_example_pipeline_waits_for_shards_another_launch_holds():
    """A stage is done only once every shard exists, even those another launch was writing."""
    pipeline_tester(PIPELINE_YAML, None, STAGE_SCENARIO_SEQUENCE, run_fn=_run_while_a_peer_holds_a_shard)


def _run_in_process(cmd, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run([*cmd, "--in_process"], **kwargs)


def test_example_pipeline_in_process():
    """`--in_process` runs every stage in the runner's process and produces the same outputs."""
    pipeline_tester(PIPELINE_YAML, None, STAGE_SCENARIO_SEQUENCE, run_fn=_run_in_process)


def _run_in_process_and_subprocess_concurrently(cmd, **kwargs) -> subprocess.CompletedProcess:
    """Launch the pipeline in process and, at the same time, with a subprocess per stage."""
    procs = [
        subprocess.Popen(c, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        for c in (cmd, [*cmd, "--in_process"])
    ]
    outs = [proc.communicate() for proc in procs]
    returncode = next((proc.returncode for proc in procs if proc.returncode != 0), 0)
    return subprocess.CompletedProcess(
        cmd, returncode, stdout=b"\n".join(o for o, _ in outs), stderr=b"\n".join(e for _, e in outs)
    )


def test_example_pipeline_in_process_shares_work_with_subprocess_launch():
    """An in-process launch and a subprocess launch of the same pipeline can run at once."""
    pipeline_tester(
        PIPELINE_YAML, None, STAGE_SCENARIO_SEQUENCE, run_fn=_run_in_process_and_subprocess_concurrently
    )


MIXED_STAGE_RUNNER_YAML = """
fit_outlier_detection:
  parallelize:
    n_workers: 2
    launcher: "joblib"
"""


@pytest.mark.parallelized
def test_example_pipeline_in_process_launches_parallel_stages_as_subprocesses():
    """Under `--in_process`, a parallelized stage still gets its workers; the rest run in process."""
    log = pipeline_tester(
        PIPELINE_YAML, MIXED_STAGE_RUNNER_YAML, STAGE_SCENARIO_SEQUENCE, run_fn=_run_in_process
    )
    assert "Running stage fit_outlier_detection in a subprocess, as it is parallelized." in log
    assert "Running stage filter_subjects in process" in log
    assert "Running stage filter_subjects in a subprocess" not in log


def _run_in_memory(cmd, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run([*cmd, "--in_memory"], **kwargs)


def test_example_pipeline_in_memory():
    """`--in_memory` produces the same final dataset, keeping no stage's data on disk."""
    pipeline_tester(
        PIPELINE_YAML, None, STAGE_SCENARIO_SEQUENCE, run_fn=_run_in_memory, check_intermediates=False
    )


def test_in_memory_writes_only_the_final_dataset_and_logs():
    from MEDS_transforms.stages.discovery import get_all_registered_stages

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        input_dir, output_dir = root / "input", root / "output"
        input_dir.mkdir()
        get_all_registered_stages()["filter_subjects"].load().test_cases["."].write_for_test(input_dir)
        pipeline_fp = root / "pipeline.yaml"
        pipeline_fp.write_text(PIPELINE_YAML.format(input_dir=input_dir, output_dir=output_dir))

        out = subprocess.run(
            ["MEDS_transform-pipeline", str(pipeline_fp), "--in_memory"], check=False, capture_output=True
        )

        assert out.returncode == 0, f"{out.stdout.decode()}\n{out.stderr.decode()}"
        assert {p.name for p in output_dir.iterdir()} == {".logs", "data", "metadata"}
        assert {p.name for p in (output_dir / ".logs").glob("*.done")} == {"_all_stages.done"}
        assert any((output_dir / "data").rglob("*.parquet"))
        assert not list(output_dir.rglob("*.lock"))


def test_in_memory_rejects_stages_that_need_a_subprocess():
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        pipeline_fp = root / "pipeline.yaml"
        pipeline_fp.write_text(PIPELINE_YAML.format(input_dir=root / "in", output_dir=root / "out"))
        runner_fp = root / "runner.yaml"
        runner_fp.write_text(MIXED_STAGE_RUNNER_YAML)
        out = subprocess.run(
            ["MEDS_transform-pipeline", str(pipeline_fp), "--in_memory", "--stage_runner_fp", str(runner_fp)],
            check=False,
            capture_output=True,
        )
        assert out.returncode != 0
        assert (
            "--in_memory can't run stage fit_outlier_detection, as it is parallelized" in out.stderr.decode()
        )


def test_example_pipeline_cleanup_intermediates():
    """With `cleanup_intermediates=true`, only the pipeline's result and logs remain after the run."""
    from MEDS_transforms.stages.discovery import get_all_registered_stages

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        input_dir, output_dir = root / "input", root / "output"
        input_dir.mkdir()
        get_all_registered_stages()["filter_subjects"].load().test_cases["."].write_for_test(input_dir)
        pipeline_config_path = root / "pipeline_config.yaml"
        pipeline_config_path.write_text(PIPELINE_YAML.format(input_dir=input_dir, output_dir=output_dir))

        cmd = [
            "MEDS_transform-pipeline",
            str(pipeline_config_path),
            "--overrides",
            "cleanup_intermediates=true",
        ]
        out = subprocess.run(cmd, check=False, capture_output=True)

        assert out.returncode == 0, f"Error running pipeline:\n{out.stdout.decode()}\n{out.stderr.decode()}"
        assert {p.name for p in output_dir.iterdir()} == {".logs", "data", "metadata"}
        # Every stage directory is removed with its marker; the published result outlives them.
        done_files = {p.name for p in (output_dir / ".logs").glob("*.done")}
        assert done_files == {"_all_stages.done"}
        assert any((output_dir / "data").rglob("*.parquet"))


@pytest.mark.parallelized
def test_example_pipeline_parallel_stage_runner():
    log_out = pipeline_tester(PIPELINE_YAML, PARALLEL_STAGE_RUNNER_YAML, STAGE_SCENARIO_SEQUENCE)

    assert "Parallelization configuration loaded from stage runner" in log_out, (
        f"Expected parallelization message not found in log output:\n{log_out}"
    )


PIPELINE_YAML_PARALLEL = """
input_dir: {input_dir}
output_dir: {output_dir}

description: "A test pipeline for the MEDS-transforms pipeline runner."

stages:
  - filter_subjects:
      min_events_per_subject: 5
  - add_time_derived_measurements:
      age:
        DOB_code: "MEDS_BIRTH"
        age_code: "AGE"
        age_unit: "years"
      time_of_day:
        time_of_day_code: "TIME_OF_DAY"
        endpoints: [6, 12, 18, 24]
  - fit_outlier_detection:
      _base_stage: "aggregate_code_metadata"
      aggregations:
        - "values/n_occurrences"
        - "values/sum"
        - "values/sum_sqd"
  - occlude_outliers:
      stddev_cutoff: 1
  - fit_normalization:
      _base_stage: "aggregate_code_metadata"
      aggregations:
        - "code/n_occurrences"
        - "code/n_subjects"
        - "values/n_occurrences"
        - "values/sum"
        - "values/sum_sqd"
  - fit_vocabulary_indices
  - normalization

parallelize:
  n_workers: 2
  launcher: "joblib"
"""


@pytest.mark.parallelized
def test_example_pipeline_parallel_pipeline_cfg():
    log_out = pipeline_tester(PIPELINE_YAML_PARALLEL, None, STAGE_SCENARIO_SEQUENCE)
    assert "Parallelization configuration loaded from pipeline config" in log_out, (
        f"Expected parallelization message not found in log output:\n{log_out}"
    )


def test_pipeline_help():
    out = subprocess.run("MEDS_transform-pipeline -h", shell=True, check=True, capture_output=True)
    help_text = out.stdout.decode("utf-8")
    assert "usage:" in help_text.lower()
    assert "pipeline_config_fp" in help_text
    # Pipeline-level config keys should be surfaced in the epilog (see #320).
    assert "Pipeline-level configuration keys" in help_text
    assert "parallelize.n_workers" in help_text
    assert "input_dir" in help_text


def test_stage_help_lists_pipeline_keys():
    """``MEDS_transform-stage -h`` should also surface pipeline-level config keys (see #320)."""
    out = subprocess.run("MEDS_transform-stage -h", shell=True, check=True, capture_output=True)
    help_text = out.stdout.decode("utf-8")
    assert "Pipeline-level configuration keys" in help_text
    assert "parallelize.n_workers" in help_text


def test_pipeline_runner_with_done_file():
    """Test that the pipeline runner does nothing when a global done file is present at the start."""

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        input_dir = root / "input"
        output_dir = root / "output"
        log_dir = output_dir / ".logs"

        global_done_file = log_dir / "_all_stages.done"
        global_done_file.parent.mkdir(parents=True, exist_ok=True)
        global_done_file.touch()

        pipeline_config = PIPELINE_YAML.format(input_dir=input_dir, output_dir=output_dir)

        pipeline_config_path = root / "pipeline_config.yaml"
        with open(pipeline_config_path, "w") as f:
            f.write(pipeline_config)

        # Run the pipeline
        out = subprocess.run(
            f"MEDS_transform-pipeline {pipeline_config_path!s}", shell=True, check=False, capture_output=True
        )

        stdout = out.stdout.decode("utf-8")
        stderr = out.stderr.decode("utf-8")

        assert out.returncode == 0, f"Error running pipeline:\n{stdout}\n{stderr}"

        want_txt = "All stages are already complete. Exiting."

        pipeline_log = log_dir / "pipeline.log"
        assert pipeline_log.exists(), "Pipeline log file does not exist."
        assert pipeline_log.is_file(), "Pipeline log is not a file."
        assert want_txt in pipeline_log.read_text(), "Pipeline log does not contain expected text."


PIPELINE_YAML_NO_OUTPUT = """
input_dir: {input_dir}
output_dir: ???

description: "A test pipeline for the MEDS-transforms pipeline runner."

stages:
  - filter_subjects:
      min_events_per_subject: 5
  - add_time_derived_measurements:
      age:
        DOB_code: "MEDS_BIRTH"
        age_code: "AGE"
        age_unit: "years"
      time_of_day:
        time_of_day_code: "TIME_OF_DAY"
        endpoints: [6, 12, 18, 24]
  - fit_outlier_detection:
      _base_stage: "aggregate_code_metadata"
      aggregations:
        - "values/n_occurrences"
        - "values/sum"
        - "values/sum_sqd"
  - occlude_outliers:
      stddev_cutoff: 1
  - fit_normalization:
      _base_stage: "aggregate_code_metadata"
      aggregations:
        - "code/n_occurrences"
        - "code/n_subjects"
        - "values/n_occurrences"
        - "values/sum"
        - "values/sum_sqd"
  - fit_vocabulary_indices
  - normalization
"""


def test_errors_without_output_dir():
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        input_dir = root / "input"

        pipeline_config = PIPELINE_YAML_NO_OUTPUT.format(input_dir=input_dir)

        pipeline_config_path = root / "pipeline_config.yaml"
        with open(pipeline_config_path, "w") as f:
            f.write(pipeline_config)

        cmd = f"MEDS_transform-pipeline {pipeline_config_path!s}"

        # Run the pipeline
        out = subprocess.run(cmd, shell=True, check=False, capture_output=True)

        stdout = out.stdout.decode("utf-8")
        stderr = out.stderr.decode("utf-8")

        assert out.returncode == 1, f"Pipeline should error but didn't!\n{stdout}\n{stderr}"

        want_txt = "ValueError: Pipeline configuration or override must specify an 'output_dir'"

        assert want_txt in stderr, "Pipeline did not error as expected with missing output_dir."


def test_additional_pipeline_args():
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        input_dir = root / "input"
        output_dir = root / "output"
        log_dir = output_dir / ".logs"

        global_done_file = log_dir / "_all_stages.done"
        global_done_file.parent.mkdir(parents=True, exist_ok=True)
        global_done_file.touch()

        pipeline_config = PIPELINE_YAML_NO_OUTPUT.format(input_dir=input_dir)

        pipeline_config_path = root / "pipeline_config.yaml"
        with open(pipeline_config_path, "w") as f:
            f.write(pipeline_config)

        cmd = f"MEDS_transform-pipeline {pipeline_config_path!s} --overrides output_dir={output_dir!s}"

        # Run the pipeline
        out = subprocess.run(cmd, shell=True, check=False, capture_output=True)

        stdout = out.stdout.decode("utf-8")
        stderr = out.stderr.decode("utf-8")

        assert out.returncode == 0, f"Error running pipeline:\n{stdout}\n{stderr}"

        want_txt = "All stages are already complete. Exiting."

        pipeline_log = log_dir / "pipeline.log"
        assert pipeline_log.exists(), "Pipeline log file does not exist."
        assert pipeline_log.is_file(), "Pipeline log is not a file."
        assert want_txt in pipeline_log.read_text(), "Pipeline log does not contain expected text."
