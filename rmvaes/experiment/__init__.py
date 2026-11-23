"""Experiment records: one folder per run, mirrored into MLflow.

Typical use::

    from rmvaes.experiment import start_run

    with start_run(name="lr-seed0", experiment="main-table", config=cfg) as run:
        ...
        run.log_metrics("test", overall={"map50": 0.63}, per_class={"car": {"map50": 0.8}})
"""

from rmvaes.experiment.run import Run, start_run

__all__ = ["Run", "start_run"]
