"""
ProceduralInterp — mechanistic interpretability IDE for LLM training & inference.

Minimal usage:
    from proceduralinterp import Tracker
    from proceduralinterp.modules import EntropyTracker, GradientFlowMonitor

    tracker = Tracker(model, run_id="run_001")
    tracker.register(EntropyTracker()).register(GradientFlowMonitor())
    tracker.attach()

    for step, (x, y) in enumerate(dataloader):
        loss = model(x, y)
        loss.backward()
        optimizer.step()
        tracker.step(loss=loss.item())

    tracker.detach()
"""

from .tracker import Tracker
from .models.metrics import StepSummary, Alert, AlertSeverity
from .models.experiment import Run, Experiment, RunState

__version__ = "0.1.0"
__all__ = [
    "Tracker",
    "StepSummary",
    "Alert",
    "AlertSeverity",
    "Run",
    "Experiment",
    "RunState",
]
