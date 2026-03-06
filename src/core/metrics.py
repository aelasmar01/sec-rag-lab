from dataclasses import dataclass


@dataclass(slots=True)
class TimingMetric:
    stage: str
    milliseconds: float
