"""Direct adapter between Vigilume Perception JSON records and intrusion events."""

from .adapters import adapt_perception_frame
from .engine import IntrusionEventEngine


class PerceptionIntrusionBridge:
    """One instance can process interleaved ordered records from many cameras."""

    def __init__(self, zones_by_camera, confirmation_seconds=0.5,
                 vote_threshold=0.9):
        self.engine = IntrusionEventEngine(
            zones_by_camera,
            confirmation_seconds=confirmation_seconds,
            vote_threshold=vote_threshold,
        )

    def process_record(self, perception_record: dict) -> list[dict]:
        return self.engine.process_frame(adapt_perception_frame(perception_record))
