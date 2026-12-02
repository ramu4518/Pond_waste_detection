from collections import defaultdict, deque


class TemporalConfirmer:
    """Confirm a track after enough hits within a rolling frame window."""

    def __init__(self, window=8, min_hits=4):
        self.window = window
        self.min_hits = min_hits
        self.history = defaultdict(lambda: deque(maxlen=window))
        self.confirmed = set()

    def update(self, track_id, present=True):
        self.history[track_id].append(present)
        hits = sum(self.history[track_id])
        newly_confirmed = False
        if hits >= self.min_hits and track_id not in self.confirmed:
            self.confirmed.add(track_id)
            newly_confirmed = True
        return newly_confirmed
