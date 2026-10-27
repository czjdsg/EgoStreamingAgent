"""Harness-owned cadence; accepted camera batches count, model/tool retries do not."""


class MemorySchedule:
    def __init__(self, interval):
        self.interval = interval
        self.seen = set()
        self.pending = {}
        self.batches = []
        self.covered_through = None
        self.skipped_frame_ids = set()

    def plan(self, fresh, visible, cutoff, *, force=False):
        new = [f for f in fresh if f["id"] not in self.seen]
        pending = {
            fid: f for fid, f in self.pending.items() if f["video_time"] <= cutoff
        }
        pending.update({f["id"]: f for f in new})
        frames = sorted(pending.values(), key=lambda f: (f["video_time"], f["id"]))
        rounds = sum(
            bool(set(batch) & pending.keys()) for batch in self.batches
        ) + bool(new)
        due = bool(frames) and (force or self.interval is not None and rounds >= self.interval)
        if due and not set(pending).issubset({f["id"] for f in visible}):
            raise ValueError(
                "Unreviewed memory frames must remain visible until their update commits"
            )
        return {
            "due": due,
            "new": new,
            "frames": frames if due else [],
            "request": {
                "from_frame": frames[0]["id"],
                "through_frame": frames[-1]["id"],
            }
            if due
            else None,
        }

    def accept(self, plan):
        new = plan["new"]
        if new:
            self.seen.update(f["id"] for f in new)
            self.pending.update({f["id"]: f for f in new})
            self.batches.append([f["id"] for f in new])
        if plan["due"]:
            for frame in plan["frames"]:
                self.pending.pop(frame["id"], None)
            self.batches = [
                [fid for fid in batch if fid in self.pending] for batch in self.batches
            ]
            self.batches = [batch for batch in self.batches if batch]
            self.covered_through = max(f["video_time"] for f in plan["frames"])

    def skip(self, plan):
        """Retire a rejected review without claiming semantic coverage."""
        self.seen.update(f["id"] for f in plan["new"])
        frames = plan["frames"] if plan["due"] else plan["new"]
        self.skipped_frame_ids.update(f["id"] for f in frames)
        for frame in frames:
            self.pending.pop(frame["id"], None)
        self.batches = [
            [fid for fid in batch if fid in self.pending] for batch in self.batches
        ]
        self.batches = [batch for batch in self.batches if batch]

    def state(self):
        return {
            "interval_rounds": self.interval,
            "pending_rounds": len(self.batches),
            "pending_frame_ids": list(self.pending),
            "covered_through": self.covered_through,
            "skipped_frame_count": len(self.skipped_frame_ids),
        }
