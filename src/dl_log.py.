"""T18 run log with a time budget (Ali).
One CSV row per run, 14 agreed columns. The budget is counted from the CSV itself,
so it survives a Colab restart. The file is only appended to, never rewritten."""
import os

import pandas as pd

COLUMNS = ["run_id", "config", "seed", "status", "start_time", "end_time",
           "epochs_run", "best_epoch", "best_val_loss", "val_count_mae",
           "val_count_wape", "train_minutes", "gpu", "note"]
STATUSES = ("completed", "failed", "stopped_time")


class BudgetLog:
    def __init__(self, path, budget_minutes=60):
        self.path = path
        self.budget_minutes = budget_minutes

    def read(self):
        """All rows logged so far (an empty table if the file does not exist yet)."""
        if not os.path.exists(self.path):
            return pd.DataFrame(columns=COLUMNS)
        df = pd.read_csv(self.path)
        assert list(df.columns) == COLUMNS, f"run log columns differ from the agreed 14: {list(df.columns)}"
        return df

    def used_minutes(self):
        """Training minutes of every logged run, failed and stopped ones included."""
        minutes = pd.to_numeric(self.read()["train_minutes"], errors="coerce").fillna(0)
        return float(minutes.sum())

    def can_start(self):
        """True while the minutes used are still under the budget."""
        return self.used_minutes() < self.budget_minutes

    def add(self, row):
        """Check one run's row, then append it to the CSV."""
        missing = [c for c in COLUMNS if c not in row]
        extra = [c for c in row if c not in COLUMNS]
        assert not missing and not extra, f"row columns wrong. missing: {missing}, extra: {extra}"
        assert row["status"] in STATUSES, f"status must be one of {STATUSES}, got {row['status']!r}"
        used_ids = set(self.read()["run_id"].astype(str))
        assert str(row["run_id"]) not in used_ids, f"run_id {row['run_id']!r} is already in the log"
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        pd.DataFrame([row], columns=COLUMNS).to_csv(
            self.path, mode="a", header=not os.path.exists(self.path), index=False)
