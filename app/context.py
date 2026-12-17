"""The data every page receives from the application shell."""
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class PageContext:
    """Chosen store and order date, whether the data is the artificial sample, and the saved orders
    of that store and date (never modified by a page)."""
    store: int
    date: pd.Timestamp
    sample: bool
    orders: pd.DataFrame
