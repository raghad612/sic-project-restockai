"""Validation-only MLP tuning for T18."""

import time
import numpy as np
import pandas as pd
import tensorflow as tf

from src import config, dl, evaluate


EXPECTED_VAL_ROWS = 142_411
EXPECTED_COUNT_ROWS = 101_562
PATIENCE = 3
DEFAULT_MAX_EPOCHS = 30
