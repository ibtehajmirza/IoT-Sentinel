from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

from config import settings
from src.feature_engineering import clean_features


class FeatureMismatchError(ValueError):
    """Uploaded data does not contain the features the models need."""
