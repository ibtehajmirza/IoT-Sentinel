from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

from config import settings


class DatasetNotFoundError(FileNotFoundError):
    """No dataset CSV files were found."""


class UploadValidationError(ValueError):
    """An uploaded file failed validation."""

