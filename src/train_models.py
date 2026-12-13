

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from config import settings
from src import data_loader
from src.evaluation import binary_metrics, evaluate_model, rank_models
from src.feature_engineering import attack_category, is_benign_label
from src.preprocessing import PreparedData, prepare_training_data