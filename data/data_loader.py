"""
DeepSlice Dataset Loader & Preprocessor
========================================
Loads the DeepSlice 5G dataset (63,167 records), cleans, encodes,
normalizes features, and engineers synthetic traffic/bandwidth columns
for use in the RL environment.
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from typing import Tuple, Dict, Optional


class DeepSliceDataLoader:
    """Load and preprocess the DeepSlice 5G network slicing dataset."""

    # Slice type encoding
    SLICE_MAP = {"eMBB": 0, "mMTC": 1, "URLLC": 2}
    SLICE_NAMES = ["eMBB", "mMTC", "URLLC"]

    # Day encoding (cyclical)
    DAY_MAP = {
        "sunday": 0, "monday": 1, "tuesday": 2, "wednesday": 3,
        "thrusday": 4, "friday": 5, "saturday": 6  # Note: 'thrusday' typo in original data
    }

    def __init__(self, csv_path: str, random_seed: int = 42):
        """
        Args:
            csv_path: Path to the DeepSlice CSV file.
            random_seed: Seed for reproducibility.
        """
        self.csv_path = csv_path
        self.random_seed = random_seed
        self.raw_df: Optional[pd.DataFrame] = None
        self.processed_df: Optional[pd.DataFrame] = None
        self.scaler = MinMaxScaler()
        self.label_encoders: Dict[str, LabelEncoder] = {}

    def load(self) -> pd.DataFrame:
        """Load raw CSV and perform basic cleaning."""
        print(f"[DATA] Loading dataset from {self.csv_path}...")
        self.raw_df = pd.read_csv(self.csv_path, index_col=0)

        # Standardize column names
        self.raw_df.columns = [
            "use_case", "lte_5g_category", "technology",
            "day", "time", "gbr", "packet_loss_rate",
            "packet_delay", "slice_type"
        ]

        # Convert types
        self.raw_df["lte_5g_category"] = self.raw_df["lte_5g_category"].astype(int)
        self.raw_df["time"] = self.raw_df["time"].astype(int)
        self.raw_df["packet_loss_rate"] = self.raw_df["packet_loss_rate"].astype(float)
        self.raw_df["packet_delay"] = self.raw_df["packet_delay"].astype(float)

        print(f"[DATA] Loaded {len(self.raw_df)} records.")
        print(f"[DATA] Slice distribution:\n{self.raw_df['slice_type'].value_counts()}")
        return self.raw_df

    def preprocess(self) -> pd.DataFrame:
        """Full preprocessing pipeline: encode, normalize, feature-engineer."""
        if self.raw_df is None:
            self.load()

        df = self.raw_df.copy()

        # ── Encode slice type ────────────────────────────────
        df["slice_encoded"] = df["slice_type"].map(self.SLICE_MAP)

        # ── Encode day (cyclical) ────────────────────────────
        df["day_encoded"] = df["day"].str.lower().map(self.DAY_MAP)
        df["day_sin"] = np.sin(2 * np.pi * df["day_encoded"] / 7)
        df["day_cos"] = np.cos(2 * np.pi * df["day_encoded"] / 7)

        # ── Encode time (cyclical) ───────────────────────────
        df["hour_sin"] = np.sin(2 * np.pi * df["time"] / 24)
        df["hour_cos"] = np.cos(2 * np.pi * df["time"] / 24)

        # ── Encode GBR ───────────────────────────────────────
        df["gbr_encoded"] = (df["gbr"] == "GBR").astype(int)

        # ── Use case encoding ────────────────────────────────
        le_usecase = LabelEncoder()
        df["use_case_encoded"] = le_usecase.fit_transform(df["use_case"])
        self.label_encoders["use_case"] = le_usecase

        # ── Technology encoding ──────────────────────────────
        le_tech = LabelEncoder()
        df["technology_encoded"] = le_tech.fit_transform(df["technology"])
        self.label_encoders["technology"] = le_tech

        # ── Normalize continuous features ────────────────────
        df["packet_loss_norm"] = self._safe_normalize(
            df["packet_loss_rate"].values, 0.0, 0.01
        )
        df["packet_delay_norm"] = self._safe_normalize(
            df["packet_delay"].values, 0.0, 300.0
        )
        df["category_norm"] = self._safe_normalize(
            df["lte_5g_category"].values, 1.0, 22.0
        )

        # ── Synthetic traffic load ───────────────────────────
        # Simulate realistic traffic patterns based on time-of-day
        # and device category (higher categories = more traffic)
        np.random.seed(self.random_seed)
        base_traffic = self._generate_traffic_pattern(df)
        df["traffic_load"] = np.clip(base_traffic, 0.0, 1.0)

        # ── Synthetic bandwidth utilization ──────────────────
        # Correlated with traffic load and slice priority
        slice_bw_factor = df["slice_encoded"].map({0: 0.4, 1: 0.15, 2: 0.35})
        noise = np.random.normal(0, 0.05, len(df))
        df["bandwidth_util"] = np.clip(
            df["traffic_load"] * 0.6 + slice_bw_factor * 0.3 + noise, 0.05, 1.0
        )

        # ── Synthetic QoS metric ─────────────────────────────
        # Higher = better. Inversely related to packet loss and delay
        df["qos_score"] = np.clip(
            1.0 - 0.5 * df["packet_loss_norm"] - 0.5 * df["packet_delay_norm"]
            + np.random.normal(0, 0.02, len(df)),
            0.0, 1.0
        )

        self.processed_df = df
        print(f"[DATA] Preprocessing complete. Shape: {df.shape}")
        return df

    def _generate_traffic_pattern(self, df: pd.DataFrame) -> np.ndarray:
        """
        Generate realistic traffic load patterns.
        Peak hours (8-11, 17-21) have higher traffic.
        Weekdays have higher base traffic than weekends.
        """
        hour = df["time"].values.astype(float)
        day = df["day_encoded"].values.astype(float)
        category = df["lte_5g_category"].values.astype(float)

        # Time-of-day pattern (peaks at 10am and 8pm)
        time_factor = (
            0.3 * np.exp(-0.5 * ((hour - 10) / 3) ** 2)  # Morning peak
            + 0.4 * np.exp(-0.5 * ((hour - 20) / 3) ** 2)  # Evening peak
            + 0.15  # Base load
        )

        # Weekday boost (Mon-Fri slightly higher)
        weekday_factor = np.where((day >= 1) & (day <= 5), 1.15, 1.0)

        # Category factor (more categories = denser traffic)
        cat_factor = 0.5 + 0.5 * (category / 22.0)

        # Slice-dependent noise
        noise = np.random.normal(0, 0.08, len(df))

        traffic = time_factor * weekday_factor * cat_factor + noise
        return traffic

    def _safe_normalize(self, values: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
        """Min-max normalize to [0, 1] range."""
        range_val = vmax - vmin
        if range_val == 0:
            return np.zeros_like(values, dtype=float)
        return (values.astype(float) - vmin) / range_val

    def get_slice_data(self, slice_type: str) -> pd.DataFrame:
        """Get processed data for a specific slice type."""
        if self.processed_df is None:
            self.preprocess()
        return self.processed_df[self.processed_df["slice_type"] == slice_type].copy()

    def get_episode_data(self, episode_length: int = 500) -> pd.DataFrame:
        """
        Sample a contiguous episode of data for the RL environment.
        Samples from all three slices proportionally.
        """
        if self.processed_df is None:
            self.preprocess()

        df = self.processed_df
        max_start = len(df) - episode_length
        if max_start <= 0:
            return df.copy()

        np.random.seed(None)  # Allow random episodes
        start_idx = np.random.randint(0, max_start)
        return df.iloc[start_idx:start_idx + episode_length].reset_index(drop=True)

    def get_aggregated_state(self, records: pd.DataFrame) -> Dict[str, np.ndarray]:
        """
        Aggregate a batch of records into per-slice state vectors.
        Returns dict with traffic_load, latency, bandwidth_util, packet_loss
        for each of the 3 slice types.
        """
        state = {}
        for slice_name in self.SLICE_NAMES:
            mask = records["slice_type"] == slice_name
            subset = records[mask]

            if len(subset) > 0:
                state[slice_name] = {
                    "traffic_load": subset["traffic_load"].mean(),
                    "latency": subset["packet_delay_norm"].mean(),
                    "bandwidth_util": subset["bandwidth_util"].mean(),
                    "packet_loss": subset["packet_loss_norm"].mean(),
                    "qos_score": subset["qos_score"].mean(),
                    "count": len(subset),
                }
            else:
                state[slice_name] = {
                    "traffic_load": 0.0,
                    "latency": 0.0,
                    "bandwidth_util": 0.0,
                    "packet_loss": 0.0,
                    "qos_score": 0.5,
                    "count": 0,
                }
        return state

    def get_summary_stats(self) -> pd.DataFrame:
        """Return summary statistics per slice type."""
        if self.processed_df is None:
            self.preprocess()

        stats = self.processed_df.groupby("slice_type").agg({
            "traffic_load": ["mean", "std", "min", "max"],
            "packet_delay": ["mean", "std"],
            "packet_loss_rate": ["mean", "std"],
            "bandwidth_util": ["mean", "std"],
            "qos_score": ["mean", "std"],
        }).round(4)

        print("\n[DATA] Summary Statistics per Slice:")
        print(stats.to_string())
        return stats

    def train_test_split(self, test_ratio: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split data chronologically (not random) for time-series integrity."""
        if self.processed_df is None:
            self.preprocess()

        split_idx = int(len(self.processed_df) * (1 - test_ratio))
        train_df = self.processed_df.iloc[:split_idx].copy()
        test_df = self.processed_df.iloc[split_idx:].copy()

        print(f"[DATA] Train: {len(train_df)} | Test: {len(test_df)}")
        return train_df, test_df


# ── Quick test ───────────────────────────────────────────────
if __name__ == "__main__":
    loader = DeepSliceDataLoader("deepslice_data.csv")
    df = loader.preprocess()
    loader.get_summary_stats()
    print(f"\nProcessed columns: {list(df.columns)}")
    print(f"Sample state:\n{df.head(3).to_string()}")
