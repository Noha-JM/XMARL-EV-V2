"""
PV Generation Profile Loader.

Purpose:
    Loads Kaggle Solar Power Generation dataset (Plant_1/Plant_2 CSVs)
    and produces a normalised 15-minute AC power profile usable by the
    ChargingStationEnvironment as a PV generation time-series.

Dataset Structure (discovered by inspection):
    Plant_1_Generation_Data.csv columns:
        DATE_TIME   : 'DD-MM-YYYY HH:MM' format
        PLANT_ID    : integer
        SOURCE_KEY  : inverter identifier (22 unique inverters)
        DC_POWER    : DC power [kW], range 0–14,471
        AC_POWER    : AC power output [kW]
        DAILY_YIELD : cumulative daily yield [kWh]
        TOTAL_YIELD : cumulative total yield [kWh]

    Plant_1_Weather_Sensor_Data.csv columns:
        DATE_TIME           : 'YYYY-MM-DD HH:MM:SS' format
        PLANT_ID, SOURCE_KEY
        AMBIENT_TEMPERATURE : °C
        MODULE_TEMPERATURE  : °C
        IRRADIATION         : W/m² (normalised 0–1)

    Data covers 34 days at 15-minute resolution (May–June 2020).
    22 inverters per plant → aggregate AC power used for station PV.

Output:
    pd.DataFrame with columns:
        datetime       : pd.Timestamp (UTC normalised)
        ac_power_kw    : float — aggregate AC power across all inverters [kW]
        dc_power_kw    : float — aggregate DC power [kW]
        irradiation    : float — irradiation [W/m²] (from weather sensor)
        ambient_temp_c : float — ambient temperature [°C]
        pv_fraction    : float — ac_power_kw / peak_ac_power_kw [0..1]

Design Rationale:
    - The raw dataset has 22 inverters × N timesteps = 68,778 rows.
      The loader aggregates by timestep first to get station-level power.
    - ``pv_fraction`` normalises to peak power so the environment can scale
      by ``pv_peak_kw`` from config rather than baking in dataset-specific kW.
    - 15-minute resolution matches the environment timestep.
    - Weather data is merged to provide irradiation for future temperature
      extensions of the battery model.

Usage Example:
    loader = PVLoader(pv_dir="data/pv_data/archive", plant_id=1)
    df = loader.load()
    # df.columns: datetime, ac_power_kw, dc_power_kw, irradiation, pv_fraction
    profile = loader.get_daily_profile(day_of_week=1)  # Monday profile
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class PVLoader:
    """Loads and preprocesses solar PV generation data.

    Purpose:
        Reads the Kaggle Solar Power Generation CSVs, aggregates inverter
        outputs to station level, and produces a 15-minute normalised profile.

    Inputs:
        pv_dir: Directory containing 'Plant_1_Generation_Data.csv' etc.
        plant_id: 1 or 2. Selects which plant's CSVs to load.

    Outputs:
        ``load()`` → pd.DataFrame with datetime index and power columns.

    Usage Example:
        loader = PVLoader("data/pv_data/archive", plant_id=1)
        df = loader.load()
        profile = loader.get_daily_profile()
    """

    # Column name constants (matching actual CSV headers)
    _GEN_DATETIME_COL: str = "DATE_TIME"
    _GEN_DC_COL: str = "DC_POWER"
    _GEN_AC_COL: str = "AC_POWER"
    _WEATHER_DATETIME_COL: str = "DATE_TIME"
    _WEATHER_IRRAD_COL: str = "IRRADIATION"
    _WEATHER_AMBIENT_COL: str = "AMBIENT_TEMPERATURE"

    # Date-time format strings in each file (discovered by inspection)
    _GEN_DATETIME_FMT: str = "%d-%m-%Y %H:%M"       # Generation CSV format
    _WEATHER_DATETIME_FMT: str = "%Y-%m-%d %H:%M:%S" # Weather CSV format

    def __init__(
        self,
        pv_dir: str | Path,
        plant_id: int = 1,
    ) -> None:
        self.pv_dir: Path = Path(pv_dir)
        self.plant_id: int = plant_id

        if not self.pv_dir.exists():
            raise FileNotFoundError(
                f"PV data directory not found: {self.pv_dir.resolve()}"
            )
        if plant_id not in (1, 2):
            raise ValueError(f"plant_id must be 1 or 2, got {plant_id}")

        self._gen_file: Path = self.pv_dir / f"Plant_{plant_id}_Generation_Data.csv"
        self._weather_file: Path = (
            self.pv_dir / f"Plant_{plant_id}_Weather_Sensor_Data.csv"
        )

        for f in [self._gen_file, self._weather_file]:
            if not f.exists():
                raise FileNotFoundError(f"PV data file not found: {f}")

        logger.info(
            "PVLoader initialised: plant=%d, dir=%s", plant_id, self.pv_dir
        )

    def load(self) -> pd.DataFrame:
        """Load, aggregate, and normalise PV generation data.

        Returns:
            DataFrame with columns:
            - datetime (pd.Timestamp)
            - ac_power_kw (aggregate AC power [kW])
            - dc_power_kw (aggregate DC power [kW])
            - irradiation (W/m²)
            - ambient_temp_c (°C)
            - pv_fraction (ac_power_kw / peak, range [0, 1])

        Raises:
            FileNotFoundError: If CSV files are missing.
            ValueError: If the resulting DataFrame is empty.
        """
        # --- Load and aggregate generation data ---------------------------
        logger.debug("Loading generation data from %s", self._gen_file)
        gen_df = pd.read_csv(self._gen_file)
        gen_df["datetime"] = pd.to_datetime(
            gen_df[self._GEN_DATETIME_COL], format=self._GEN_DATETIME_FMT
        )

        # Aggregate all inverters per timestep
        gen_agg = (
            gen_df.groupby("datetime")
            .agg(
                ac_power_kw=(self._GEN_AC_COL, "sum"),
                dc_power_kw=(self._GEN_DC_COL, "sum"),
            )
            .reset_index()
            .sort_values("datetime")
        )

        # --- Load and aggregate weather data ------------------------------
        logger.debug("Loading weather data from %s", self._weather_file)
        weather_df = pd.read_csv(self._weather_file)
        weather_df["datetime"] = pd.to_datetime(
            weather_df[self._WEATHER_DATETIME_COL],
            format=self._WEATHER_DATETIME_FMT,
        )

        weather_agg = (
            weather_df.groupby("datetime")
            .agg(
                irradiation=(self._WEATHER_IRRAD_COL, "mean"),
                ambient_temp_c=(self._WEATHER_AMBIENT_COL, "mean"),
            )
            .reset_index()
        )

        # --- Merge generation and weather ---------------------------------
        df = pd.merge(gen_agg, weather_agg, on="datetime", how="left")
        df = df.sort_values("datetime").reset_index(drop=True)

        if df.empty:
            raise ValueError("PV data is empty after loading and merging.")

        # --- Normalise to fraction of peak --------------------------------
        peak_ac = df["ac_power_kw"].max()
        if peak_ac <= 0:
            logger.warning(
                "Peak AC power is zero — setting pv_fraction to 0."
            )
            df["pv_fraction"] = 0.0
        else:
            df["pv_fraction"] = df["ac_power_kw"] / peak_ac

        # Fill any NaN from weather merge with forward-fill then 0
        df[["irradiation", "ambient_temp_c"]] = (
            df[["irradiation", "ambient_temp_c"]].ffill().fillna(0.0)
        )

        logger.info(
            "PVLoader: %d timesteps loaded, peak AC=%.1f kW, date range=%s to %s",
            len(df),
            peak_ac,
            df["datetime"].iloc[0],
            df["datetime"].iloc[-1],
        )
        return df

    def get_daily_profile(
        self,
        day_of_week: int | None = None,
        n_steps: int = 96,
    ) -> np.ndarray:
        """Return a 96-step (24-hour × 15-min) PV fraction profile.

        Averages across all days in the dataset (or a specific day-of-week).
        Used by the environment to sample a PV profile per episode.

        Args:
            day_of_week: 0=Monday … 6=Sunday.  If None, averages all days.
            n_steps: Number of 15-min steps (default 96 = 24 hours).

        Returns:
            np.ndarray of shape (n_steps,) with values in [0, 1].
        """
        df = self.load()
        df["time_of_day"] = (
            df["datetime"].dt.hour * 4 + df["datetime"].dt.minute // 15
        )

        if day_of_week is not None:
            df = df[df["datetime"].dt.dayofweek == day_of_week]
            if df.empty:
                logger.warning(
                    "No data for day_of_week=%d; returning all-day average.",
                    day_of_week,
                )
                df = self.load()
                df["time_of_day"] = (
                    df["datetime"].dt.hour * 4
                    + df["datetime"].dt.minute // 15
                )

        profile = (
            df.groupby("time_of_day")["pv_fraction"].mean().reindex(
                range(n_steps), fill_value=0.0
            ).values
        )
        return profile.clip(0.0, 1.0)

    def get_all_daily_profiles(self) -> np.ndarray:
        """Return a matrix of all individual-day PV profiles.

        Returns:
            np.ndarray of shape (n_days, 96) — one row per calendar day.
            Used for episode-level sampling during training.
        """
        df = self.load()
        df["date"] = df["datetime"].dt.date
        df["time_slot"] = (
            df["datetime"].dt.hour * 4 + df["datetime"].dt.minute // 15
        )

        profiles = []
        for date, group in df.groupby("date"):
            slot_profile = (
                group.set_index("time_slot")["pv_fraction"]
                .reindex(range(96), fill_value=0.0)
                .values
            )
            profiles.append(slot_profile)

        result = np.array(profiles)
        logger.info(
            "PVLoader: extracted %d individual daily profiles.", len(profiles)
        )
        return result
