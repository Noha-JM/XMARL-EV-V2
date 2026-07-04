"""
EV Charging Schedule Loader.

Purpose:
    Reads the ACN Caltech EV charging dataset (acn_caltech_2018.json) and
    converts it into a structured DataFrame of EV sessions.  During training,
    the environment samples sessions from this dataset to populate episode
    EV arrival/departure/energy schedules.

Dataset Structure (discovered by inspection):
    File: acn_caltech_2018.json
    Format: Nested JSON with '_meta' and '_items' keys.
    NOTE: The file is slightly truncated — the loader robustly handles this
          by repairing the JSON before parsing.
    Total valid sessions: ~15,099

    Item keys:
        connectionTime     : 'Weekday, DD Mon YYYY HH:MM:SS GMT'
        disconnectTime     : same format
        doneChargingTime   : same format (when charging completed)
        kWhDelivered       : float — energy delivered [kWh]
        userID             : int or None
        stationID          : str
        clusterID          : str
        spaceID            : str
        timezone           : 'America/Los_Angeles'

    Statistics (from inspection):
        Mean kWh delivered: 9.01, max: 69.37
        Mean duration: 5.92 hours, max: 245.27 hours (outliers exist)
        Connection hour: peaks at 15:00 (2,579 sessions), busy 14:00–20:00

Output DataFrame columns:
    session_id         : int — row index
    connection_hour    : int — hour of day (0–23) EV connects
    connection_minute  : int — minute (0–59) EV connects
    disconnect_hour    : int — hour of day EV departs
    disconnect_minute  : int — minute EV departs
    duration_h         : float — session duration [hours]
    kwh_delivered      : float — total energy delivered [kWh]
    arrival_soc        : float — estimated arrival SOC [0..1] (derived)
    departure_soc_req  : float — estimated required departure SOC [0..1] (derived)
    day_of_week        : int — 0=Monday … 6=Sunday

Design Rationale:
    - ``arrival_soc`` is estimated from kWh_delivered relative to a reference
      battery capacity.  This is a modelling assumption since the raw data
      does not record battery SOC.
    - ``departure_soc_req`` is set to 0.8 (config-controlled) as a default
      since actual driver intent is not available.
    - Outlier sessions (duration > 24h or kWh > 60) are filtered by default.
    - Sessions are grouped by hour-of-day to support episode sampling.

Usage Example:
    loader = EVScheduleLoader(
        ev_dir="data/ev_data",
        ev_battery_capacity_kwh=60.0,
    )
    df = loader.load()
    episode_sessions = loader.sample_episode_sessions(
        n_stations=4, date_filter=None, rng=np.random.default_rng(42)
    )
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ACN datetime string format
_ACN_DATETIME_FMT = "%a, %d %b %Y %H:%M:%S GMT"


@dataclass
class EVSession:
    """A single EV charging session record."""

    session_id: int
    connection_hour: int
    connection_minute: int
    disconnect_hour: int
    disconnect_minute: int
    duration_h: float
    kwh_delivered: float
    arrival_soc: float      # estimated
    departure_soc_req: float  # default = 0.8
    day_of_week: int        # 0=Monday … 6=Sunday


class EVScheduleLoader:
    """Loads and preprocesses ACN Caltech EV session data.

    Purpose:
        Converts raw JSON session records into a clean DataFrame and provides
        episode-level sampling utilities for the environment.

    Inputs:
        ev_dir: Directory containing 'acn_caltech_2018.json'.
        ev_battery_capacity_kwh: Reference EV battery size for SOC estimation.
        departure_soc_target: Default required departure SOC [0..1].
        max_duration_h: Filter sessions longer than this (outlier removal).
        max_kwh: Filter sessions above this kWh (outlier removal).

    Outputs:
        ``load()`` → pd.DataFrame of valid EV sessions.
        ``sample_episode_sessions()`` → list of sessions for one episode.

    Usage Example:
        loader = EVScheduleLoader("data/ev_data", ev_battery_capacity_kwh=60.0)
        df = loader.load()
        sessions = loader.sample_episode_sessions(n_stations=4, rng=rng)
    """

    _FILENAME: str = "acn_caltech_2018.json"

    def __init__(
        self,
        ev_dir: str | Path,
        ev_battery_capacity_kwh: float = 60.0,
        departure_soc_target: float = 0.8,
        max_duration_h: float = 24.0,
        max_kwh: float = 60.0,
    ) -> None:
        self.ev_dir: Path = Path(ev_dir)
        self.ev_battery_capacity_kwh: float = ev_battery_capacity_kwh
        self.departure_soc_target: float = departure_soc_target
        self.max_duration_h: float = max_duration_h
        self.max_kwh: float = max_kwh

        self._json_path: Path = self.ev_dir / self._FILENAME

        if not self.ev_dir.exists():
            raise FileNotFoundError(
                f"EV data directory not found: {self.ev_dir.resolve()}"
            )
        if not self._json_path.exists():
            raise FileNotFoundError(
                f"EV session file not found: {self._json_path}"
            )
        if ev_battery_capacity_kwh <= 0:
            raise ValueError(
                f"ev_battery_capacity_kwh must be positive, "
                f"got {ev_battery_capacity_kwh}"
            )
        if not 0.0 < departure_soc_target <= 1.0:
            raise ValueError(
                f"departure_soc_target must be in (0, 1], "
                f"got {departure_soc_target}"
            )

        logger.info(
            "EVScheduleLoader initialised: dir=%s, battery_cap=%.1f kWh",
            self.ev_dir,
            ev_battery_capacity_kwh,
        )

    def load(self) -> pd.DataFrame:
        """Load, repair, and preprocess the ACN session JSON.

        Returns:
            DataFrame of valid EV sessions with derived SOC columns.

        Raises:
            RuntimeError: If no valid sessions can be parsed.
        """
        raw_items = self._load_json_items()
        sessions = self._parse_items(raw_items)

        if not sessions:
            raise RuntimeError(
                "No valid EV sessions were parsed from the JSON file."
            )

        df = self._to_dataframe(sessions)
        logger.info(
            "EVScheduleLoader: %d valid sessions loaded "
            "(filtered from %d raw items)",
            len(df),
            len(raw_items),
        )
        return df

    def sample_episode_sessions(
        self,
        n_stations: int,
        rng: np.random.Generator | None = None,
        hour_start: int = 0,
    ) -> list[EVSession]:
        """Sample one episode's worth of EV sessions.

        Samples ``n_stations`` sessions from the dataset, optionally biased
        toward a particular start hour of day.  Each station gets one session.

        Args:
            n_stations: Number of charging stations (= number of samples).
            rng: NumPy random Generator.  If None, uses a fresh default_rng.
            hour_start: Preferred connection hour for sampling (±4 hour window).

        Returns:
            List of ``EVSession`` objects, one per station.
        """
        if rng is None:
            rng = np.random.default_rng()

        df = self.load()

        # Prefer sessions starting near hour_start (±4 hours, wrapping)
        lo = (hour_start - 4) % 24
        hi = (hour_start + 4) % 24
        if lo < hi:
            mask = df["connection_hour"].between(lo, hi)
        else:
            mask = (df["connection_hour"] >= lo) | (df["connection_hour"] <= hi)

        pool = df[mask] if mask.sum() >= n_stations else df
        indices = rng.choice(len(pool), size=n_stations, replace=True)
        rows = pool.iloc[indices]

        sessions = [
            EVSession(
                session_id=int(row["session_id"]),
                connection_hour=int(row["connection_hour"]),
                connection_minute=int(row["connection_minute"]),
                disconnect_hour=int(row["disconnect_hour"]),
                disconnect_minute=int(row["disconnect_minute"]),
                duration_h=float(row["duration_h"]),
                kwh_delivered=float(row["kwh_delivered"]),
                arrival_soc=float(row["arrival_soc"]),
                departure_soc_req=float(row["departure_soc_req"]),
                day_of_week=int(row["day_of_week"]),
            )
            for _, row in rows.iterrows()
        ]
        return sessions

    def get_hour_distribution(self) -> pd.Series:
        """Return the distribution of connection hours (0–23).

        Useful for verifying the data matches expected real-world patterns.

        Returns:
            pd.Series indexed by hour (0–23) with session counts.
        """
        df = self.load()
        return df["connection_hour"].value_counts().sort_index()

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    def _load_json_items(self) -> list[dict[str, Any]]:
        """Load the ACN JSON file, handling known truncation.

        The file ends with a trailing comma after the last complete record.
        This method repairs it by stripping the comma and closing the array.

        Returns:
            List of raw session dicts from the JSON ``_items`` field.
        """
        with open(self._json_path, encoding="utf-8", errors="ignore") as fh:
            raw = fh.read()

        # Strategy 1: try parsing the file as-is (handles well-formed files)
        try:
            data = json.loads(raw)
            items = data.get("_items", [])
            logger.debug("Loaded %d raw EV sessions from JSON (valid).", len(items))
            return items
        except json.JSONDecodeError:
            pass  # File is truncated — apply repair below

        # Strategy 2: repair known truncation:
        # The real ACN file ends with '    },' (trailing comma on last object).
        raw_stripped = raw.rstrip()
        if raw_stripped.endswith(","):
            raw_stripped = raw_stripped[:-1]

        for closing in ["\n  ]\n}", "\n    }\n  ]\n}", "\n  ]\n  }\n}"]:
            try:
                data = json.loads(raw_stripped + closing)
                items = data.get("_items", [])
                logger.debug(
                    "Loaded %d raw EV sessions from repaired JSON.", len(items)
                )
                return items
            except json.JSONDecodeError:
                continue

        raise RuntimeError(
            "Failed to parse EV JSON file after all repair attempts. "
            f"File: {self._json_path}"
        )

    def _parse_items(
        self, raw_items: list[dict[str, Any]]
    ) -> list[EVSession]:
        """Convert raw JSON dicts to validated ``EVSession`` objects.

        Filters out:
        - Sessions with missing connectionTime or disconnectTime.
        - Sessions with non-positive kWh delivered.
        - Sessions with duration > max_duration_h.
        - Sessions with kWh > max_kwh.

        Args:
            raw_items: List of raw dicts from JSON.

        Returns:
            List of validated ``EVSession`` objects.
        """
        sessions: list[EVSession] = []
        skipped = 0

        for idx, item in enumerate(raw_items):
            try:
                conn_dt = datetime.strptime(
                    item["connectionTime"], _ACN_DATETIME_FMT
                )
                disc_dt = datetime.strptime(
                    item["disconnectTime"], _ACN_DATETIME_FMT
                )
            except (KeyError, ValueError, TypeError):
                skipped += 1
                continue

            duration_h = (disc_dt - conn_dt).total_seconds() / 3600.0
            kwh = item.get("kWhDelivered") or 0.0

            # Quality filters
            if kwh <= 0 or duration_h <= 0:
                skipped += 1
                continue
            if duration_h > self.max_duration_h:
                skipped += 1
                continue
            if kwh > self.max_kwh:
                skipped += 1
                continue

            # Estimate arrival SOC from kWh delivered
            # Assumption: delivered kWh = (departure_soc - arrival_soc) × capacity
            departure_soc = self.departure_soc_target
            arrival_soc = max(
                0.0,
                departure_soc - kwh / self.ev_battery_capacity_kwh,
            )
            arrival_soc = min(arrival_soc, 0.95)  # cap at 95%

            sessions.append(
                EVSession(
                    session_id=idx,
                    connection_hour=conn_dt.hour,
                    connection_minute=conn_dt.minute,
                    disconnect_hour=disc_dt.hour,
                    disconnect_minute=disc_dt.minute,
                    duration_h=duration_h,
                    kwh_delivered=kwh,
                    arrival_soc=arrival_soc,
                    departure_soc_req=self.departure_soc_target,
                    day_of_week=conn_dt.weekday(),
                )
            )

        if skipped > 0:
            logger.debug(
                "EVScheduleLoader: %d sessions filtered out (missing/outlier).",
                skipped,
            )
        return sessions

    def _to_dataframe(self, sessions: list[EVSession]) -> pd.DataFrame:
        """Convert list of EVSession to a clean DataFrame.

        Args:
            sessions: Parsed session objects.

        Returns:
            pd.DataFrame with one row per session.
        """
        rows = [
            {
                "session_id": s.session_id,
                "connection_hour": s.connection_hour,
                "connection_minute": s.connection_minute,
                "disconnect_hour": s.disconnect_hour,
                "disconnect_minute": s.disconnect_minute,
                "duration_h": s.duration_h,
                "kwh_delivered": s.kwh_delivered,
                "arrival_soc": s.arrival_soc,
                "departure_soc_req": s.departure_soc_req,
                "day_of_week": s.day_of_week,
            }
            for s in sessions
        ]
        return pd.DataFrame(rows).reset_index(drop=True)
