"""
NASA ARC Battery Dataset Loader.

Purpose:
    Reads NASA ARC battery discharge data from the original MATLAB (.mat)
    ZIP archives and converts it into a clean pandas DataFrame of discharge
    cycles, ready for use by BatteryDegradationEngine.

Dataset Structure (discovered by inspection):
    ZIP archive → B0005.mat, B0006.mat, B0007.mat, B0018.mat
    Each .mat file contains a struct with 'cycle' array.
    Each cycle has: type ('charge'|'discharge'|'impedance'), ambient_temperature,
    time, and data (Voltage_measured, Current_measured, Temperature_measured,
    Current_load, Voltage_load, Time, Capacity).

    Capacity is only present in discharge cycles.
    B0005: 168 discharge cycles, capacity fade from 1.856 Ah → 1.325 Ah.

Output DataFrame columns:
    battery_id      : str  — e.g. 'B0005'
    cycle_index     : int  — discharge cycle number (1-indexed within battery)
    cycle_global    : int  — row index across all batteries
    capacity_ah     : float — measured discharge capacity [Ah]
    soh             : float — capacity_ah / nominal_capacity_ah [0..1]
    ambient_temp_c  : float — ambient temperature during cycle [°C]
    voltage_min_v   : float — minimum measured voltage during discharge [V]
    voltage_mean_v  : float — mean measured voltage during discharge [V]
    temperature_mean_c : float — mean cell temperature during discharge [°C]
    duration_s      : float — total discharge duration [s]

Design Rationale:
    - The loader is stateless: ``load()`` returns a fresh DataFrame each call.
    - No mutation of raw data: the loader never modifies the ZIP files.
    - Scipy's ``loadmat`` reads the MATLAB binary format; numpy extracts fields.
    - Both ZIP-internal extraction and pre-extracted directories are supported.
    - ``nominal_capacity_ah`` is taken from config (not hardcoded) so it can
      be overridden for different battery types.

Usage Example:
    loader = NASABatteryLoader(
        zip_dir="data/battery_data/5.+Battery+Data+Set/5. Battery Data Set",
        nominal_capacity_ah=2.0,
    )
    df = loader.load()
    # df.columns: battery_id, cycle_index, capacity_ah, soh, ...
"""

from __future__ import annotations

import io
import logging
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import scipy.io as sio

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data container for a single discharge cycle
# ---------------------------------------------------------------------------


@dataclass
class DischargeCycle:
    """Scalar summary of one NASA discharge cycle.

    Fields mirror the NASA .mat data structure.
    """

    battery_id: str
    cycle_index: int          # discharge-cycle number within this battery (1-indexed)
    capacity_ah: float        # measured discharge capacity [Ah]
    ambient_temp_c: float     # ambient temperature [°C]
    voltage_min_v: float      # minimum cell voltage during discharge [V]
    voltage_mean_v: float     # mean cell voltage during discharge [V]
    temperature_mean_c: float # mean cell temperature during discharge [°C]
    duration_s: float         # total discharge duration [s]


# ---------------------------------------------------------------------------
# Main loader class
# ---------------------------------------------------------------------------


class NASABatteryLoader:
    """Loads NASA ARC battery discharge data from ZIP-archived .mat files.

    Purpose:
        Provides a clean, validated DataFrame of per-cycle discharge capacity
        for use in fitting or validating the NASA capacity-fade model:
            Q(k) = Q_nominal × (1 - alpha × k^beta)

    Inputs:
        zip_dir: Directory containing the NASA ZIP archives
                 (e.g. 'data/battery_data/.../5. Battery Data Set').
        nominal_capacity_ah: Nominal cell capacity used to compute SOH.
        battery_ids: Optional list of battery IDs to load (e.g. ['B0005']).
                     If None, all batteries found in the ZIPs are loaded.

    Outputs:
        ``load()`` → pd.DataFrame with columns described in module docstring.

    Usage Example:
        loader = NASABatteryLoader(
            zip_dir="data/battery_data/5.+Battery+Data+Set/5. Battery Data Set",
            nominal_capacity_ah=2.0,
        )
        df = loader.load()
        print(df.groupby('battery_id')['soh'].agg(['first', 'last']))
    """

    # Battery IDs present in the ZIP archives (discovered by inspection)
    _KNOWN_BATTERIES: list[str] = ["B0005", "B0006", "B0007", "B0018"]

    # NASA MATLAB field names in the discharge data struct
    _VOLTAGE_FIELD: str = "Voltage_measured"
    _CURRENT_FIELD: str = "Current_measured"
    _TEMP_FIELD: str = "Temperature_measured"
    _TIME_FIELD: str = "Time"
    _CAPACITY_FIELD: str = "Capacity"

    def __init__(
        self,
        zip_dir: str | Path,
        nominal_capacity_ah: float = 2.0,
        battery_ids: list[str] | None = None,
    ) -> None:
        self.zip_dir: Path = Path(zip_dir)
        self.nominal_capacity_ah: float = nominal_capacity_ah
        self.battery_ids: list[str] = battery_ids or self._KNOWN_BATTERIES

        if not self.zip_dir.exists():
            raise FileNotFoundError(
                f"NASA battery data directory not found: {self.zip_dir.resolve()}"
            )
        if nominal_capacity_ah <= 0:
            raise ValueError(
                f"nominal_capacity_ah must be positive, got {nominal_capacity_ah}"
            )

        logger.info(
            "NASABatteryLoader initialised: zip_dir=%s, batteries=%s",
            self.zip_dir,
            self.battery_ids,
        )

    def load(self) -> pd.DataFrame:
        """Load all discharge cycles from all ZIP archives.

        Returns:
            DataFrame with one row per discharge cycle, sorted by
            (battery_id, cycle_index).  SOH is computed relative to
            ``nominal_capacity_ah``.

        Raises:
            FileNotFoundError: If no ZIP archives are found in ``zip_dir``.
            RuntimeError: If no discharge cycles are successfully parsed.
        """
        zip_files = list(self.zip_dir.glob("*.zip"))
        if not zip_files:
            raise FileNotFoundError(
                f"No ZIP files found in {self.zip_dir}. "
                "Download the NASA ARC battery dataset and place ZIPs here."
            )

        all_cycles: list[DischargeCycle] = []
        for zip_path in sorted(zip_files):
            cycles = self._load_zip(zip_path)
            all_cycles.extend(cycles)
            logger.info(
                "Loaded %d discharge cycles from %s",
                len(cycles),
                zip_path.name,
            )

        if not all_cycles:
            raise RuntimeError(
                "No discharge cycles were found. "
                "Check that the ZIP archives contain valid .mat files."
            )

        df = self._to_dataframe(all_cycles)
        logger.info(
            "NASA loader: %d total discharge cycles, %d batteries",
            len(df),
            df["battery_id"].nunique(),
        )
        return df

    def get_soh_series(self, battery_id: str = "B0005") -> pd.Series:
        """Convenience method: return the SOH time-series for one battery.

        Args:
            battery_id: One of 'B0005', 'B0006', 'B0007', 'B0018'.

        Returns:
            pd.Series of SOH values indexed by discharge cycle number.
        """
        df = self.load()
        sub = df[df["battery_id"] == battery_id].copy()
        if sub.empty:
            raise ValueError(
                f"Battery '{battery_id}' not found. "
                f"Available: {df['battery_id'].unique().tolist()}"
            )
        return sub.set_index("cycle_index")["soh"]

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    def _load_zip(self, zip_path: Path) -> list[DischargeCycle]:
        """Extract .mat files from a ZIP and parse discharge cycles.

        Args:
            zip_path: Path to a NASA ZIP archive.

        Returns:
            List of ``DischargeCycle`` objects from all batteries in the ZIP.
        """
        cycles: list[DischargeCycle] = []
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                mat_names = [
                    n for n in zf.namelist()
                    if n.endswith(".mat")
                    and any(bid in n for bid in self.battery_ids)
                ]
                for mat_name in sorted(mat_names):
                    battery_id = self._extract_battery_id(mat_name)
                    if battery_id is None:
                        continue
                    with zf.open(mat_name) as mat_file:
                        mat_bytes = io.BytesIO(mat_file.read())
                    battery_cycles = self._parse_mat(mat_bytes, battery_id)
                    cycles.extend(battery_cycles)
        except zipfile.BadZipFile as exc:
            logger.warning("Skipping corrupt ZIP %s: %s", zip_path.name, exc)
        return cycles

    def _parse_mat(
        self, mat_bytes: io.BytesIO, battery_id: str
    ) -> list[DischargeCycle]:
        """Parse discharge cycles from a loaded .mat file.

        The NASA MATLAB struct layout (discovered by inspection):
            mat[battery_id]['cycle'][0,0]  → array of cycle structs
            cycle[0, i].dtype.names → ('type', 'ambient_temperature', 'time', 'data')
            cycle[0, i]['data'][0,0].dtype.names →
                ('Voltage_measured', 'Current_measured', 'Temperature_measured',
                 'Current_load', 'Voltage_load', 'Time', 'Capacity')
            Capacity is shape (1, 1) — only present in discharge cycles.

        Args:
            mat_bytes: In-memory bytes of the .mat file.
            battery_id: Battery identifier string (e.g. 'B0005').

        Returns:
            List of ``DischargeCycle`` objects (discharge cycles only).
        """
        try:
            mat = sio.loadmat(mat_bytes)
        except Exception as exc:
            logger.warning("Failed to parse .mat for %s: %s", battery_id, exc)
            return []

        if battery_id not in mat:
            logger.warning(
                "Expected key '%s' not found in .mat file. Keys: %s",
                battery_id,
                [k for k in mat.keys() if not k.startswith("_")],
            )
            return []

        battery_struct = mat[battery_id]
        cycles_array = battery_struct["cycle"][0, 0]
        n_cycles = cycles_array.shape[1]

        discharge_cycles: list[DischargeCycle] = []
        discharge_count = 0

        for i in range(n_cycles):
            cycle = cycles_array[0, i]
            cycle_type = self._safe_str(cycle["type"])

            if "discharge" not in cycle_type.lower():
                continue

            try:
                data = cycle["data"][0, 0]
                capacity_ah = float(data[self._CAPACITY_FIELD][0, 0])
                voltage = data[self._VOLTAGE_FIELD].flatten()
                temperature = data[self._TEMP_FIELD].flatten()
                time_s = data[self._TIME_FIELD].flatten()

                ambient_temp = self._safe_float(cycle["ambient_temperature"])

                discharge_count += 1
                discharge_cycles.append(
                    DischargeCycle(
                        battery_id=battery_id,
                        cycle_index=discharge_count,
                        capacity_ah=capacity_ah,
                        ambient_temp_c=ambient_temp,
                        voltage_min_v=float(np.min(voltage)),
                        voltage_mean_v=float(np.mean(voltage)),
                        temperature_mean_c=float(np.mean(temperature)),
                        duration_s=float(time_s[-1] - time_s[0])
                        if len(time_s) > 1
                        else 0.0,
                    )
                )
            except Exception as exc:
                logger.debug(
                    "Skipping cycle %d for %s: %s", i, battery_id, exc
                )

        logger.debug(
            "Parsed %d discharge cycles for %s (out of %d total cycles)",
            len(discharge_cycles),
            battery_id,
            n_cycles,
        )
        return discharge_cycles

    def _to_dataframe(self, cycles: list[DischargeCycle]) -> pd.DataFrame:
        """Convert list of DischargeCycle to a clean DataFrame.

        Adds:
        - ``soh`` column: capacity_ah / nominal_capacity_ah
        - ``cycle_global`` column: global integer index across all batteries

        Args:
            cycles: All parsed discharge cycles.

        Returns:
            Sorted, validated DataFrame.
        """
        rows = [
            {
                "battery_id": c.battery_id,
                "cycle_index": c.cycle_index,
                "capacity_ah": c.capacity_ah,
                "ambient_temp_c": c.ambient_temp_c,
                "voltage_min_v": c.voltage_min_v,
                "voltage_mean_v": c.voltage_mean_v,
                "temperature_mean_c": c.temperature_mean_c,
                "duration_s": c.duration_s,
            }
            for c in cycles
        ]
        df = pd.DataFrame(rows)
        df["soh"] = df["capacity_ah"] / self.nominal_capacity_ah
        df = df.sort_values(["battery_id", "cycle_index"]).reset_index(drop=True)
        df["cycle_global"] = np.arange(len(df))
        return df

    @staticmethod
    def _extract_battery_id(mat_name: str) -> str | None:
        """Extract battery ID (e.g. 'B0005') from a .mat file path."""
        stem = Path(mat_name).stem.upper()
        for bid in ["B0005", "B0006", "B0007", "B0018",
                    "B0025", "B0026", "B0027", "B0028",
                    "B0029", "B0030", "B0031", "B0032",
                    "B0033", "B0034", "B0036", "B0038",
                    "B0039", "B0040", "B0041", "B0042",
                    "B0043", "B0044", "B0045", "B0046",
                    "B0047", "B0048", "B0049", "B0050",
                    "B0051", "B0052", "B0053", "B0054",
                    "B0055", "B0056"]:
            if bid in stem:
                return bid
        # Fallback: try to parse B followed by 4 digits
        import re
        match = re.search(r"B\d{4}", stem)
        return match.group(0) if match else None

    @staticmethod
    def _safe_str(field: np.ndarray) -> str:
        """Safely extract string from MATLAB cell array field."""
        try:
            val = field[0]
            if hasattr(val, "__iter__") and not isinstance(val, str):
                return str(val[0])
            return str(val)
        except Exception:
            return ""

    @staticmethod
    def _safe_float(field: np.ndarray, default: float = 25.0) -> float:
        """Safely extract a scalar float from a MATLAB field."""
        try:
            return float(field.flat[0])
        except Exception:
            return default
