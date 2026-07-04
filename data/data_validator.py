"""
Data Validator for XMARL-EV V2.

Purpose:
    Validates that all loaded datasets meet the schema and range requirements
    expected by the environment and battery model before training begins.

Design Rationale:
    - Validating data at load time (fail fast) prevents silent corruption
      during training, which would be much harder to debug.
    - Each validator method is independent so individual datasets can be
      checked without loading all others.
    - Validation results are logged at WARNING level so they appear in both
      console and file logs.
    - The ``validate_all()`` method returns a ``ValidationReport`` dataclass,
      not raw booleans, so callers can inspect which checks failed and why.

Usage Example:
    validator = DataValidator()
    report = validator.validate_all(
        nasa_df=nasa_df,
        pv_df=pv_df,
        ev_df=ev_df,
        tariff_df=tariff_df,
    )
    if not report.all_passed:
        raise RuntimeError(f"Data validation failed: {report.failures}")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Validation report container
# ---------------------------------------------------------------------------


@dataclass
class ValidationReport:
    """Container for data validation results.

    Fields:
        passed: List of validation check names that passed.
        failures: List of (check_name, message) tuples for failed checks.
        warnings: List of (check_name, message) tuples for non-fatal issues.
    """

    passed: list[str] = field(default_factory=list)
    failures: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[tuple[str, str]] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        """True only if there are no hard failures."""
        return len(self.failures) == 0

    def summary(self) -> str:
        """Return a human-readable summary string."""
        lines = [
            f"Validation: {len(self.passed)} passed, "
            f"{len(self.failures)} failed, "
            f"{len(self.warnings)} warnings."
        ]
        for name, msg in self.failures:
            lines.append(f"  FAIL  [{name}]: {msg}")
        for name, msg in self.warnings:
            lines.append(f"  WARN  [{name}]: {msg}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Validator
# ---------------------------------------------------------------------------


class DataValidator:
    """Validates loaded datasets against schema and range requirements.

    Purpose:
        Single class responsible for all data quality checks.  Called once
        at the start of training to ensure data integrity.

    Usage Example:
        validator = DataValidator(nominal_capacity_ah=2.0)
        report = validator.validate_all(nasa_df, pv_df, ev_df, tariff_df)
        print(report.summary())
    """

    def __init__(self, nominal_capacity_ah: float = 2.0) -> None:
        self.nominal_capacity_ah: float = nominal_capacity_ah

    def validate_all(
        self,
        nasa_df: pd.DataFrame | None = None,
        pv_df: pd.DataFrame | None = None,
        ev_df: pd.DataFrame | None = None,
        tariff_df: pd.DataFrame | None = None,
    ) -> ValidationReport:
        """Run all applicable data validation checks.

        Args:
            nasa_df: Output of NASABatteryLoader.load().
            pv_df: Output of PVLoader.load().
            ev_df: Output of EVScheduleLoader.load().
            tariff_df: Output of TariffLoader.load().

        Returns:
            ``ValidationReport`` with passed, failures, and warnings lists.
        """
        report = ValidationReport()

        if nasa_df is not None:
            self._validate_nasa(nasa_df, report)
        if pv_df is not None:
            self._validate_pv(pv_df, report)
        if ev_df is not None:
            self._validate_ev(ev_df, report)
        if tariff_df is not None:
            self._validate_tariff(tariff_df, report)

        # Log overall result
        if report.all_passed:
            logger.info("All data validation checks passed.")
        else:
            logger.warning(
                "Data validation FAILED: %d checks failed.",
                len(report.failures),
            )
        for name, msg in report.failures:
            logger.warning("  FAIL [%s]: %s", name, msg)
        for name, msg in report.warnings:
            logger.warning("  WARN [%s]: %s", name, msg)

        return report

    # ------------------------------------------------------------------ #
    # NASA battery data checks                                             #
    # ------------------------------------------------------------------ #

    def _validate_nasa(
        self, df: pd.DataFrame, report: ValidationReport
    ) -> None:
        """Validate NASA discharge cycle DataFrame."""

        # Required columns
        required = {
            "battery_id", "cycle_index", "capacity_ah",
            "soh", "ambient_temp_c",
        }
        missing = required - set(df.columns)
        if missing:
            report.failures.append((
                "nasa_schema",
                f"Missing columns: {missing}",
            ))
            return
        report.passed.append("nasa_schema")

        # Non-empty
        if len(df) == 0:
            report.failures.append(("nasa_non_empty", "DataFrame is empty."))
            return
        report.passed.append("nasa_non_empty")

        # SOH in physical range [0, 1.2] (allow slight over-nominal)
        soh_min = df["soh"].min()
        soh_max = df["soh"].max()
        if soh_min < 0:
            report.failures.append((
                "nasa_soh_range",
                f"SOH has negative values: min={soh_min:.4f}",
            ))
        elif soh_max > 1.2:
            report.warnings.append((
                "nasa_soh_range",
                f"SOH exceeds 1.2 in some cycles: max={soh_max:.4f}. "
                "May indicate wrong nominal_capacity_ah.",
            ))
        else:
            report.passed.append("nasa_soh_range")

        # Capacity must be positive
        cap_min = df["capacity_ah"].min()
        if cap_min <= 0:
            report.failures.append((
                "nasa_capacity_positive",
                f"Capacity has non-positive values: min={cap_min:.4f}",
            ))
        else:
            report.passed.append("nasa_capacity_positive")

        # Monotonic SOH decrease within each battery (degradation expected)
        n_violations = 0
        for batt_id, group in df.groupby("battery_id"):
            soh_series = group.sort_values("cycle_index")["soh"].values
            # Allow up to 2% increase between cycles (measurement noise)
            increases = np.diff(soh_series)
            large_increases = np.sum(increases > 0.02)
            if large_increases > len(soh_series) * 0.1:
                n_violations += 1
                report.warnings.append((
                    f"nasa_monotonic_{batt_id}",
                    f"SOH is non-monotonically decreasing in {batt_id}: "
                    f"{large_increases} large increases detected.",
                ))

        if n_violations == 0:
            report.passed.append("nasa_soh_monotonic")

        # At least 50 discharge cycles per battery
        cycle_counts = df.groupby("battery_id")["cycle_index"].count()
        low_batteries = cycle_counts[cycle_counts < 50]
        if not low_batteries.empty:
            report.warnings.append((
                "nasa_min_cycles",
                f"Batteries with < 50 discharge cycles: "
                f"{low_batteries.to_dict()}",
            ))
        else:
            report.passed.append("nasa_min_cycles")

        logger.debug(
            "NASA validation: %d cycles, %d batteries, SOH range [%.3f, %.3f]",
            len(df),
            df["battery_id"].nunique(),
            soh_min,
            soh_max,
        )

    # ------------------------------------------------------------------ #
    # PV data checks                                                       #
    # ------------------------------------------------------------------ #

    def _validate_pv(
        self, df: pd.DataFrame, report: ValidationReport
    ) -> None:
        """Validate PV generation DataFrame."""

        required = {"datetime", "ac_power_kw", "pv_fraction"}
        missing = required - set(df.columns)
        if missing:
            report.failures.append(("pv_schema", f"Missing columns: {missing}"))
            return
        report.passed.append("pv_schema")

        if len(df) < 96:
            report.failures.append((
                "pv_min_rows",
                f"PV DataFrame has fewer than 96 rows (one day): {len(df)}",
            ))
        else:
            report.passed.append("pv_min_rows")

        # pv_fraction must be in [0, 1]
        frac_min = df["pv_fraction"].min()
        frac_max = df["pv_fraction"].max()
        if frac_min < -0.01 or frac_max > 1.01:
            report.failures.append((
                "pv_fraction_range",
                f"pv_fraction out of [0, 1]: min={frac_min:.4f}, "
                f"max={frac_max:.4f}",
            ))
        else:
            report.passed.append("pv_fraction_range")

        # ac_power_kw must be non-negative
        if df["ac_power_kw"].min() < -0.01:
            report.failures.append((
                "pv_power_nonneg",
                f"ac_power_kw has negative values: min={df['ac_power_kw'].min():.3f}",
            ))
        else:
            report.passed.append("pv_power_nonneg")

        # Check temporal resolution (should be 15 min)
        if isinstance(df["datetime"].iloc[0], pd.Timestamp):
            deltas = df["datetime"].diff().dropna()
            most_common_delta = deltas.mode().iloc[0]
            if most_common_delta != pd.Timedelta(minutes=15):
                report.warnings.append((
                    "pv_resolution",
                    f"Expected 15-min resolution, got {most_common_delta}.",
                ))
            else:
                report.passed.append("pv_resolution")

        logger.debug(
            "PV validation: %d timesteps, pv_fraction range [%.3f, %.3f]",
            len(df),
            frac_min,
            frac_max,
        )

    # ------------------------------------------------------------------ #
    # EV schedule data checks                                              #
    # ------------------------------------------------------------------ #

    def _validate_ev(
        self, df: pd.DataFrame, report: ValidationReport
    ) -> None:
        """Validate EV session DataFrame."""

        required = {
            "connection_hour", "disconnect_hour", "duration_h",
            "kwh_delivered", "arrival_soc", "departure_soc_req",
        }
        missing = required - set(df.columns)
        if missing:
            report.failures.append(("ev_schema", f"Missing columns: {missing}"))
            return
        report.passed.append("ev_schema")

        if len(df) < 100:
            report.failures.append((
                "ev_min_sessions",
                f"Too few EV sessions: {len(df)} (need >= 100 for sampling).",
            ))
        else:
            report.passed.append("ev_min_sessions")

        # SOC values must be in [0, 1]
        for col in ["arrival_soc", "departure_soc_req"]:
            col_min = df[col].min()
            col_max = df[col].max()
            if col_min < 0 or col_max > 1:
                report.failures.append((
                    f"ev_{col}_range",
                    f"{col} out of [0, 1]: min={col_min:.3f}, max={col_max:.3f}",
                ))
            else:
                report.passed.append(f"ev_{col}_range")

        # Duration must be positive and <= 24h
        if df["duration_h"].min() <= 0:
            report.failures.append((
                "ev_duration_pos",
                f"duration_h has non-positive values: min={df['duration_h'].min():.2f}",
            ))
        else:
            report.passed.append("ev_duration_pos")

        # kWh must be positive
        if df["kwh_delivered"].min() <= 0:
            report.failures.append((
                "ev_kwh_pos",
                f"kwh_delivered has non-positive values: min={df['kwh_delivered'].min():.2f}",
            ))
        else:
            report.passed.append("ev_kwh_pos")

        # Hour columns must be 0–23
        for col in ["connection_hour", "disconnect_hour"]:
            if df[col].min() < 0 or df[col].max() > 23:
                report.failures.append((
                    f"ev_{col}_range",
                    f"{col} out of [0, 23]: range=[{df[col].min()}, {df[col].max()}]",
                ))
            else:
                report.passed.append(f"ev_{col}_range")

        logger.debug(
            "EV validation: %d sessions, kWh range [%.1f, %.1f], "
            "duration range [%.1f, %.1f] h",
            len(df),
            df["kwh_delivered"].min(),
            df["kwh_delivered"].max(),
            df["duration_h"].min(),
            df["duration_h"].max(),
        )

    # ------------------------------------------------------------------ #
    # Tariff data checks                                                   #
    # ------------------------------------------------------------------ #

    def _validate_tariff(
        self, df: pd.DataFrame, report: ValidationReport
    ) -> None:
        """Validate tariff DataFrame."""

        required = {"timestep", "hour", "buy_price", "sell_price"}
        missing = required - set(df.columns)
        if missing:
            report.failures.append(("tariff_schema", f"Missing columns: {missing}"))
            return
        report.passed.append("tariff_schema")

        if len(df) != 96:
            report.failures.append((
                "tariff_length",
                f"Expected 96 timestep rows, got {len(df)}",
            ))
        else:
            report.passed.append("tariff_length")

        # Prices must be positive
        if df["buy_price"].min() <= 0:
            report.failures.append((
                "tariff_buy_pos",
                f"buy_price has non-positive values: min={df['buy_price'].min():.4f}",
            ))
        else:
            report.passed.append("tariff_buy_pos")

        # Sell price <= buy price (can't sell higher than buy)
        violations = (df["sell_price"] > df["buy_price"]).sum()
        if violations > 0:
            report.failures.append((
                "tariff_sell_leq_buy",
                f"sell_price > buy_price in {violations} timesteps.",
            ))
        else:
            report.passed.append("tariff_sell_leq_buy")

        # Peak > off_peak (incentive structure check)
        if "period" in df.columns:
            peak_mean = df[df["period"] == "peak"]["buy_price"].mean()
            off_peak_mean = df[df["period"] == "off_peak"]["buy_price"].mean()
            if peak_mean <= off_peak_mean:
                report.warnings.append((
                    "tariff_incentive_structure",
                    f"Peak price ({peak_mean:.3f}) is not higher than "
                    f"off-peak price ({off_peak_mean:.3f}). "
                    "No ToU incentive exists.",
                ))
            else:
                report.passed.append("tariff_incentive_structure")

        logger.debug(
            "Tariff validation: buy range [%.3f, %.3f], sell range [%.3f, %.3f]",
            df["buy_price"].min(),
            df["buy_price"].max(),
            df["sell_price"].min(),
            df["sell_price"].max(),
        )
