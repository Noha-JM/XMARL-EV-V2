"""
Tariff / Electricity Price Loader.

Purpose:
    Reads the PJM electricity price XLSX files and generates a synthetic
    time-of-use (ToU) buy/sell tariff profile usable by the environment's
    reward system.

Dataset Structure (discovered by inspection):
    Location: data/price_data/PJM Electricity Prices/PJM Electricity Prices/New folder/
    Files:
        FINAL_DATA_LAYOUT.xlsx  — main price dataset
        4model_regression.xlsx  — regression models (not used by loader)
        Variables Summary.xlsx  — metadata

    The PJM data uses XLSX format.  If openpyxl is available, it is read
    directly; otherwise the loader falls back to a synthetic ToU profile.

Synthetic ToU Fallback (always available, no pandas/openpyxl needed for tests):
    The environment needs buy and sell prices at 15-minute resolution.
    Real-world ToU tariffs have three periods:
        Off-peak  (00:00–07:00, 21:00–24:00) : low price
        Mid-peak  (07:00–17:00)               : medium price
        Peak      (17:00–21:00)               : high price
    Sell price (V2G) = buy price × sell_ratio (default 0.7)

Output DataFrame columns:
    timestep     : int — 0 to 95 (15-minute slots in a 24-hour day)
    hour         : int — 0 to 23
    buy_price    : float — electricity buy price [$/kWh]
    sell_price   : float — V2G sell price [$/kWh]
    period       : str  — 'off_peak', 'mid_peak', 'peak'

Design Rationale:
    - The XLSX parsing is opportunistic (try → catch ImportError).  This
      ensures the rest of the codebase can be tested without openpyxl.
    - The synthetic profile is physically realistic and matches typical UK/US
      ToU structures, which is sufficient for the research objectives.
    - All price constants come from the config (no hardcoding).

Usage Example:
    loader = TariffLoader(tariff_dir="data/price_data/...")
    df = loader.load()
    # df.columns: timestep, hour, buy_price, sell_price, period

    # Get profile as numpy arrays:
    buy, sell = loader.get_arrays()
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Default synthetic ToU parameters (all overridable)
# ---------------------------------------------------------------------------

_DEFAULT_TOUProfile = {
    # (start_hour_inclusive, end_hour_exclusive) → price $/kWh
    "off_peak": {"hours": [(0, 7), (21, 24)], "price": 0.08},
    "mid_peak": {"hours": [(7, 17)],           "price": 0.14},
    "peak":     {"hours": [(17, 21)],           "price": 0.28},
}

_DEFAULT_SELL_RATIO = 0.70    # sell_price = buy_price × ratio


class TariffLoader:
    """Loads electricity tariff (buy/sell price) profiles.

    Purpose:
        Generates a 96-step (24-hour × 15-min) buy/sell price profile for use
        as the reward system's price signal.  Attempts to load from PJM XLSX;
        falls back gracefully to a synthetic ToU profile.

    Inputs:
        tariff_dir: Directory containing PJM XLSX files.
        off_peak_price: Buy price during off-peak hours [$/kWh].
        mid_peak_price: Buy price during mid-peak hours [$/kWh].
        peak_price: Buy price during peak hours [$/kWh].
        sell_ratio: sell_price = buy_price × sell_ratio.
        use_synthetic: If True, always use the synthetic profile (skip XLSX).

    Outputs:
        ``load()`` → pd.DataFrame with 96 rows (one per 15-min timestep).
        ``get_arrays()`` → (buy_prices, sell_prices) as np.ndarray of shape (96,).

    Usage Example:
        loader = TariffLoader("data/price_data/.../New folder")
        df = loader.load()
        buy, sell = loader.get_arrays()
    """

    def __init__(
        self,
        tariff_dir: str | Path,
        off_peak_price: float = 0.08,
        mid_peak_price: float = 0.14,
        peak_price: float = 0.28,
        sell_ratio: float = 0.70,
        use_synthetic: bool = False,
    ) -> None:
        self.tariff_dir: Path = Path(tariff_dir)
        self.off_peak_price: float = off_peak_price
        self.mid_peak_price: float = mid_peak_price
        self.peak_price: float = peak_price
        self.sell_ratio: float = sell_ratio
        self.use_synthetic: bool = use_synthetic

        if not self.tariff_dir.exists():
            logger.warning(
                "Tariff directory not found (%s); will use synthetic profile.",
                self.tariff_dir,
            )
            self.use_synthetic = True

        for price in [off_peak_price, mid_peak_price, peak_price]:
            if price <= 0:
                raise ValueError(
                    f"All price parameters must be positive, got {price}"
                )
        if not 0.0 < sell_ratio <= 1.0:
            raise ValueError(
                f"sell_ratio must be in (0, 1], got {sell_ratio}"
            )

        logger.info(
            "TariffLoader initialised: off_peak=%.2f, mid=%.2f, peak=%.2f, "
            "sell_ratio=%.2f, synthetic=%s",
            off_peak_price, mid_peak_price, peak_price, sell_ratio, use_synthetic,
        )

    def load(self) -> pd.DataFrame:
        """Load tariff profile.

        Attempts PJM XLSX parsing first; falls back to synthetic ToU.

        Returns:
            DataFrame with 96 rows and columns:
            timestep, hour, buy_price, sell_price, period.
        """
        if not self.use_synthetic:
            df = self._try_load_pjm()
            if df is not None:
                return df
            logger.info(
                "PJM XLSX not parseable; using synthetic ToU profile."
            )

        return self._build_synthetic()

    def get_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Return buy and sell price arrays as numpy arrays.

        Returns:
            Tuple of (buy_prices, sell_prices), each of shape (96,).
        """
        df = self.load()
        return df["buy_price"].to_numpy(), df["sell_price"].to_numpy()

    def get_daily_price_stats(self) -> dict[str, float]:
        """Return summary statistics of the daily price profile.

        Returns:
            Dict with mean_buy, std_buy, min_buy, max_buy, mean_sell.
        """
        buy, sell = self.get_arrays()
        return {
            "mean_buy": float(np.mean(buy)),
            "std_buy": float(np.std(buy)),
            "min_buy": float(np.min(buy)),
            "max_buy": float(np.max(buy)),
            "mean_sell": float(np.mean(sell)),
            "peak_to_offpeak_ratio": float(np.max(buy) / np.min(buy)),
        }

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    def _try_load_pjm(self) -> pd.DataFrame | None:
        """Attempt to load and parse the PJM XLSX dataset.

        Returns the tariff DataFrame if successful, or None if openpyxl
        is unavailable or the file cannot be parsed.
        """
        xlsx_path = self.tariff_dir / "FINAL_DATA_LAYOUT.xlsx"
        if not xlsx_path.exists():
            logger.debug("PJM XLSX not found at %s", xlsx_path)
            return None

        try:
            import openpyxl  # noqa: F401 — check availability
        except ImportError:
            logger.debug(
                "openpyxl not installed; cannot read PJM XLSX. "
                "Install with: pip install openpyxl"
            )
            return None

        try:
            logger.debug("Loading PJM XLSX from %s", xlsx_path)
            raw = pd.read_excel(xlsx_path, engine="openpyxl", nrows=2000)
            logger.debug(
                "PJM XLSX loaded: %d rows, columns=%s",
                len(raw),
                raw.columns.tolist()[:10],
            )

            # Find a price column (look for LMP, PRICE, or similar)
            price_col = self._find_price_column(raw)
            if price_col is None:
                logger.debug("No price column identified in PJM XLSX.")
                return None

            # Find a datetime or hour column
            hour_col = self._find_hour_column(raw)
            if hour_col is None:
                logger.debug("No hour column identified in PJM XLSX.")
                return None

            # Build 24-hour average profile
            raw_clean = raw[[hour_col, price_col]].dropna()
            raw_clean.columns = ["hour", "price_raw"]
            raw_clean["hour"] = raw_clean["hour"].astype(int) % 24

            hourly = (
                raw_clean.groupby("hour")["price_raw"]
                .mean()
                .reindex(range(24), fill_value=raw_clean["price_raw"].mean())
            )

            # Normalise to $/kWh if values look like $/MWh (> 10)
            if hourly.max() > 10:
                hourly = hourly / 1000.0

            # Expand 24-hour to 96-step (15-min), add sell price
            return self._hourly_to_timestep_df(
                hourly.values, source="PJM_XLSX"
            )

        except Exception as exc:
            logger.debug("PJM XLSX parsing failed: %s", exc)
            return None

    def _build_synthetic(self) -> pd.DataFrame:
        """Build a synthetic time-of-use tariff profile.

        Uses the three-period ToU structure with prices from constructor args.

        Returns:
            DataFrame with 96 rows (15-min slots).
        """
        hourly = np.zeros(24)
        for hour in range(24):
            if (0 <= hour < 7) or (21 <= hour < 24):
                hourly[hour] = self.off_peak_price
                period = "off_peak"
            elif 17 <= hour < 21:
                hourly[hour] = self.peak_price
                period = "peak"
            else:
                hourly[hour] = self.mid_peak_price
                period = "mid_peak"

        df = self._hourly_to_timestep_df(hourly, source="synthetic")
        logger.debug(
            "Synthetic ToU profile built: off_peak=%.2f, mid=%.2f, peak=%.2f",
            self.off_peak_price,
            self.mid_peak_price,
            self.peak_price,
        )
        return df

    def _hourly_to_timestep_df(
        self,
        hourly_prices: np.ndarray,
        source: str = "unknown",
    ) -> pd.DataFrame:
        """Expand a 24-element hourly price array to a 96-row DataFrame.

        Each hour is repeated 4 times (for 4 × 15-min slots).
        Sell price is buy_price × sell_ratio.

        Args:
            hourly_prices: np.ndarray of shape (24,) with $/kWh prices.
            source: Label for logging.

        Returns:
            DataFrame with 96 rows.
        """
        rows = []
        for hour in range(24):
            buy = float(hourly_prices[hour])
            sell = buy * self.sell_ratio
            if (0 <= hour < 7) or (21 <= hour < 24):
                period = "off_peak"
            elif 17 <= hour < 21:
                period = "peak"
            else:
                period = "mid_peak"
            for minute_slot in range(4):
                timestep = hour * 4 + minute_slot
                rows.append(
                    {
                        "timestep": timestep,
                        "hour": hour,
                        "buy_price": buy,
                        "sell_price": sell,
                        "period": period,
                    }
                )

        df = pd.DataFrame(rows)
        logger.info(
            "TariffLoader (%s): buy range=[%.3f, %.3f], mean_buy=%.3f",
            source,
            df["buy_price"].min(),
            df["buy_price"].max(),
            df["buy_price"].mean(),
        )
        return df

    @staticmethod
    def _find_price_column(df: pd.DataFrame) -> str | None:
        """Heuristically identify the LMP/price column in the PJM DataFrame."""
        candidates = [
            col for col in df.columns
            if any(
                kw in col.upper()
                for kw in ["LMP", "PRICE", "ENERGY", "TOTAL", "LBMP"]
            )
        ]
        if candidates:
            # Prefer numeric columns
            for col in candidates:
                if pd.api.types.is_numeric_dtype(df[col]):
                    return col
        return None

    @staticmethod
    def _find_hour_column(df: pd.DataFrame) -> str | None:
        """Heuristically identify the hour-of-day column in the PJM DataFrame."""
        candidates = [
            col for col in df.columns
            if any(
                kw in col.upper()
                for kw in ["HOUR", "HE", "PERIOD", "TIME"]
            )
        ]
        for col in candidates:
            if pd.api.types.is_numeric_dtype(df[col]):
                vals = df[col].dropna()
                if vals.max() <= 24:
                    return col
        return None
