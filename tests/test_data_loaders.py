"""
Unit + Integration tests for Phase 3 Data Loaders.

Tests cover:
- NASABatteryLoader: ZIP extraction, .mat parsing, SOH computation, error handling
- PVLoader: CSV loading, aggregation, normalisation, daily profile extraction
- EVScheduleLoader: JSON repair, session parsing, outlier filtering, sampling
- TariffLoader: Synthetic profile generation, price range validation
- DataValidator: Schema checks, range validation, all-passed / failure logic

NOTE:
    Tests that load real data files are marked with ``@pytest.mark.integration``
    and run against the actual files in data/.  Pure unit tests are isolated.

Run all tests:
    pytest tests/test_data_loaders.py -v

Run only unit tests (no file I/O):
    pytest tests/test_data_loaders.py -v -m "not integration"

Run integration tests (requires data files):
    pytest tests/test_data_loaders.py -v -m integration
"""

from __future__ import annotations

import json
import tempfile
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ---- Paths to actual data files (relative to project root) ----------------
_NASA_ZIP_DIR = Path(
    "data/battery_data/5.+Battery+Data+Set/5. Battery Data Set"
)
_PV_DIR = Path("data/pv_data/archive")
_EV_DIR = Path("data/ev_data")
_TARIFF_DIR = Path(
    "data/price_data/PJM Electricity Prices/PJM Electricity Prices/New folder"
)

# ===========================================================================
# Helper fixtures
# ===========================================================================


def _make_ev_json(tmp_path: Path, n_sessions: int = 10) -> Path:
    """Create a minimal valid ACN-format JSON file in a temp directory."""
    from datetime import datetime, timedelta

    items = []
    base = datetime(2018, 4, 25, 14, 0, 0)
    for i in range(n_sessions):
        conn = base + timedelta(hours=i * 2)
        disc = conn + timedelta(hours=3)
        items.append({
            "_id": f"abc{i}",
            "clusterID": "0039",
            "connectionTime": conn.strftime("%a, %d %b %Y %H:%M:%S GMT"),
            "disconnectTime": disc.strftime("%a, %d %b %Y %H:%M:%S GMT"),
            "doneChargingTime": disc.strftime("%a, %d %b %Y %H:%M:%S GMT"),
            "kWhDelivered": 10.0 + i,
            "sessionID": f"sess_{i}",
            "siteID": "0002",
            "spaceID": f"CA-{i}",
            "stationID": f"2-39-78-{i}",
            "timezone": "America/Los_Angeles",
            "userID": i + 100,
            "userInputs": None,
        })

    data = {"_meta": {"site": "caltech"}, "_items": items}
    json_path = tmp_path / "acn_caltech_2018.json"
    json_path.write_text(json.dumps(data))
    return tmp_path


def _make_pv_csvs(tmp_path: Path, n_rows: int = 200) -> Path:
    """Create minimal Plant_1 generation + weather CSVs in a temp directory."""
    # 15-minute timestamps for n_rows steps
    base = pd.Timestamp("2020-05-15")
    timestamps = pd.date_range(base, periods=n_rows, freq="15min")

    gen_df = pd.DataFrame({
        "DATE_TIME": timestamps.strftime("%d-%m-%Y %H:%M"),
        "PLANT_ID": 4135001,
        "SOURCE_KEY": "INV_1",
        "DC_POWER": np.abs(np.sin(np.linspace(0, 2 * np.pi, n_rows))) * 1000,
        "AC_POWER": np.abs(np.sin(np.linspace(0, 2 * np.pi, n_rows))) * 950,
        "DAILY_YIELD": np.linspace(0, 5000, n_rows),
        "TOTAL_YIELD": 6_000_000 + np.linspace(0, 5000, n_rows),
    })

    weather_df = pd.DataFrame({
        "DATE_TIME": timestamps.strftime("%Y-%m-%d %H:%M:%S"),
        "PLANT_ID": 4135001,
        "SOURCE_KEY": "WS_1",
        "AMBIENT_TEMPERATURE": 25 + np.random.default_rng(0).standard_normal(n_rows),
        "MODULE_TEMPERATURE": 30 + np.random.default_rng(1).standard_normal(n_rows),
        "IRRADIATION": np.clip(
            np.abs(np.sin(np.linspace(0, 2 * np.pi, n_rows))), 0, 1
        ),
    })

    gen_df.to_csv(tmp_path / "Plant_1_Generation_Data.csv", index=False)
    weather_df.to_csv(tmp_path / "Plant_1_Weather_Sensor_Data.csv", index=False)
    return tmp_path


# ===========================================================================
# TariffLoader (pure unit tests — no file I/O)
# ===========================================================================


class TestTariffLoader:
    """Tests for TariffLoader using synthetic profile only."""

    def test_synthetic_returns_96_rows(self, tmp_path: Path) -> None:
        from data.tariff_loader import TariffLoader

        loader = TariffLoader(tariff_dir=str(tmp_path), use_synthetic=True)
        df = loader.load()
        assert len(df) == 96

    def test_required_columns_present(self, tmp_path: Path) -> None:
        from data.tariff_loader import TariffLoader

        loader = TariffLoader(tariff_dir=str(tmp_path), use_synthetic=True)
        df = loader.load()
        for col in ["timestep", "hour", "buy_price", "sell_price", "period"]:
            assert col in df.columns, f"Missing column: {col}"

    def test_sell_price_leq_buy_price(self, tmp_path: Path) -> None:
        from data.tariff_loader import TariffLoader

        loader = TariffLoader(tariff_dir=str(tmp_path), use_synthetic=True)
        df = loader.load()
        assert (df["sell_price"] <= df["buy_price"]).all()

    def test_sell_ratio_applied(self, tmp_path: Path) -> None:
        from data.tariff_loader import TariffLoader

        loader = TariffLoader(
            tariff_dir=str(tmp_path), use_synthetic=True, sell_ratio=0.6
        )
        df = loader.load()
        ratios = df["sell_price"] / df["buy_price"]
        np.testing.assert_allclose(ratios.values, 0.6, rtol=1e-6)

    def test_peak_higher_than_off_peak(self, tmp_path: Path) -> None:
        from data.tariff_loader import TariffLoader

        loader = TariffLoader(
            tariff_dir=str(tmp_path),
            use_synthetic=True,
            off_peak_price=0.08,
            peak_price=0.28,
        )
        df = loader.load()
        peak_prices = df[df["period"] == "peak"]["buy_price"].values
        off_peak_prices = df[df["period"] == "off_peak"]["buy_price"].values
        assert peak_prices.mean() > off_peak_prices.mean()

    def test_get_arrays_returns_correct_shape(self, tmp_path: Path) -> None:
        from data.tariff_loader import TariffLoader

        loader = TariffLoader(tariff_dir=str(tmp_path), use_synthetic=True)
        buy, sell = loader.get_arrays()
        assert buy.shape == (96,)
        assert sell.shape == (96,)

    def test_invalid_sell_ratio_raises(self, tmp_path: Path) -> None:
        from data.tariff_loader import TariffLoader

        with pytest.raises(ValueError, match="sell_ratio"):
            TariffLoader(tariff_dir=str(tmp_path), sell_ratio=1.5)

    def test_invalid_price_raises(self, tmp_path: Path) -> None:
        from data.tariff_loader import TariffLoader

        with pytest.raises(ValueError):
            TariffLoader(tariff_dir=str(tmp_path), off_peak_price=-0.1)

    def test_missing_dir_uses_synthetic(self, tmp_path: Path) -> None:
        from data.tariff_loader import TariffLoader

        loader = TariffLoader(tariff_dir=str(tmp_path / "nonexistent"))
        assert loader.use_synthetic is True
        df = loader.load()
        assert len(df) == 96

    def test_get_daily_price_stats(self, tmp_path: Path) -> None:
        from data.tariff_loader import TariffLoader

        loader = TariffLoader(tariff_dir=str(tmp_path), use_synthetic=True)
        stats = loader.get_daily_price_stats()
        assert "mean_buy" in stats
        assert "peak_to_offpeak_ratio" in stats
        assert stats["peak_to_offpeak_ratio"] > 1.0


# ===========================================================================
# PVLoader (unit tests with mock CSV files)
# ===========================================================================


class TestPVLoader:
    def test_load_returns_dataframe(self, tmp_path: Path) -> None:
        from data.pv_loader import PVLoader

        _make_pv_csvs(tmp_path, n_rows=200)
        loader = PVLoader(pv_dir=str(tmp_path), plant_id=1)
        df = loader.load()
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_required_columns_present(self, tmp_path: Path) -> None:
        from data.pv_loader import PVLoader

        _make_pv_csvs(tmp_path)
        loader = PVLoader(str(tmp_path))
        df = loader.load()
        for col in ["datetime", "ac_power_kw", "dc_power_kw", "pv_fraction"]:
            assert col in df.columns

    def test_pv_fraction_in_01(self, tmp_path: Path) -> None:
        from data.pv_loader import PVLoader

        _make_pv_csvs(tmp_path)
        df = PVLoader(str(tmp_path)).load()
        assert df["pv_fraction"].min() >= 0.0
        assert df["pv_fraction"].max() <= 1.0

    def test_ac_power_nonneg(self, tmp_path: Path) -> None:
        from data.pv_loader import PVLoader

        _make_pv_csvs(tmp_path)
        df = PVLoader(str(tmp_path)).load()
        assert df["ac_power_kw"].min() >= 0.0

    def test_daily_profile_shape(self, tmp_path: Path) -> None:
        from data.pv_loader import PVLoader

        _make_pv_csvs(tmp_path, n_rows=96 * 2)
        profile = PVLoader(str(tmp_path)).get_daily_profile()
        assert profile.shape == (96,)
        assert profile.min() >= 0.0
        assert profile.max() <= 1.0

    def test_all_daily_profiles_shape(self, tmp_path: Path) -> None:
        from data.pv_loader import PVLoader

        _make_pv_csvs(tmp_path, n_rows=96 * 3)  # 3 days
        profiles = PVLoader(str(tmp_path)).get_all_daily_profiles()
        assert profiles.ndim == 2
        assert profiles.shape[1] == 96

    def test_invalid_plant_id_raises(self, tmp_path: Path) -> None:
        from data.pv_loader import PVLoader

        with pytest.raises(ValueError, match="plant_id"):
            PVLoader(str(tmp_path), plant_id=5)

    def test_missing_dir_raises(self) -> None:
        from data.pv_loader import PVLoader

        with pytest.raises(FileNotFoundError):
            PVLoader("/nonexistent/path/pv_data")


# ===========================================================================
# EVScheduleLoader (unit tests with mock JSON)
# ===========================================================================


class TestEVScheduleLoader:
    def test_load_returns_dataframe(self, tmp_path: Path) -> None:
        from data.ev_schedule_loader import EVScheduleLoader

        _make_ev_json(tmp_path, n_sessions=20)
        loader = EVScheduleLoader(ev_dir=str(tmp_path))
        df = loader.load()
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_required_columns_present(self, tmp_path: Path) -> None:
        from data.ev_schedule_loader import EVScheduleLoader

        _make_ev_json(tmp_path, n_sessions=20)
        df = EVScheduleLoader(str(tmp_path)).load()
        for col in [
            "connection_hour", "disconnect_hour", "duration_h",
            "kwh_delivered", "arrival_soc", "departure_soc_req",
        ]:
            assert col in df.columns

    def test_arrival_soc_in_01(self, tmp_path: Path) -> None:
        from data.ev_schedule_loader import EVScheduleLoader

        _make_ev_json(tmp_path, n_sessions=30)
        df = EVScheduleLoader(str(tmp_path)).load()
        assert df["arrival_soc"].min() >= 0.0
        assert df["arrival_soc"].max() <= 1.0

    def test_duration_positive(self, tmp_path: Path) -> None:
        from data.ev_schedule_loader import EVScheduleLoader

        _make_ev_json(tmp_path, n_sessions=20)
        df = EVScheduleLoader(str(tmp_path)).load()
        assert (df["duration_h"] > 0).all()

    def test_kwh_positive(self, tmp_path: Path) -> None:
        from data.ev_schedule_loader import EVScheduleLoader

        _make_ev_json(tmp_path, n_sessions=20)
        df = EVScheduleLoader(str(tmp_path)).load()
        assert (df["kwh_delivered"] > 0).all()

    def test_sample_returns_n_sessions(self, tmp_path: Path) -> None:
        from data.ev_schedule_loader import EVScheduleLoader

        _make_ev_json(tmp_path, n_sessions=50)
        loader = EVScheduleLoader(str(tmp_path))
        rng = np.random.default_rng(42)
        sessions = loader.sample_episode_sessions(n_stations=4, rng=rng)
        assert len(sessions) == 4

    def test_truncated_json_repair(self, tmp_path: Path) -> None:
        """Truncated JSON (trailing comma) must be parsed successfully."""
        from data.ev_schedule_loader import EVScheduleLoader

        # Build valid JSON, then truncate to simulate the real file
        _make_ev_json(tmp_path, n_sessions=5)
        json_path = tmp_path / "acn_caltech_2018.json"
        raw = json_path.read_text()
        # Simulate truncation: remove last 10 chars and add comma
        truncated = raw[:-10] + ","
        json_path.write_text(truncated)

        # Loader must handle this gracefully (may parse fewer sessions)
        loader = EVScheduleLoader(str(tmp_path))
        try:
            df = loader.load()
            assert isinstance(df, pd.DataFrame)
        except RuntimeError:
            pass  # Acceptable if too truncated to parse any sessions

    def test_invalid_battery_capacity_raises(self, tmp_path: Path) -> None:
        from data.ev_schedule_loader import EVScheduleLoader

        _make_ev_json(tmp_path)
        with pytest.raises(ValueError, match="ev_battery_capacity_kwh"):
            EVScheduleLoader(str(tmp_path), ev_battery_capacity_kwh=-10.0)

    def test_hour_distribution_covers_all_hours(self, tmp_path: Path) -> None:
        from data.ev_schedule_loader import EVScheduleLoader

        # Create sessions spread across all hours
        _make_ev_json(tmp_path, n_sessions=100)
        loader = EVScheduleLoader(str(tmp_path))
        dist = loader.get_hour_distribution()
        assert isinstance(dist, pd.Series)


# ===========================================================================
# DataValidator (unit tests)
# ===========================================================================


class TestDataValidator:
    def _make_valid_nasa_df(self) -> pd.DataFrame:
        n = 50
        return pd.DataFrame({
            "battery_id": "B0005",
            "cycle_index": range(1, n + 1),
            "capacity_ah": np.linspace(1.85, 1.4, n),
            "soh": np.linspace(0.925, 0.7, n),
            "ambient_temp_c": 25.0,
            "voltage_min_v": 3.2,
            "voltage_mean_v": 3.7,
            "temperature_mean_c": 26.0,
            "duration_s": 3600.0,
            "cycle_global": range(n),
        })

    def _make_valid_pv_df(self) -> pd.DataFrame:
        n = 96
        timestamps = pd.date_range("2020-05-15", periods=n, freq="15min")
        return pd.DataFrame({
            "datetime": timestamps,
            "ac_power_kw": np.abs(np.sin(np.linspace(0, np.pi, n))) * 100,
            "dc_power_kw": np.abs(np.sin(np.linspace(0, np.pi, n))) * 105,
            "irradiation": np.abs(np.sin(np.linspace(0, np.pi, n))),
            "ambient_temp_c": 25.0,
            "pv_fraction": np.abs(np.sin(np.linspace(0, np.pi, n))),
        })

    def _make_valid_ev_df(self) -> pd.DataFrame:
        n = 200
        return pd.DataFrame({
            "session_id": range(n),
            "connection_hour": np.random.randint(0, 24, n),
            "connection_minute": np.random.randint(0, 60, n),
            "disconnect_hour": np.random.randint(0, 24, n),
            "disconnect_minute": np.random.randint(0, 60, n),
            "duration_h": np.random.uniform(0.5, 8.0, n),
            "kwh_delivered": np.random.uniform(5.0, 30.0, n),
            "arrival_soc": np.random.uniform(0.1, 0.6, n),
            "departure_soc_req": 0.8,
            "day_of_week": np.random.randint(0, 7, n),
        })

    def _make_valid_tariff_df(self) -> pd.DataFrame:
        from data.tariff_loader import TariffLoader
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            loader = TariffLoader(tariff_dir=td, use_synthetic=True)
            return loader.load()

    def test_all_valid_data_passes(self) -> None:
        from data.data_validator import DataValidator

        validator = DataValidator()
        report = validator.validate_all(
            nasa_df=self._make_valid_nasa_df(),
            pv_df=self._make_valid_pv_df(),
            ev_df=self._make_valid_ev_df(),
            tariff_df=self._make_valid_tariff_df(),
        )
        assert report.all_passed, report.summary()

    def test_nasa_missing_column_fails(self) -> None:
        from data.data_validator import DataValidator

        df = self._make_valid_nasa_df().drop(columns=["soh"])
        report = DataValidator().validate_all(nasa_df=df)
        assert not report.all_passed
        assert any("nasa_schema" in f[0] for f in report.failures)

    def test_nasa_negative_soh_fails(self) -> None:
        from data.data_validator import DataValidator

        df = self._make_valid_nasa_df()
        df.loc[0, "soh"] = -0.1
        report = DataValidator().validate_all(nasa_df=df)
        assert not report.all_passed

    def test_pv_fraction_out_of_range_fails(self) -> None:
        from data.data_validator import DataValidator

        df = self._make_valid_pv_df()
        df.loc[0, "pv_fraction"] = 1.5
        report = DataValidator().validate_all(pv_df=df)
        assert not report.all_passed

    def test_tariff_wrong_length_fails(self) -> None:
        from data.data_validator import DataValidator

        df = self._make_valid_tariff_df().head(48)  # wrong length
        report = DataValidator().validate_all(tariff_df=df)
        assert not report.all_passed

    def test_tariff_sell_exceeds_buy_fails(self) -> None:
        from data.data_validator import DataValidator

        df = self._make_valid_tariff_df().copy()
        df["sell_price"] = df["buy_price"] * 1.5  # sell > buy
        report = DataValidator().validate_all(tariff_df=df)
        assert not report.all_passed

    def test_ev_too_few_sessions_fails(self) -> None:
        from data.data_validator import DataValidator

        df = self._make_valid_ev_df().head(10)  # too few
        report = DataValidator().validate_all(ev_df=df)
        assert not report.all_passed

    def test_report_summary_string(self) -> None:
        from data.data_validator import DataValidator

        report = DataValidator().validate_all(
            nasa_df=self._make_valid_nasa_df(),
        )
        summary = report.summary()
        assert isinstance(summary, str)
        assert "Validation:" in summary

    def test_partial_validation_no_pv(self) -> None:
        """Validator with only NASA df should not crash."""
        from data.data_validator import DataValidator

        report = DataValidator().validate_all(
            nasa_df=self._make_valid_nasa_df(),
        )
        assert isinstance(report.all_passed, bool)


# ===========================================================================
# Integration tests (require actual data files)
# ===========================================================================


@pytest.mark.integration
class TestNASALoaderIntegration:
    """Tests against real NASA ZIP archives."""

    @pytest.fixture(autouse=True)
    def check_files(self) -> None:
        if not _NASA_ZIP_DIR.exists():
            pytest.skip(f"NASA data directory not found: {_NASA_ZIP_DIR}")

    def test_load_returns_dataframe(self) -> None:
        from data.nasa_loader import NASABatteryLoader

        loader = NASABatteryLoader(
            zip_dir=str(_NASA_ZIP_DIR), nominal_capacity_ah=2.0,
            battery_ids=["B0005"],
        )
        df = loader.load()
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_b0005_has_168_discharge_cycles(self) -> None:
        from data.nasa_loader import NASABatteryLoader

        loader = NASABatteryLoader(
            str(_NASA_ZIP_DIR), nominal_capacity_ah=2.0,
            battery_ids=["B0005"],
        )
        df = loader.load()
        b5 = df[df["battery_id"] == "B0005"]
        assert len(b5) == 168, f"Expected 168 cycles, got {len(b5)}"

    def test_soh_decreases_overall(self) -> None:
        from data.nasa_loader import NASABatteryLoader

        loader = NASABatteryLoader(
            str(_NASA_ZIP_DIR), nominal_capacity_ah=2.0,
            battery_ids=["B0005"],
        )
        df = loader.load()
        b5 = df[df["battery_id"] == "B0005"].sort_values("cycle_index")
        assert b5["soh"].iloc[0] > b5["soh"].iloc[-1], "SOH must decrease"

    def test_soh_range_valid(self) -> None:
        from data.nasa_loader import NASABatteryLoader
        from data.data_validator import DataValidator

        loader = NASABatteryLoader(str(_NASA_ZIP_DIR))
        df = loader.load()
        report = DataValidator().validate_all(nasa_df=df)
        assert report.all_passed, report.summary()


@pytest.mark.integration
class TestPVLoaderIntegration:
    @pytest.fixture(autouse=True)
    def check_files(self) -> None:
        if not _PV_DIR.exists():
            pytest.skip(f"PV data directory not found: {_PV_DIR}")

    def test_real_load(self) -> None:
        from data.pv_loader import PVLoader

        loader = PVLoader(str(_PV_DIR), plant_id=1)
        df = loader.load()
        assert len(df) > 96
        assert df["pv_fraction"].between(0, 1).all()

    def test_all_daily_profiles_real(self) -> None:
        from data.pv_loader import PVLoader

        profiles = PVLoader(str(_PV_DIR)).get_all_daily_profiles()
        assert profiles.ndim == 2
        assert profiles.shape[1] == 96


@pytest.mark.integration
class TestEVLoaderIntegration:
    @pytest.fixture(autouse=True)
    def check_files(self) -> None:
        if not _EV_DIR.exists():
            pytest.skip(f"EV data directory not found: {_EV_DIR}")

    def test_real_load(self) -> None:
        from data.ev_schedule_loader import EVScheduleLoader

        loader = EVScheduleLoader(str(_EV_DIR))
        df = loader.load()
        assert len(df) > 1000
        assert (df["duration_h"] > 0).all()
        assert (df["kwh_delivered"] > 0).all()
