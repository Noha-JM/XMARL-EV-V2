from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.config_loader import ConfigLoader
from environment.charging_station_env import ChargingStationEnvironment

loader = ConfigLoader("config")
config = loader.load_all()

print("Config loaded")

env = ChargingStationEnvironment(
    config=config,
    use_synthetic_data=False,
)

print("Environment created")

obs, info = env.reset(seed=42)

print("Environment reset successfully")
print(obs.keys())