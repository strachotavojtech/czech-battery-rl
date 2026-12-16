import pytest

from battery_rl.battery import BatteryParams
from battery_rl.data import synthetic_prices, to_hourly_local
from battery_rl.features import PriceData


@pytest.fixture(scope="session")
def data() -> PriceData:
    """Four months of synthetic prices: enough history for every feature."""
    return PriceData.from_series(to_hourly_local(synthetic_prices("2024-01-01", "2024-04-30")))


@pytest.fixture
def battery() -> BatteryParams:
    return BatteryParams()
