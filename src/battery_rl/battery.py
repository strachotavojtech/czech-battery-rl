"""Battery physics and settlement.

One place defines how the battery behaves so that the RL environment, the
optimisation baselines and the tests can never disagree about it.

Conventions (all energies in MWh per time step, measured at the grid connection):

* charging ``c`` MWh from the grid adds ``eta_charge * c`` to the state of charge;
* delivering ``d`` MWh to the grid removes ``d / eta_discharge`` from it;
* every MWh through the connection, in either direction, costs
  ``degradation_eur_per_mwh`` in battery wear.
"""

from __future__ import annotations

from dataclasses import dataclass

DISCHARGE, IDLE, CHARGE = -1, 0, 1


@dataclass(frozen=True)
class BatteryParams:
    capacity_mwh: float = 2.0
    power_mw: float = 1.0
    # keeping similar capacity/power ratio as Lipnice (120/57)
    eta_charge: float = 0.93
    eta_discharge: float = 0.93
    # -> expected efficiency is 86,5%
    degradation_eur_per_mwh: float = 5.0
    soc_init_frac: float = 0.0
    dt_h: float = 1.0

    def __post_init__(self) -> None:
        if self.capacity_mwh <= 0 or self.power_mw <= 0 or self.dt_h <= 0:
            raise ValueError("capacity, power and dt must be positive")
        if not (0 < self.eta_charge <= 1 and 0 < self.eta_discharge <= 1):
            raise ValueError("efficiencies must be in (0, 1]")
        if not 0 <= self.soc_init_frac <= 1:
            raise ValueError("soc_init_frac must be in [0, 1]")

    @property
    def max_energy_per_step(self) -> float:
        """Largest grid-side energy (MWh) that can move in one step."""
        return self.power_mw * self.dt_h

    @property
    def soc_init_mwh(self) -> float:
        return self.soc_init_frac * self.capacity_mwh


def apply_action(p: BatteryParams, soc_mwh: float, direction: int) -> tuple[float, float, float]:
    """
    Apply one of the following actions: CHARGE, DISCHARGE, IDLE
    """
    if direction == CHARGE:
        bought = min(p.max_energy_per_step, (p.capacity_mwh - soc_mwh) / p.eta_charge)
        bought = max(bought, 0.0)
        return soc_mwh + p.eta_charge * bought, bought, 0.0
    if direction == DISCHARGE:
        sold = min(p.max_energy_per_step, soc_mwh * p.eta_discharge)
        sold = max(sold, 0.0)
        return soc_mwh - sold / p.eta_discharge, 0.0, sold
    if direction == IDLE:
        return soc_mwh, 0.0, 0.0
    raise ValueError(f"unknown direction {direction!r}")


def profit(p: BatteryParams, price_eur_mwh: float, bought_mwh: float, sold_mwh: float) -> float:
    """Cash flow of one step in EUR: market revenue minus wear cost."""
    market = price_eur_mwh * (sold_mwh - bought_mwh)
    wear = p.degradation_eur_per_mwh * (sold_mwh + bought_mwh)
    return market - wear
