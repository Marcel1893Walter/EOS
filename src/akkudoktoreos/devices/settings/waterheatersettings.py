"""Settings for an electric water-storage heater with selectable phase mode.

The heater is one load. Its electrical power depends on how many phases are
switched on: two phases or three phases, each with its own power value. The
phase choice is physical wiring, not an optimizer decision. This module does
not control any device.
"""

from typing import Literal, Self

from pydantic import ConfigDict, Field, model_validator

from akkudoktoreos.devices.settings.devicebasesettings import DevicesBaseSettings

# Specific heat capacity of water [J/(kg K)], 1 litre is taken as 1 kg.
WATER_SPECIFIC_HEAT_J_PER_KG_K = 4186.0
JOULE_PER_KWH = 3_600_000.0


class WaterHeaterSettings(DevicesBaseSettings):
    """Describe an electric storage heater that can run on two or three phases.

    Power values are electrical input in watts. The efficiency covers losses
    between electrical input and stored heat. No power is inferred from the
    other phase setting.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    phases: Literal[2, 3] = Field(
        default=2,
        description="Number of phases switched on: 2 or 3.",
    )
    power_w_two_phase: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
        description="Electrical input power in watts with two phases switched on.",
    )
    power_w_three_phase: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
        description="Electrical input power in watts with three phases switched on.",
    )
    tank_volume_l: float = Field(
        gt=0,
        allow_inf_nan=False,
        description="Water volume of the storage in litres.",
    )
    efficiency: float = Field(
        default=0.85,
        gt=0,
        le=1,
        allow_inf_nan=False,
        description="Share of electrical input energy that ends up as stored heat.",
    )
    loss_w_per_k: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
        description="Heat loss of the tank to the ambient [W/K]. Zero means no loss modelled.",
    )
    ambient_c: float = Field(
        default=20.0,
        allow_inf_nan=False,
        description="Ambient temperature of the tank for the heat loss [°C].",
    )
    temperature_min_c: float = Field(default=10.0, allow_inf_nan=False)
    temperature_max_c: float = Field(default=75.0, allow_inf_nan=False)
    target_temperature_c: float = Field(default=65.0, allow_inf_nan=False)
    electric_power_measurement_key: str | None = None
    temperature_measurement_key: str | None = None

    @model_validator(mode="after")
    def validate_power_and_temperatures(self) -> Self:
        """Require a power value for the selected phase mode and ordered temperatures."""
        if self.enabled:
            selected = self.power_w_two_phase if self.phases == 2 else self.power_w_three_phase
            if selected <= 0:
                raise ValueError(f"Power for {self.phases} phases must be greater than zero")
        if not self.temperature_min_c < self.target_temperature_c <= self.temperature_max_c:
            raise ValueError("Temperatures must satisfy min < target <= max")
        return self

    def max_electric_power_w(self) -> float:
        """Return the electrical input power for the selected phase mode in watts."""
        return self.power_w_two_phase if self.phases == 2 else self.power_w_three_phase

    def stored_heat_kwh(self, from_temperature_c: float, to_temperature_c: float) -> float:
        """Return the heat in kWh needed to warm the tank between two temperatures.

        Args:
            from_temperature_c: Current mean water temperature in degrees Celsius.
            to_temperature_c: Target mean water temperature in degrees Celsius.

        Returns:
            Stored heat in kWh; zero if the target is not above the current temperature.
        """
        delta = to_temperature_c - from_temperature_c
        if delta <= 0:
            return 0.0
        mass_kg = self.tank_volume_l
        return mass_kg * WATER_SPECIFIC_HEAT_J_PER_KG_K * delta / JOULE_PER_KWH

    def electric_energy_kwh(self, from_temperature_c: float, to_temperature_c: float) -> float:
        """Return the electrical energy in kWh to warm the tank, including losses.

        Args:
            from_temperature_c: Current mean water temperature in degrees Celsius.
            to_temperature_c: Target mean water temperature in degrees Celsius.

        Returns:
            Electrical energy in kWh drawn from the grid or PV.
        """
        return self.stored_heat_kwh(from_temperature_c, to_temperature_c) / self.efficiency

    def runtime_hours(self, from_temperature_c: float, to_temperature_c: float) -> float:
        """Return the run time in hours at the selected phase mode's power.

        Args:
            from_temperature_c: Current mean water temperature in degrees Celsius.
            to_temperature_c: Target mean water temperature in degrees Celsius.

        Returns:
            Run time in hours; infinite if the selected power is zero.
        """
        power_kw = self.max_electric_power_w() / 1000.0
        if power_kw <= 0:
            return float("inf")
        return self.electric_energy_kwh(from_temperature_c, to_temperature_c) / power_kw
