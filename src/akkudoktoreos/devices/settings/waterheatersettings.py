"""Settings for an electric water-storage heater with selectable phase mode.

The heater has three levels per slot: off, two phases (power_w_two_phase) or
three phases (power_w_three_phase). The optimizer picks the level per slot. This
module does not control any device.
"""

from typing import Self

from pydantic import ConfigDict, Field, model_validator

from akkudoktoreos.devices.settings.devicebasesettings import DevicesBaseSettings

# Specific heat capacity of water [J/(kg K)], 1 litre is taken as 1 kg.
WATER_SPECIFIC_HEAT_J_PER_KG_K = 4186.0
JOULE_PER_KWH = 3_600_000.0



# Hot water drawn per hour of the day [kWh]: the learned profile of the HA planner
# (ww_verbrauchsprofil_kwh_h). The planner may already contain a base loss; check before use.
DEFAULT_DRAW_PROFILE_KWH_H = (
    0.206, 0.159, 0.149, 0.119, 0.137, 0.045, 0.128, 0.345,
    0.201, 0.120, 0.232, 0.173, 0.159, 0.244, 0.212, 0.107,
    0.160, 0.165, 0.194, 0.119, 0.143, 0.173, 0.151, 0.198,
)

class WaterHeaterSettings(DevicesBaseSettings):
    """Describe an electric storage heater with an off level, two-phase and three-phase level.

    Power values are electrical input in watts. The efficiency covers losses
    between electrical input and stored heat. A level with zero power is not
    available.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    power_w_two_phase: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
        description="Electrical input power in watts on two phases (level 1).",
    )
    power_w_three_phase: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
        description="Electrical input power in watts on three phases (level 2).",
    )
    tank_volume_l: float = Field(
        gt=0,
        allow_inf_nan=False,
        description="Water volume of the storage in litres.",
        json_schema_extra={"examples": [200.0]},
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
    gas_cost_per_kwh_heat: float = Field(
        default=0.149,
        ge=0,
        allow_inf_nan=False,
        description="Cost of 1 kWh of heat from the gas boiler [EUR/kWh]. Grid power is used "
        "for the heater only when it costs less than this.",
    )
    temperature_min_c: float = Field(default=37.0, allow_inf_nan=False)
    temperature_max_c: float = Field(default=75.0, allow_inf_nan=False)
    target_temperature_c: float = Field(default=65.0, allow_inf_nan=False)
    day_reserve_c: float = Field(
        default=50.0,
        allow_inf_nan=False,
        description="Water temperature wanted during the day window, whatever the time of use [°C].",
    )
    day_reserve_start_h: int = Field(default=6, ge=0, le=23, description="Start hour of the day window.")
    day_reserve_end_h: int = Field(default=22, ge=1, le=24, description="End hour of the day window (exclusive).")
    draw_profile_kwh_h: list[float] = Field(
        default_factory=lambda: list(DEFAULT_DRAW_PROFILE_KWH_H),
        min_length=24,
        max_length=24,
        description="Hot water drawn in each hour of the day [kWh], index 0 = 00:00 local time.",
    )
    electric_power_measurement_key: str | None = Field(default=None, json_schema_extra={"examples": [None]})
    temperature_measurement_key: str | None = Field(default=None, json_schema_extra={"examples": [None]})

    @model_validator(mode="after")
    def validate_power_and_temperatures(self) -> Self:
        """Require at least one power level when enabled and ordered temperatures."""
        if self.enabled and max(self.power_w_two_phase, self.power_w_three_phase) <= 0:
            raise ValueError("A level power must be greater than zero when the heater is enabled")
        if not self.temperature_min_c < self.target_temperature_c <= self.temperature_max_c:
            raise ValueError("Temperatures must satisfy min < target <= max")
        if not self.temperature_min_c <= self.day_reserve_c <= self.target_temperature_c:
            raise ValueError("The day reserve must satisfy min <= reserve <= target")
        if self.day_reserve_start_h >= self.day_reserve_end_h:
            raise ValueError("The day window must start before it ends")
        if any(value < 0 for value in self.draw_profile_kwh_h):
            raise ValueError("The draw profile must not contain negative values")
        return self

    def level_power_w(self) -> tuple[float, float, float]:
        """Return the electrical power of the levels off, two phases and three phases [W]."""
        return (0.0, self.power_w_two_phase, self.power_w_three_phase)

    def max_electric_power_w(self) -> float:
        """Return the highest electrical input power of the heater in watts."""
        return max(self.level_power_w())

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
