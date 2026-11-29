"""Published figures for the real car that the simulation is compared with.

Everything here was measured or claimed by someone else; nothing is my estimate.  ``confidence``
is how sure I am that I have the figure right: "high" = read in the source or quoted
consistently by several, "low" = second-hand (forum posts, search snippets).

The US road tests are of 1993 cars.  R1 = the package with stiffer dampers, spoilers and the
Bridgestone Expedia S-07 tyres that the simulated car has; Touring = softer, different tyres.
Car and Driver and Motor Trend subtract a one-foot rollout from their acceleration times;
Road & Track did not at the time.
"""

from __future__ import annotations

from dataclasses import dataclass

MPH = 0.44704
FT = 0.3048

RT = "Road & Track, April 1992"
MT = "Motor Trend, July/August 1993"
CD = "Car and Driver, September 1993"
AW = "AutoWeek, 1993"
UK = "Mazda UK brochure, 1993"
BRIEF = "task brief (source not given)"


@dataclass(frozen=True)
class Figure:
    key: str            # which simulated quantity it is compared with
    value: float
    unit: str
    source: str
    car: str = "R1"
    confidence: str = "high"
    note: str = ""


FIGURES: tuple[Figure, ...] = (
    # ---- mass
    Figure("curb_mass_kg", 2840 * 0.45359237, "kg", CD, note="as weighed, 2840 lb; Mazda quotes 2800 lb for the base car"),
    Figure("front_weight_pct_curb", 50.0, "%", "Mazda; " + CD, note="Road & Track measured 48/52 with the driver aboard"),
    Figure("front_weight_pct", 48.0, "%", RT, car="Touring", note="with driver"),
    # ---- engine
    Figure("peak_torque_nm", 294.0, "Nm", "Mazda (294 Nm at 5000 rpm)"),
    Figure("peak_power_kw", 190.0, "kW", "Mazda (255 PS at 6500 rpm)"),
    Figure("wheel_power_kw", 219 * 0.7457, "kW", "owners' chassis-dyno runs of stock cars", confidence="low",
           note="219-230 hp at the wheels; lower end"),
    Figure("wheel_power_kw", 230 * 0.7457, "kW", "owners' chassis-dyno runs of stock cars", confidence="low",
           note="219-230 hp at the wheels; upper end"),
    # ---- acceleration
    Figure("0-60 mph (1 ft rollout)", 5.3, "s", CD),
    Figure("0-60 mph (1 ft rollout)", 5.3, "s", MT),
    Figure("0-60 mph", 5.5, "s", RT, car="Touring"),
    Figure("0-60 mph", 5.3, "s", AW, note="rollout convention not known"),
    Figure("0-100 km/h", 5.6, "s", AW),
    Figure("0-100 km/h", 5.3, "s", UK + " (claim for the 239 PS UK car, 0-62 mph)"),
    Figure("0-100 km/h", 5.3, "s", BRIEF, confidence="low", note="given as 5.2-5.4 s"),
    Figure("0-100 mph", 14.6, "s", RT, car="Touring"),
    Figure("quarter_mile_s (1 ft rollout)", 14.0, "s", CD),
    Figure("quarter_mile_s (1 ft rollout)", 13.9, "s", MT),
    Figure("quarter_mile_s", 14.0, "s", RT, car="Touring"),
    Figure("quarter_mile_s", 14.1, "s", AW),
    Figure("quarter_mile_s", 13.4, "s", BRIEF, confidence="low"),
    Figure("quarter_mile_kmh", 100.0 * MPH * 3.6, "km/h", CD),
    Figure("quarter_mile_kmh", 99.7 * MPH * 3.6, "km/h", MT),
    Figure("quarter_mile_kmh", 98.5 * MPH * 3.6, "km/h", RT, car="Touring"),
    Figure("quarter_mile_kmh", 161.0, "km/h", BRIEF, confidence="low"),
    # ---- top speed
    Figure("top_speed_kmh", 159 * MPH * 3.6, "km/h", MT, note="measured"),
    Figure("top_speed_kmh", 157 * MPH * 3.6, "km/h", CD, note="drag limited"),
    Figure("top_speed_kmh", 158 * MPH * 3.6, "km/h", RT, car="Touring", note="estimated, at 6475 rpm in 5th"),
    # ---- braking
    Figure("brake_60_m", 110 * FT, "m", MT),
    Figure("brake_60_m", 123 * FT, "m", RT, car="Touring"),
    Figure("brake_60_m", 34.0, "m", BRIEF, confidence="low"),
    Figure("brake_65_m", 127 * FT, "m", AW),
    Figure("brake_70_m", 156 * FT, "m", CD),
    Figure("brake_80_m", 222 * FT, "m", RT, car="Touring"),
    # ---- cornering
    Figure("skidpad_200ft_g", 0.95, "g", RT, note="the figure the tyre grip factor is calibrated to"),
    Figure("skidpad_200ft_g", 0.94, "g", RT, car="Touring"),
    Figure("skidpad_300ft_g", 0.99, "g", CD),
    Figure("skidpad_g_unknown_pad", 0.97, "g", MT, note="pad diameter not stated"),
    # ---- steering
    Figure("turning_circle_m", 10.8, "m", "Mazda 1993 RX-7 Service Highlights", note="US cars"),
    Figure("lock_inner_deg", 36.0, "deg", "Mazda 1993 RX-7 Service Highlights"),
    Figure("lock_outer_deg", 32.0, "deg", "Mazda 1993 RX-7 Service Highlights"),
    # ---- turbo behaviour
    Figure("handover_rpm", 4500.0, "rpm", "Mazda 1993 RX-7 Service Highlights", note="at full load"),
    Figure("boost_3000_psi", 10.0, "psi", "owners' boost logs, 3rd-gear pull", confidence="low"),
    Figure("boost_dip_psi", 8.0, "psi", "owners' boost logs, 3rd-gear pull", confidence="low",
           note="the figure the pre-spin bleed is calibrated to"),
    Figure("boost_6500_bar", 0.627, "bar", "SAE paper on the 13B-REW (boost at the power peak)"),
)

# Not found anywhere: understeer gradient, roll gradient, suspension hard points and roll-centre
# heights, CG height, full dyno curves, boost-against-time logs.


def figures(key: str) -> list[Figure]:
    return [f for f in FIGURES if f.key == key]


def span(key: str, r1_only: bool = False) -> tuple[float, float] | None:
    """Lowest and highest published value for a quantity."""
    vals = [f.value for f in FIGURES if f.key == key and (f.car == "R1" or not r1_only)]
    return (min(vals), max(vals)) if vals else None
