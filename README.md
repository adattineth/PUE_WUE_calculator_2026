# Data center cooling model: hourly PUE and site WUE

Based on the code of Lei & Masanet (2022), github.com/nuoaleon/Data-Center-Water-footprint, extended to 15 cooling
configurations (liquid cooling and dry coolers added). The changes to Lei's code are listed below.

* `simulation_funs_DC_update_clean.py`: the model, one function call = one hour, one configuration.
* `example_DC_sim.py`: the design parameters I use (`DESIGN`), the configuration table (`CONFIGS`), `run_config` (one
  site) and `run_sites` (many sites in parallel).
* Tested with Python 3.11, numpy 2.4, scipy 1.17, pandas 2.3, CoolProp 7.1.

## Run

```python
from example_DC_sim import run_config, run_sites
df = run_config('D2C_wet', weather, Twb_d=25.6, u=0.7)
res = run_sites({'SAT': weather_SAT, 'DFW': weather_DFW}, {'SAT': 25.6, 'DFW': 25.8}, n_workers=60)
```

* `weather`: hourly DataFrame (UTC): `T_db_C` (°C), `RH_pct` (%), `P_Pa` (station pressure, Pa). From ERA5: t2m and
  sp, and `RH_pct = 100 * HAPropsSI('R', 'T', t2m, 'Tdp', d2m, 'P', sp)` (CoolProp, temperatures in K).
* `Twb_d`: design wet bulb of the site (ASHRAE 0.4 % annual evaporation wet bulb, Handbook - Fundamentals ch. 14). It
  sizes the cooling tower. `None` keeps a fixed tower approach, as in Lei.
* `u`: IT load / installed IT capacity. All equipment is sized at u = 1 and kept when u changes, so PUE depends on u.
* Output per hour: `PUE`, `WUE_withdrawal_L_per_kWh` (evaporation + drift + blowdown + humidification),
  `WUE_consumption_L_per_kWh` (without blowdown), the power terms `P_*` (kW per kW of IT) and water terms `W_*` (L per kWh
  of IT energy), and the plant `mode`. Site water only (scope 1). Yearly values: mean of the hours at constant u,
  weighted by u otherwise.

## Configurations

| Name | Configuration | LBNL 2024 system (Table 4.2) | Lei's code |
|----|----|----|----|
| CRAC_DX | 1(a) CRAC, direct expansion, air-cooled condenser | 1 | PUE_WUE_DX |
| CRAH_wet | 2(a) CRAH, cooling tower, waterside economizer, water-cooled chiller | 5 | PUE_WUE_Chiller_Watereconomier, PUE_WUE_WE_Chiller_Colo |
| CRAH_wet-chiller | 2(b) CRAH, cooling tower, water-cooled chiller | 3 | PUE_WUE_Chiller |
| CRAH_hybrid | 2(c) CRAH, adiabatic dry cooler, air-cooled trim chiller | 6 |    |
| CRAH_dry | 2(d) CRAH, dry cooler, air-cooled trim chiller | 6 |    |
| CRAH_dry-chiller | 2(e) CRAH, air-cooled chiller | 2 | PUE_WUE_AIRChiller |
| D2C_wet | 3(a) direct-to-chip + CRAH, cooling tower, economizer, water-cooled chiller | 9 |    |
| D2C_wet-chiller | 3(a.2) as 3(a) without economizer |    |    |
| D2C_hybrid | 3(b) direct-to-chip + CRAH, adiabatic dry cooler, air-cooled trim chiller | 8 |    |
| D2C_dry | 3(c) direct-to-chip + CRAH, dry cooler, air-cooled trim chiller | 8 |    |
| D2C_dry-chiller | 3(d) direct-to-chip + CRAH, air-cooled chiller |    |    |
| AE_wet-adiabatic | 4(a) outside air + adiabatic cooling, water-cooled chiller | 7 | PUE_WUE_AE_Chiller |
| AE_wet | 4(b) outside air, water-cooled chiller | 4 | PUE_WUE_AE_Chiller_Colo |
| AE_dry | 4(c) outside air, air-cooled chiller | 4 | PUE_WUE_AE_AIRChiller |
| AE_dry-adiabatic | 4(d) outside air + adiabatic cooling, air-cooled chiller | 7 with air-cooled chiller (p. 46-47) |    |

Wet = open cooling tower with water-cooled chillers; hybrid and dry = dry cooler (with or without wetted pads) with
air-cooled trim chillers.

## How the model works

Each call solves one hour as a steady state, per kW of IT power.

1. Heat load: IT + UPS, distribution and lighting losses (Lei Eq. 2), times u, plus the CRAH fan power.
2. Room air (CRAH): supply air at `T_up` with the humidity in the middle of the allowed window; air flow from the
   temperature rise across the IT; fans on the cube law from the design air flow; coil water temperature from the coil
   effectiveness. Water condenses only on a coil colder than the room dew point; the humidifier puts it back.
3. Direct-to-chip: `f_liquid` of the IT heat goes through cold plates and a CDU to the facility water (32 °C, ASHRAE
   W32); the rest of the IT heat and all losses go to the CRAH air. Each loop has its own free cooling and chiller; in 3(a)
   both loops share one tower.
4. Wet: per loop, a plate heat exchanger on the tower water (free cooling) in series with a water-cooled chiller. Tower
   water = wet bulb + approach; the approach comes each hour from an effectiveness-NTU (Merkel) tower model sized at
   `Twb_d`. Design water and air flows are kept, so the range falls with the load. Tower water: evaporation from an
   energy balance with saturated outlet air, drift proportional to the air flow, blowdown to hold the cycles of
   concentration. The tower fan slows down when the loops are fully free or the chiller is at its lift floor.
5. Dry and hybrid: a dry cooler with a fixed coil (effectiveness-NTU, UA from the vendor design point) in series with
   an air-cooled trim chiller. The loop water flow follows the load at a fixed temperature difference, as for the pumps,
   so at part load the coil sees less water; the fans run at the lowest speed that carries the load. The dry cooler is
   bypassed when its fans cost more than the chiller power they save. Hybrid: wetted pads cool the inlet air (saturation efficiency 0.75) only when the dry cooler
   at full fan speed misses its setpoint (vendor "water saver" rule); pad water = evaporation + drift + blowdown.
6. Airside economizer: outside air is used when, after mixing with return air, humidification or (4(a), 4(d))
   evaporative media for hot air, it fits the supply envelope. Otherwise the hour runs the 2(b) or 2(e) plant.
7. Chillers and DX: COP = eta T_e / (T_c - T_e). T_e follows the chilled water (DX: the coil), T_c the condenser water (tower) or the
   outdoor air. Water-cooled: eta(lift) from the median of 42 large centrifugal chillers (EnergyPlus Chillers.idf), the
   COP held below 55 °F condenser water. Air-cooled and DX: constant eta. Level: ASHRAE 90.1 minimum COP for chillers;
   for DX the DOE minimum NSenCOP of air-cooled downflow CRACs (10 CFR 431.97) at the AHRI 1360 rating (return air 85 °F,
   outdoor 95 °F), with the indoor fan taken out because the model counts it separately. No part-load term.
8. PUE = sum of all powers / IT power; WUE = 3600 x water (kg/s) / IT power (kW), L per kWh of IT energy.

## Differences from Lei's code and why

| Topic | Lei | Here | Why | Effect |
|----|----|----|----|----|
| Chiller COP | Gaussian-process fits of condenser (or outdoor) temperature and a fixed part-load input; no chilled water input | Carnot fraction with the chilled water temperature, eta from chiller data, ASHRAE 90.1 level | warm chilled water (22.8 °C CRAH, 32 °C D2C) raises the COP; the fits cannot see it and extrapolate outside their data | lower PUE in chiller hours |
| Heat balance | coil load without the CRAH fan heat; latent load added on top although the humidifier is adiabatic; 2(a) tower sized on the sensible IT heat only | fan heat in the coil load; latent load not counted twice; the tower takes all heat, compressor included | first law | PUE and tower water up |
| Coil condensate | sensible heat ratio 0.95-0.99 applied every hour | condensate only on a coil colder than the room dew point | a coil at 22.8 °C is dry | no humidification water for warm coils (Lei: about 0.05 L/kWh at SHR 0.97) |
| Latent heat | 2,266 kJ/kg (water at about 96 °C) | about 2,500 kJ/kg, CoolProp: vapour at room temperature to liquid at the coil | ASHRAE definition | humidification water -9 to -10 % |
| Tower evaporation | rejected heat / latent heat: all heat leaves as evaporation | energy balance with saturated outlet air (EnergyPlus method) | cold air takes part of the heat as sensible heat; hot dry air evaporates more | tower WUE follows the weather |
| Tower approach | fixed | effectiveness-NTU from the design point, new approach every hour | at fixed flows the approach grows as the wet bulb falls; a fixed approach can put the outlet air above the hot water temperature (impossible) | fewer free-cooling hours in cold weather |
| Part load | plant sized to the load; fans linear in flow | equipment sized at u = 1; fans on the cube law; tower fan speed control (ASHRAE 90.1) | installed equipment does not shrink with the load | lower PUE at u < 1 |
| Supply humidity | random draw in the allowed window | middle of the window | reproducible results | negligible |
| Airside economizer | 4(a): wrong output indices (fan power, humidifier water); dehumidification load dropped | fixed; an hour that needs dehumidification is a chiller hour; evaporative media for hot air in 4(a), 4(d) | bug; adiabatic cooling of outside air is common at hyperscale sites (LBNL 2024, p. 45) | more economizer hours in hot, dry climates |
| DX | fit of outdoor temperature; steam humidifier | Carnot COP at the coil temperature a CRAH would need, level from the DOE minimum for CRAC units; spray humidifier as in the CRAH rooms | same physics as the chillers | PUE 1.33 instead of Lei's 1.67 (San Antonio, u = 1) |
| Yearly value | plain mean of the hours | weighted by IT energy | right when the load varies | same at constant u |
| Inputs | 50 Latin hypercube samples of best-to-poor ranges | one sourced design point, `DESIGN` | each value traceable to a standard, code or vendor document | one value, not a range |

Lei's model and this one, 2(a), same inputs (Lei's part-load input 0.5), hourly station weather 2025-11-01 to 2026-11-01:

| Site, model | PUE | WUE withdrawal (L/kWh) | WUE consumption (L/kWh) | hourly WUE withdrawal, 5-95 % |
|----|----|----|----|----|
| San Antonio, Lei | 1.230 | 1.83 | 1.64 | 1.80-1.84 |
| San Antonio, here, u = 0.7 | 1.193 | 1.66 | 1.49 | 1.24-2.16 |
| San Antonio, here, u = 1 | 1.221 | 1.67 | 1.49 | 1.28-2.06 |
| Dallas-Fort Worth, Lei | 1.215 | 1.83 | 1.64 | 1.80-1.84 |
| Dallas-Fort Worth, here, u = 0.7 | 1.183 | 1.67 | 1.50 | 1.18-2.25 |

## Known limits

* Tower sizing: with `DESIGN` (L/G 2.1, approach and range 5.56 K) `tower_ntu` raises a ValueError for `Twb_d` below
  about 20.5 °C at 101.3 kPa (17.0 °C at 85 kPa): the design point cannot exist. Lower L/G works from 19.5 °C (L/G 2.0),
  17.0 (1.8), 12.5 (1.5) and 1.5 °C (1.0) at 101.3 kPa. For such sites set a lower `LGRatio` or `Twb_d=None`.
* Very cold hours: with `Twb_d` set, the tower configurations (2(a), 2(b), 3(a), 3(a.2) and the chiller hours of 4(a),
  4(b)) raise a ValueError ("f(a) and f(b) must have different signs") when the outdoor wet bulb is below about -21 °C
  (`Twb_d` 27 °C) to -30 °C (`Twb_d` 21 °C): the approach exceeds the 30 K search range of `tower_approach`. Those
  hours are fully free cooling, so this is a numerical limit, not a physical one.
* Glycol: 35 % propylene glycol freezes at -16.3 °C, sized for Texas. The model does not check freezing; only the pump
  power depends on the glycol. Colder sites need a higher fraction (`'glycol': 'INCOMP::MPG[x]'`).
* Site values in `DESIGN` to revisit: cycles of concentration `CC` (local water quality).
* "Cooling_Tower: saturated outlet air hotter than the hot water" is a warning printed while the tower fan speeds up to
  a feasible air flow. With `Twb_d=None` it also flags hours where the fixed approach is physically impossible.
* The supply air (27 °C, ASHRAE recommended) and the W32 liquid loop are cooler than the LBNL 2024 assumptions (A2
  envelope, W45): the hybrid configurations use more water than the LBNL 2024 ranges.
* Each hour is independent: no thermal mass, storage or control dynamics. Scope 2 water is not in the model.
* Inputs are checked at every call: weather or load in the wrong unit and a missing required key stop the run; an
  unknown key in the parameters (typo) and RH below 1 % give a warning.
* DX (1(a)): AHRI 1360 leaves the rating airflow to the manufacturer. The model assumes the unit is selected at its
  rating point (same air temperature rise as in operation); a unit rated at an 11-14 K rise gives a PUE higher by
  0.02-0.04.
* Dry and hybrid at part load: the result depends on the loop running at variable flow. The fan rule takes the coil
  UA proportional to the air flow to the power 0.8 (ASSUMPTION). In hybrid plants pad water rises at part load
  because the fans push more air through the pads; `pads=False` in the function call switches them off for an hour.

## References

* Lei, N., Masanet, E. (2022). Climate- and technology-specific PUE and WUE estimations for U.S. data centers using a
  hybrid statistical and thermodynamics-based approach. Resources, Conservation & Recycling 182, 106323.
* Shehabi, A. et al. (2024). 2024 United States Data Center Energy Usage Report. LBNL-2001637.
* ASHRAE TC 9.9 (2021). Thermal Guidelines for Data Processing Environments, 5th ed.
* ASHRAE Standard 90.1, Tables 6.8.1-3 and 6.8.1-7 (as reproduced in the Washington State Energy Code, WAC 51-11C).
* AHRI Standard 550/590, rating conditions.
* AHRI Standard 1360-2022 (I-P), Performance Rating of Computer and Data Processing Room Air Conditioners, Tables 3-4,
  sections 3.2.26-3.2.27 and 6.3.
* U.S. DOE (2023). Energy Conservation Standards for Computer Room Air Conditioners, final rule. Federal Register 88,
  36392 (June 2, 2023), Table I-1; 10 CFR 431.97.
* ASHRAE (2025). Handbook - Fundamentals, ch. 14, Climatic Design Information.
* U.S. DOE, EnergyPlus Engineering Reference (cooling towers, evaporative coolers) and dataset Chillers.idf.
* Braun, J.E., Klein, S.A., Mitchell, J.W. (1989). Effectiveness models for cooling towers and cooling coils. ASHRAE
  Transactions 95(2), 164-174.
* SPX Cooling Technologies, Marley TB-R61P13, fill characteristics. Eurovent Certification (2023), drift eliminator
  thresholds.
* Kelvion, dry cooler data sheet LF-PD203T4H-080Y06D (2023). Baltimore Aircoil Company (2024), TrilliumSeries
  Adiabatic Cooler TRF, operation and maintenance manual. Dow, DOWFROST technical data sheet. Trane, Expected Approach
  Temperatures; Trane (2026), data center economizer and free cooling strategies.
* Vertiv (2024), 360AI reference design #0019; Vertiv (2026), CoolChip CDU data sheet SL-80005. NVIDIA DGX SuperPOD
  documentation.


