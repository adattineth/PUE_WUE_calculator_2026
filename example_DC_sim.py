"""Example: hourly PUE and site WUE (scope 1) with simulation_funs_DC_update_clean.py for the 15 configurations,
with the design of my thesis runs (ERCOT, San Antonio and Dallas-Fort Worth). Model and limits: readme_DC_sim.md.

Weather: hourly DataFrame (UTC), columns T_db_C (degC), RH_pct (%), P_Pa (station pressure, Pa).
Out, per hour: PUE (-), WUE withdrawal and consumption (L per kWh of IT energy), power terms P_* (kW per kW of IT),
water terms W_* (L per kWh of IT energy). Withdrawal = evaporation + drift + blowdown + humidification,
consumption = the same without blowdown.
"""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import simulation_funs_DC_update_clean as sim

# name: (function, keyword arguments, parameter changes)
CONFIGS = {
    'CRAC_DX':          ('PUE_WUE_CRAC_DX', {}, {}),                                                            # 1(a)
    'CRAH_wet':         ('PUE_WUE_D2C_WE_Chiller', {}, {'f_liquid': 0.0}),                                      # 2(a)
    'CRAH_wet-chiller': ('PUE_WUE_D2C_WE_Chiller', {'economizer': False}, {'f_liquid': 0.0}),                   # 2(b)
    'CRAH_hybrid':      ('PUE_WUE_CRAH_DryCooler_AIRChiller', {'adiabatic': True}, {}),                         # 2(c)
    'CRAH_dry':         ('PUE_WUE_CRAH_DryCooler_AIRChiller', {'adiabatic': False}, {}),                        # 2(d)
    'CRAH_dry-chiller': ('PUE_WUE_CRAH_DryCooler_AIRChiller', {'adiabatic': False, 'free_cooling': False}, {}),  # 2(e)
    'D2C_wet':          ('PUE_WUE_D2C_WE_Chiller', {}, {}),                                                     # 3(a)
    'D2C_wet-chiller':  ('PUE_WUE_D2C_WE_Chiller', {'economizer': False}, {}),                                  # 3(a.2)
    'D2C_hybrid':       ('PUE_WUE_D2C_DryCooler_AIRChiller', {'adiabatic': True}, {}),                          # 3(b)
    'D2C_dry':          ('PUE_WUE_D2C_DryCooler_AIRChiller', {'adiabatic': False}, {}),                         # 3(c)
    'D2C_dry-chiller':  ('PUE_WUE_D2C_DryCooler_AIRChiller', {'adiabatic': False, 'free_cooling': False}, {}),  # 3(d)
    'AE_wet-adiabatic': ('PUE_WUE_AE', {'adiabatic': True, 'chiller': 'water'}, {}),                            # 4(a)
    'AE_wet':           ('PUE_WUE_AE', {'adiabatic': False, 'chiller': 'water'}, {}),                           # 4(b)
    'AE_dry':           ('PUE_WUE_AE', {'adiabatic': False, 'chiller': 'air'}, {}),                             # 4(c)
    'AE_dry-adiabatic': ('PUE_WUE_AE', {'adiabatic': True, 'chiller': 'air'}, {}),                              # 4(d)
}

# Dry cooler coil, Kelvion LF-PD203T4H-080Y06D (2023): 515.87 kW, glycol 55 -> 42 degC, air 32 degC / 41.2 % rh,
# 6 fans x 1.708 kW; dry air flow from the air-side energy balance
_h_in = sim.HAPropsSI('H', 'T', 32.0 + 273.15, 'R', 0.412, 'P', 101325.0)      # J/kg dry air
_w_in = sim.HAPropsSI('W', 'T', 32.0 + 273.15, 'R', 0.412, 'P', 101325.0)      # kg/kg dry air
_h_out = sim.HAPropsSI('H', 'T', 44.8 + 273.15, 'W', _w_in, 'P', 101325.0)     # J/kg dry air
DRY_COIL_REF = {'Q': 515.87, 'ITD': 55.0 - 32.0, 'P_fan': 6 * 1.708, 'm_air': 515.87e3 / (_h_out - _h_in)}  # kW, K, kW, kg/s

# Design of the installed data center. Source order: standard, code or vendor value; else the midpoint of the
# large-scale range of Lei & Masanet 2022, Table B.1 ("Lei"); else ASSUMPTION. References in readme_DC_sim.md.
DESIGN = {
    # electrical: Lei
    'UPS_e': 0.945, 'PD_lr': 0.01, 'L_percentage': 0.001,
    # supply air: ASHRAE recommended envelope (Thermal Guidelines 2021, Table 2.1), RH floor 8 % = A2 allowable;
    # supply air = server inlet (ASSUMPTION, full containment)
    'T_up': 27.0, 'T_lw': 18.0, 'dp_up': 15.0, 'dp_lw': -9.0, 'RH_up': 70.0, 'RH_lw': 8.0,
    # CRAH, pumps, plate heat exchanger: Lei
    'delta_T_air': 16.65, 'SHR': 0.97, 'HTE': 0.8, 'Fan_Pressure_CRAH': 500.0, 'Fan_e_CRAH': 0.775,
    'delta_T_water': 7.5, 'AT_HE': 2.25,
    'Pump_Pressure_HD': 7000e3, 'Pump_e_HD': 0.70, 'Pump_Pressure_CW': 143.65e3, 'Pump_e_CW': 0.70,
    'Pump_Pressure_WE': 143.65e3, 'Pump_e_WE': 0.70,
    # cooling tower: approach and range 10 degF (ASHRAE 90.1 rating point); L/G, fan, pump, cycles: Lei; drift
    # 0.005 % (lower bound of Lei); fill exponent (Marley TB-R61); fan speed control (ASHRAE 90.1)
    'AT_CT': 10 / 1.8, 'delta_T_CT': 10 / 1.8, 'LGRatio': 2.1, 'Fan_Pressure_CT': 250.0, 'Fan_e_CT': 0.775,
    'Pump_Pressure_CT': 208.65e3, 'Pump_e_CT': 0.70, 'CC': 9.0, 'Windage_p': 0.00005, 'n_fill': 0.6,
    'tower_fan_control': True, 'tower_lift_control': True,
    # chillers: ASHRAE 90.1 minimum full-load COP (0.560 kW/ton water-cooled, EER 10.1 air-cooled) at the AHRI 550/590
    # rating points, approaches 1.5 degF (Trane); water-cooled eta(lift) from 42 EnergyPlus chillers (ASSUMPTION:
    # also valid at warm chilled water)
    'chiller_model_water': 'carnot_eta', 'COP_rated_water': 3.517 / 0.560, 'COP_rated_air': 10.1 / 3.412,
    'dT_e': 1.5 / 1.8, 'dT_c_water': 5.15 + 1.5 / 1.8, 'dT_c_air': 30 / 1.8, 'pcop': 0.0,
    'lift_min_air': (12.8 + 30 / 1.8) - (sim.T_CHW_RATED - 1.5 / 1.8),
    # CRAC DX, 1(a): DOE minimum NSenCOP, air-cooled downflow, 295,000 to 930,000 Btu/h (10 CFR 431.97; 88 FR 36392,
    # Table I-1), at the AHRI 1360 rating (return air 85 degF, outdoor 95 degF)
    'NSenCOP_DX': 2.36,
    # dry cooler: approach 10 degF (ASHRAE 90.1), Kelvion coil; pads: eps 0.75 (EnergyPlus, 150 mm CELdek), CoC_pad
    # and drift_pad ASSUMPTION, BAC water-saver rule, off below 3.4 degC (BAC); propylene glycol 35 % in the loop,
    # freezes at -16.3 degC (sized for Texas)
    'AT_dry': 10 / 1.8, 'dry_coil_ref': DRY_COIL_REF, 'eps_pad': 0.75, 'CoC_pad': 4.0, 'drift_pad': 0.001,
    'T_switch': None, 'x_wet': None, 'T_pads_min': 3.4, 'freeze_protection': 'glycol', 'glycol': 'INCOMP::MPG[0.35]',
    # direct-to-chip: W32 facility water (ASHRAE), 76 % of the IT heat to liquid (Vertiv 360AI #0019), CDU 4 K
    # approach and 47.8 kW per 2,300 kW (Vertiv CoolChip); dT_fws, dT_tcs ASSUMPTION
    'f_liquid': 0.76, 'T_fws_supply': 32.0, 'dT_fws': 10.0, 'AT_cdu': 4.0, 'dT_tcs': 7.0,
    'Pump_Pressure_TCS': 47.8 / 2300 * 1e3 * 0.7 * sim.RHO_WATER * sim.CP_WATER * 7.0, 'Pump_e_TCS': 0.7,
}


def run_config(name, weather, Twb_d, u=0.7):
    """One configuration, every hour of weather. Twb_d: site design wet bulb, degC (ASHRAE 0.4 % evaporation wet
    bulb; None = fixed tower approach, as in Lei). u: IT load / installed IT capacity, cooling sized at u = 1;
    0.7 = typical draw of AI servers (LBNL 2024, p. 20-21)."""
    func_name, kwargs, changes = CONFIGS[name]
    params = dict(DESIGN)
    params['Twb_d'] = Twb_d
    params.update(changes)
    T = weather['T_db_C'].to_numpy()
    RH = weather['RH_pct'].to_numpy()
    P = weather['P_Pa'].to_numpy()
    if RH.max() <= 1:
        raise ValueError('RH_pct never exceeds 1: relative humidity in % expected, not a fraction')
    rows = []
    for t in range(len(weather)):
        r = getattr(sim, func_name)(T[t], RH[t], P[t], params, u=u, **kwargs)
        w = r['water']
        if params['f_liquid'] == 0 and r.get('mode_air') is not None:
            mode = r['mode_air']                    # no liquid loop: the plant mode is in the air loop
        else:
            mode = r['mode']
        row = {'PUE': r['PUE'], 'WUE_withdrawal_L_per_kWh': r['WUE'],
               'WUE_consumption_L_per_kWh': w['evaporation'] + w['drift'] + w['humidification'], 'mode': mode}
        for k in r['P']:
            row['P_' + k] = r['P'][k]
        for k in w:
            row['W_' + k] = w[k]
        rows.append(row)
    return pd.DataFrame(rows, index=weather.index)


def run_sites(weather_by_site, Twb_d_by_site, u=0.7, n_workers=60):
    """Every configuration at every site, one parallel job each. Yearly PUE and WUE at constant u = mean of the
    hours (if u varies, weight the hours by u)."""
    jobs = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for site in weather_by_site:
            for name in CONFIGS:
                jobs.append((site, name, ex.submit(run_config, name, weather_by_site[site], Twb_d_by_site[site], u)))
        frames = []
        for site, name, job in jobs:
            df = job.result()
            df.insert(0, 'config', name)
            df.insert(0, 'site', site)
            frames.append(df)
    return pd.concat(frames)


if __name__ == '__main__':
    # one example hour (35 degC, 40 % RH, sea level) with the San Antonio design wet bulb, 25.6 degC (ASHRAE 2025)
    hour = pd.DataFrame({'T_db_C': [35.0], 'RH_pct': [40.0], 'P_Pa': [101325.0]})
    for name in CONFIGS:
        r = run_config(name, hour, Twb_d=25.6).iloc[0]
        print(f"{name:17s} PUE {r['PUE']:.3f}   WUE withdrawal {r['WUE_withdrawal_L_per_kWh']:.3f}   "
              f"consumption {r['WUE_consumption_L_per_kWh']:.3f} L/kWh   {r['mode']}")
    # a year at several sites: results = run_sites({'SAT': weather_SAT, 'DFW': weather_DFW}, {'SAT': 25.6, 'DFW': 25.8})
