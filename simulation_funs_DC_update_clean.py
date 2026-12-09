# PUE and site WUE (scope 1) of a data center for one weather point, for the cooling configurations of PART 1.
# Built on Lei & Masanet's model (Lei and Masanet 2022, Resources, Conservation & Recycling 182, 106323; code:
# github.com/nuoaleon/Data-Center-Water-footprint). How to run it: example_DC_sim.py; model, changes from Lei's code
# and known limits: readme_DC_sim.md.
#
# Contents:
#   PART 1  Conventions and configurations
#   PART 2  Imports and constants
#   PART 3  Shared formulas (heat load, fans, pumps, coil)
#   PART 4  Lei's helper functions (supply air, cooling tower, waterside economizer)
#   PART 5  Chiller COP
#   PART 6  New components (CDU, dry cooler, adiabatic pads, tower approach)
#   PART 7  New archetypes
#
# PART 1 - CONVENTIONS AND CONFIGURATIONS
# Conventions (same as Lei):
#   IT power normalised to 1 kW, so every power is in kW per kW of IT and PUE = total power.
#   Temperatures degC, RH %, pressure Pa (CoolProp needs K and a fraction). HAPropsSI gives H in J/kg dry air and W in
#   kg water / kg dry air; Lei divides H by 1000 to work in kJ/kg, so kW / (kJ/kg) = kg/s.
#   WUE = 3600 * water (kg/s) / IT (kW), in L/kWh of IT energy.
#   Names: T temperature, H enthalpy, d humidity ratio, dp dew point, m mass flow, Q heat, P power.
#   Suffixes: _oa outside air, _sa supply air, _ra return air, _cd conditioned outside air, _sfw / _rfw supply /
#   return facility water, _up / _lw upper / lower limit.
#
# Yearly PUE and WUE: weight the hours by IT energy (sum of P_DC / sum of P_IT) when the IT load varies.

# Configurations (LBNL = system number in Table 4.2 of the LBNL 2024 US data center energy report):
#   name    configuration                           LBNL  function and switches
#   1(a)    CRAC DX, air-cooled condenser           1     PUE_WUE_CRAC_DX
#   2(a)    CRAH, tower + economizer + chiller      5     PUE_WUE_D2C_WE_Chiller, p['f_liquid'] = 0
#   2(b)    CRAH, tower + chiller                   3     PUE_WUE_D2C_WE_Chiller, p['f_liquid'] = 0, economizer=False
#   2(c)    CRAH, adiabatic dry cooler + chiller    6     PUE_WUE_CRAH_DryCooler_AIRChiller, adiabatic=True
#   2(d)    CRAH, dry cooler + chiller              6     PUE_WUE_CRAH_DryCooler_AIRChiller, adiabatic=False
#   2(e)    CRAH, air-cooled chiller                2     PUE_WUE_CRAH_DryCooler_AIRChiller, adiabatic=False, free_cooling=False
#   3(a)    D2C, tower + economizer + chiller       9     PUE_WUE_D2C_WE_Chiller
#   3(a.2)  D2C, tower + chiller                    -     PUE_WUE_D2C_WE_Chiller, economizer=False
#   3(b)    D2C, adiabatic dry cooler + chiller     8     PUE_WUE_D2C_DryCooler_AIRChiller, adiabatic=True
#   3(c)    D2C, dry cooler + chiller               8     PUE_WUE_D2C_DryCooler_AIRChiller, adiabatic=False
#   3(d)    D2C, air-cooled chiller                 -     PUE_WUE_D2C_DryCooler_AIRChiller, adiabatic=False, free_cooling=False
#   4(a)    outside air + adiabatic, water chiller  7     PUE_WUE_AE, adiabatic=True, chiller='water'
#   4(b)    outside air, water-cooled chiller       4     PUE_WUE_AE, adiabatic=False, chiller='water'
#   4(c)    outside air, air-cooled chiller         4     PUE_WUE_AE, adiabatic=False, chiller='air'
#   4(d)    outside air + adiabatic, air chiller    -     PUE_WUE_AE, adiabatic=True, chiller='air'
# Tower configurations use a water-cooled chiller, dry cooler configurations an air-cooled trim chiller.

# PART 2 - IMPORTS, CONSTANTS
import warnings
import numpy as np
from CoolProp.HumidAirProp import HAPropsSI
from CoolProp.CoolProp import PropsSI # PropsSI: pure-fluid properties (water), for new code
from scipy.optimize import brentq # brentq: one-root solver (tower_approach)

CP_AIR = 1.01        # kJ/(kg K), moist air, as in Lei
CP_WATER = 4.184     # kJ/(kg K)
RHO_WATER = 1000.0   # kg/m3

# PART 3 - SHARED FORMULAS
# Formulas Lei repeats inside every PUE_WUE_* function, written once so the new code can use them.
def it_heat_load(P_IT, UPS_e, PD_lr, L_percentage):
    """Heat to remove, kW (Lei eq. 2): IT power + UPS loss + distribution loss + lighting."""
    return P_IT + (P_IT / UPS_e - P_IT) + (P_IT / (1 - PD_lr) - P_IT) + P_IT * L_percentage


def fan_power(mass_flow_rate, air_density, Fan_Delta_Pressure, Fan_e):
    """Fan power, kW: P = (m / rho) * dp / eta. Linear in flow as in Lei; the new archetypes add the cube law
    with fan_cube."""
    return mass_flow_rate / air_density * Fan_Delta_Pressure / Fan_e / 1000


def fan_cube(P_full, x, x_min=0.2):
    """Fan power at speed fraction x, kW (fan laws: power ~ speed^3). P_full is fan_power at full speed.
    Below x_min the fan stays at x_min."""
    return P_full * max(x, x_min) ** 3


def pump_power(mass_flow_rate, Pump_Delta_Pressure, Pump_e, liquid_density=RHO_WATER):
    """Pump power, kW: P = dp * m / (rho * eta). Kept linear in flow as in Lei."""
    return Pump_Delta_Pressure * mass_flow_rate / (1000 * Pump_e * liquid_density)


def latent_heat_condensation(T_air, T_cond):
    """Heat removed per kg of water condensed on a coil, kJ/kg: the vapour comes in with the air at T_air (degC)
    and leaves as liquid at T_cond (degC). About 2500 kJ/kg, the value ASHRAE uses; Lei's 2266 kJ/kg is the latent
    heat at about 96 degC."""
    h_g = PropsSI('H', 'T', T_air + 273.15, 'Q', 1, 'Water')
    h_f = PropsSI('H', 'T', T_cond + 273.15, 'Q', 0, 'Water')
    return (h_g - h_f) / 1000


def coil_shr(SHR, T_coil, T_air, d_air, P):
    """Sensible heat ratio of a cooling coil. Water condenses only if the coil is colder than the dew point of the
    air: dry coil -> SHR = 1, wet coil -> the SHR input is kept. Returns (SHR used, dew point degC, wet)."""
    T_dp = HAPropsSI('Tdp', 'T', T_air + 273.15, 'W', d_air, 'P', P) - 273.15
    wet = bool(T_coil < T_dp)
    return (SHR if wet else 1.0), T_dp, wet


def crah_water_temperatures(T_sa, delta_T_air, HTE, delta_T_water):
    """Water temperatures a CRAH coil needs, degC, from the coil effectiveness HTE = (T_ra - T_sa) / (T_ra - T_sfw).
    Returns (T_sfw, T_rfw)."""
    T_ra = T_sa + delta_T_air
    T_sfw = T_ra - (T_ra - T_sa) / HTE
    return T_sfw, T_sfw + delta_T_water

# PART 4 - LEI'S HELPER FUNCTIONS
# Lei's code for the supply air, the cooling tower and the waterside economizer. Changed: recirculated room air gets
# the humidity in the middle of the allowed window (Lei drew it at random), and Cooling_Tower takes the evaporation
# from a balance on the air (Lei: Q / h_fg).
def Air_side_economizer(T_up,T_lw,dp_up,dp_lw,RH_up,RH_lw,T_oa,RH_oa,P_oa,delta_T_air):
    """Airside economizer with humidity treatment (hyperscaler): can outside air cool the room this hour, and how is
    it treated first? Too dry: adiabatic humidification. Too humid: dried on the coil. Colder than T_lw: mixed with
    return air.
    Supply air limits: T_up / T_lw (degC), dp_up / dp_lw (dew point, degC), RH_up / RH_lw (%). delta_T_air: air
    temperature rise across the IT, K.
    Returns AE_use, HD_use, DHD_use, Steam_use, delta_d, T_sa, H_sa, T_cd, H_cd, d_sa, H_oa, chiller_energy,
    heating_energy (H in J/kg dry air, d in kg/kg dry air). AE_use = 1 when outside air is used, HD_use / DHD_use = 1
    when it is humidified / dried, delta_d = water added or removed, _cd = outside air after treatment, before mixing.
    PUE_WUE_AE counts an hour with DHD_use = 1 as a chiller hour, so chiller_energy is not used.
    """
    H_oa = HAPropsSI('H','T',T_oa+273.15,'P',P_oa,'RH',RH_oa/100)
    d_oa = HAPropsSI('W','T',T_oa+273.15,'RH',RH_oa/100,'P',P_oa)

    # case 1: outside air between T_lw and T_up, supplied at its own temperature
    if (T_lw <= T_oa < T_up):
        # allowed humidity window at T_oa: the stricter of the RH and dew point limits
        d_up = np.minimum(HAPropsSI('W','T',T_oa+273.15,'RH',RH_up/100,'P',P_oa),HAPropsSI('W','T',T_oa+273.15,'Tdp',dp_up+273.15,'P',P_oa))
        d_lw = np.maximum(HAPropsSI('W','T',T_oa+273.15,'RH',RH_lw/100,'P',P_oa),HAPropsSI('W','T',T_oa+273.15,'Tdp',dp_lw+273.15,'P',P_oa))
        # 1a: humidity in the window, outside air as it is
        if (d_lw <= d_oa <= d_up):
            AE_use = 1
            HD_use = 0
            Steam_use = 0
            DHD_use = 0
            delta_d = 0
            d_sa = d_oa
            T_cd = T_oa
            H_cd = H_oa
            chiller_energy = 0
            heating_energy = 0
            T_sa = T_oa
            H_sa = H_oa
        # 1b: too humid, dried on the coil down to the dew point limit
        if (d_oa > d_up):
            AE_use = 0
            HD_use = 0
            Steam_use = 0
            DHD_use = 1
            d_sa = d_up
            delta_d = d_oa - d_up
            T_cd = dp_up
            H_cd = HAPropsSI('H','T',dp_up+273.15,'P',P_oa,'W',d_up)
            chiller_energy = H_oa - H_cd
            heating_energy = 0
            T_sa = np.maximum(T_lw, T_cd)   # mix air to low setpoint when required
            H_sa = HAPropsSI('H','T',T_sa+273.15,'P',P_oa,'W',d_up)
        # 1c: too dry, adiabatic humidification (constant enthalpy, the air cools)
        if (d_oa < d_lw):
            AE_use = 1
            HD_use = 1
            Steam_use = 0
            DHD_use = 0
            delta_d = d_lw - d_oa
            d_sa = d_lw
            H_cd = H_oa
            T_cd = HAPropsSI('T','H',H_oa,'W',d_lw,'P',P_oa)-273.15
            chiller_energy = 0
            heating_energy = 0
            T_sa = np.maximum(T_lw, T_cd)
            H_sa = HAPropsSI('H','T',T_sa+273.15,'P',P_oa,'W',d_lw)

    # case 2: outside air colder than T_lw, mixed with return air up to T_lw
    if (T_oa < T_lw):
        d_up = np.minimum(HAPropsSI('W','T',T_lw+273.15,'RH',RH_up/100,'P',P_oa),HAPropsSI('W','T',T_lw+273.15,'Tdp',dp_up+273.15,'P',P_oa))
        d_lw = np.maximum(HAPropsSI('W','T',T_lw+273.15,'RH',RH_lw/100,'P',P_oa),HAPropsSI('W','T',T_lw+273.15,'Tdp',dp_lw+273.15,'P',P_oa))
        # 2a: too dry, adiabatic humidification
        if (d_oa < d_lw):
            AE_use = 1
            HD_use = 1
            Steam_use = 0
            DHD_use = 0
            delta_d = d_lw - d_oa
            d_sa = d_lw
            H_cd = H_oa
            T_cd = HAPropsSI('T','H',H_oa,'W',d_lw,'P',P_oa)-273.15
            chiller_energy = 0
            heating_energy = 0
            T_sa = np.maximum(T_lw, T_oa)
            H_sa = HAPropsSI('H','T',T_sa+273.15,'P',P_oa,'W',d_lw)
        # 2b: humidity in the window
        if (d_lw <= d_oa <= d_up):
            AE_use = 1
            HD_use = 0
            Steam_use = 0
            DHD_use = 0
            delta_d = 0
            d_sa = d_oa
            T_cd = T_oa
            H_cd = H_oa
            chiller_energy = 0
            heating_energy = 0
            T_sa = np.maximum(T_lw, T_oa)
            H_sa = HAPropsSI('H','T',T_sa+273.15,'P',P_oa,'W',d_oa)
        # 2c: too humid for the window at T_lw
        if (d_oa > d_up):
            d_up_at_upsasp = HAPropsSI('W','T',T_up+273.15,'Tdp',dp_up+273.15,'P',P_oa)   # humidity at the dew point limit
            # 2c-i: still below the dew point limit, outside air as it is
            if (d_oa <= d_up_at_upsasp):
                AE_use = 1
                HD_use = 0
                Steam_use = 0
                DHD_use = 0
                delta_d = 0
                T_cd = T_oa
                d_sa = d_oa
                H_cd = H_oa
                chiller_energy = 0
                heating_energy = 0
                T_sa = T_lw
                H_sa = HAPropsSI('H','T',T_lw+273.15,'P',P_oa,'W',d_oa)
            # 2c-ii: above it, dried on the coil
            else:
                AE_use = 1
                HD_use = 0
                Steam_use = 0
                DHD_use = 1
                delta_d = d_oa - d_up_at_upsasp
                T_cd = dp_up
                d_sa = d_up_at_upsasp
                H_cd = HAPropsSI('H','T',dp_up + 273.15,'P',P_oa,'W',d_up_at_upsasp)
                chiller_energy = np.maximum(H_cd - H_oa,0)
                heating_energy = 0
                T_sa = np.maximum(T_lw, T_cd)
                H_sa = HAPropsSI('H','T',T_sa+273.15,'P',P_oa,'W',d_up_at_upsasp)

    # case 3: outside air at or above T_up, no outside air: the coil cools recirculated room air to T_up
    if (T_oa >= T_up):
        d_up = np.minimum(HAPropsSI('W','T',T_up+273.15,'RH',RH_up/100,'P',P_oa),HAPropsSI('W','T',T_up+273.15,'Tdp',dp_up+273.15,'P',P_oa))
        AE_use = 0
        HD_use = 0
        Steam_use = 0
        DHD_use = 0
        T_cd = T_up
        H_cd = HAPropsSI('H','T',T_up+273.15,'P',P_oa,'W',d_up)
        d_sa = d_up
        delta_d = 0
        H_sa = H_cd
        H_ra = H_sa + 1.01*delta_T_air*1000   # J/kg
        chiller_energy = H_ra - H_cd
        heating_energy = 0
        T_sa = T_cd
        H_sa = H_cd
        H_oa = H_sa + 1.01*delta_T_air*1000   # the coil takes return air, not outside air

    return AE_use, HD_use, DHD_use, Steam_use, delta_d, T_sa, H_sa, T_cd, H_cd, d_sa, H_oa, chiller_energy, heating_energy


def Air_side_economizer_colo(T_up,T_lw,dp_up,dp_lw,RH_up,RH_lw,T_oa,RH_oa,P_oa):
    """Airside economizer without humidity treatment (colocation): outside air is used only if its humidity is
    already in the window (after mixing up to T_lw when cold). Otherwise the room air is recirculated and the coil
    supplies it at T_up, with the humidity in the middle of the window.
    Returns AE_use, d_sa, T_sa, H_sa, T_cd, H_cd (H in J/kg dry air, d in kg/kg dry air)."""
    H_oa = HAPropsSI('H','T',T_oa+273.15,'P',P_oa,'RH',RH_oa/100)
    d_oa = HAPropsSI('W','T',T_oa+273.15,'RH',RH_oa/100,'P',P_oa)
    T_sa = np.max([T_up,T_lw])   # supply air when the economizer is off

    # case 1: outside air between T_lw and T_up
    if (T_lw <= T_oa <= T_up):
        d_up = np.minimum(HAPropsSI('W','T',T_oa+273.15,'RH',RH_up/100,'P',P_oa),HAPropsSI('W','T',T_oa+273.15,'Tdp',dp_up+273.15,'P',P_oa))
        d_lw = np.maximum(HAPropsSI('W','T',T_oa+273.15,'RH',RH_lw/100,'P',P_oa),HAPropsSI('W','T',T_oa+273.15,'Tdp',dp_lw+273.15,'P',P_oa))
        if (d_lw <= d_oa <= d_up):
            AE_use = 1
            H_cd = H_oa
            T_cd = T_oa
            d_sa = d_oa
            T_sa = T_oa
            H_sa = H_oa
        else:
            AE_use = 0
            T_sa = T_sa
            d_up = np.minimum(HAPropsSI('W','T',T_sa+273.15,'RH',RH_up/100,'P',P_oa),HAPropsSI('W','T',T_sa+273.15,'Tdp',dp_up+273.15,'P',P_oa))
            d_lw = np.maximum(HAPropsSI('W','T',T_sa+273.15,'RH',RH_lw/100,'P',P_oa),HAPropsSI('W','T',T_sa+273.15,'Tdp',dp_lw+273.15,'P',P_oa))
            d_sa = d_lw + 0.5 * (d_up - d_lw)
            H_sa = HAPropsSI('H','T',T_sa+273.15,'P',P_oa,'W',d_sa)
            H_cd = H_sa
            T_cd = T_sa

    # case 2: outside air colder than T_lw, mixed with return air up to T_lw
    elif (T_oa < T_lw):
        d_up = np.minimum(HAPropsSI('W','T',T_lw+273.15,'RH',RH_up/100,'P',P_oa),HAPropsSI('W','T',T_lw+273.15,'Tdp',dp_up+273.15,'P',P_oa))
        d_lw = np.maximum(HAPropsSI('W','T',T_lw+273.15,'RH',RH_lw/100,'P',P_oa),HAPropsSI('W','T',T_lw+273.15,'Tdp',dp_lw+273.15,'P',P_oa))
        if (d_lw <= d_oa <= d_up):
            AE_use = 1
            H_cd = H_oa
            T_cd = T_oa
            d_sa = d_oa
            T_sa = np.maximum(T_lw, T_oa)   # mix air to low setpoint when required
            H_sa = HAPropsSI('H','T',T_sa+273.15,'P',P_oa,'W',d_oa)
        else:
            AE_use = 0
            T_sa = T_sa
            d_up = np.minimum(HAPropsSI('W','T',T_sa+273.15,'RH',RH_up/100,'P',P_oa),HAPropsSI('W','T',T_sa+273.15,'Tdp',dp_up+273.15,'P',P_oa))
            d_lw = np.maximum(HAPropsSI('W','T',T_sa+273.15,'RH',RH_lw/100,'P',P_oa),HAPropsSI('W','T',T_sa+273.15,'Tdp',dp_lw+273.15,'P',P_oa))
            d_sa = d_lw + 0.5 * (d_up - d_lw)
            H_sa = HAPropsSI('H','T',T_sa+273.15,'P',P_oa,'W',d_sa)
            H_cd = H_sa
            T_cd = T_sa

    # case 3: outside air hotter than T_up, economizer off
    else:
        AE_use = 0
        T_sa = T_sa
        d_up = np.minimum(HAPropsSI('W','T',T_sa+273.15,'RH',RH_up/100,'P',P_oa),HAPropsSI('W','T',T_sa+273.15,'Tdp',dp_up+273.15,'P',P_oa))
        d_lw = np.maximum(HAPropsSI('W','T',T_sa+273.15,'RH',RH_lw/100,'P',P_oa),HAPropsSI('W','T',T_sa+273.15,'Tdp',dp_lw+273.15,'P',P_oa))
        d_sa = d_lw + 0.5 * (d_up - d_lw)
        H_sa = HAPropsSI('H','T',T_sa+273.15,'P',P_oa,'W',d_sa)
        H_cd = H_sa
        T_cd = T_sa

    return AE_use, d_sa, T_sa, H_sa, T_cd, H_cd


def Cooling_Tower(T_oa,RH_oa,P_oa,AT_CT,Power_IT,Q,delta_T_CT,Windage_p,CC,LGRatio):
    """Open cooling tower rejecting Q (kW) to the outside air. AT_CT approach (K), delta_T_CT range (K), Windage_p drift
    as a share of the circulating water, CC cycles of concentration, LGRatio water / dry air mass flow.
    The air leaves saturated and its energy balance gives the evaporation, as in EnergyPlus. Lei took Q / h_fg, as if
    all the heat left as evaporation: in cool weather part of it leaves as sensible heat, and hot dry air evaporates more.
    Returns tower WUE (L/kWh), air flow (kg/s), water / air ratio, evaporation, drift, blowdown (kg/s), outlet air
    temperature (degC) and exit_ok (False when the outlet air would be hotter than the hot water: impossible)."""
    if Q <= 0:
        return 0.0, 0.0, LGRatio, 0.0, 0.0, 0.0, T_oa, True
    T_K = T_oa + 273.15
    RH = RH_oa / 100
    h_in = HAPropsSI('H', 'T', T_K, 'P', P_oa, 'R', RH)                  # J/kg dry air
    W_in = HAPropsSI('W', 'T', T_K, 'P', P_oa, 'R', RH)                  # kg/kg dry air
    T_wb = HAPropsSI('Twb', 'T', T_K, 'P', P_oa, 'R', RH) - 273.15
    T_cold = T_wb + AT_CT            # water out
    T_hot = T_cold + delta_T_CT      # water in
    T_liq = lambda T: max(T, 0.01) + 273.15   # liquid water, not below the triple point
    cp_w = PropsSI('C', 'T', T_liq((T_cold + T_hot) / 2), 'P', P_oa, 'IF97::Water') / 1000  # kJ/(kg K)
    h_mu = PropsSI('H', 'T', T_liq(T_cold), 'P', P_oa, 'IF97::Water')                       # J/kg, make-up water
    m_CT = Q / (cp_w * delta_T_CT)   # circulating water, kg/s
    m_air = m_CT / LGRatio           # dry air, kg/s
    m_evap = 0.0

    # outlet air saturated at T: m_air (h_out - h_in) = Q + evaporated water x h_mu
    def balance(T):
        TK = T + 273.15
        h_s = HAPropsSI('H', 'T', TK, 'P', P_oa, 'R', 1.0)
        W_s = HAPropsSI('W', 'T', TK, 'P', P_oa, 'R', 1.0)
        return m_air * (h_s - h_in) - (Q * 1000 + m_air * (W_s - W_in) * h_mu)
    T_air_out = brentq(balance, T_wb - 1, T_wb + 40, xtol=1e-6)

    W_out = HAPropsSI('W', 'T', T_air_out + 273.15, 'P', P_oa, 'R', 1.0)
    m_evap = m_air * (W_out - W_in)
    exit_ok = bool(T_air_out <= T_hot)
    if not exit_ok:
        warnings.warn('Cooling_Tower: saturated outlet air hotter than the hot water, impossible for this approach and air flow ')
    drift = Windage_p * m_CT
    blowdown = max(m_evap / (CC - 1) - drift, 0.0)   # keeps the solids at CC cycles
    WUE = (m_evap + drift + blowdown) * 3600 / Power_IT
    return WUE, m_air, m_CT / m_air, m_evap, drift, blowdown, T_air_out, exit_ok


def waterside_economizer(T_sfw,T_rfw,Twb_oa,AT_CT,AT_HE,Cooling_required):
    """Share of the load the tower takes through the plate heat exchanger, without the chiller.
    Returns (use 0/1, heat removed kW)."""
    # coldest water the tower and the heat exchanger can give: Twb_oa + AT_CT + AT_HE
    if (Twb_oa + AT_CT + AT_HE) <= T_sfw:        # full free cooling
        use = 1
        WE_heat_removed = Cooling_required
    elif (Twb_oa + AT_CT + AT_HE) > T_sfw and (Twb_oa + AT_CT + AT_HE) < T_rfw:   # partial: pre-cools the return water
        use = 1
        WE_heat_removed = Cooling_required*((T_rfw-(Twb_oa + AT_CT + AT_HE))/(T_rfw-T_sfw))
    else:
        use = 0
        WE_heat_removed = 0
    return use, WE_heat_removed


def Chiller_system(T_up,T_lw,dp_up,dp_lw,RH_up,RH_lw,T_oa,RH_oa,P_oa,delta_T_air):
    """Supply air of a room cooled only by the coil (recirculated air, no outside air): T_up and the humidity in the
    middle of the allowed window. T_oa, RH_oa and delta_T_air are not used.
    Returns (T_sa degC, d_sa kg/kg dry air, H_sa J/kg dry air)."""
    T_sa = np.max([T_up,T_lw])
    d_up = np.minimum(HAPropsSI('W','T',T_sa+273.15,'RH',RH_up/100,'P',P_oa),HAPropsSI('W','T',T_sa+273.15,'Tdp',dp_up+273.15,'P',P_oa))
    d_lw = np.maximum(HAPropsSI('W','T',T_sa+273.15,'RH',RH_lw/100,'P',P_oa),HAPropsSI('W','T',T_sa+273.15,'Tdp',dp_lw+273.15,'P',P_oa))
    d_sa = d_sa = d_lw + 0.5 * (d_up - d_lw)
    H_sa = HAPropsSI('H','T',T_sa+273.15,'P',P_oa,'W',d_sa)
    return T_sa,d_sa,H_sa

# PART 5 - CHILLER COP
# A chiller reaches a fraction eta of the Carnot COP between its evaporating and condensing temperatures:
#   COP = eta * T_e / (T_c - T_e),  T_e = T_chw - dT_e,  T_c = T_cond_in + dT_c  (K)
# eta comes from the rated COP. Water-cooled chillers: eta changes with the lift (cop_eta_carnot). Air-cooled
# chillers and DX: constant eta with a minimum lift (cop_carnot); for DX, eta comes from the rated NSenCOP of CRAC
# units (eta_dx). No part-load term.
# At the end of this part, the Kadj curve of ASHRAE 90.1 as an alternative for the water-cooled chiller (not used).
T_CHW_RATED = 6.7          # degC, leaving chilled water at the AHRI 550/590 rating point
T_COND_RATED_WATER = 29.4  # degC, water entering the condenser (water-cooled)
T_COND_RATED_AIR = 35.0    # degC, air entering the condenser (air-cooled)
T_RA_RATED_DX = (85 - 32) / 1.8    # degC, return air of a downflow CRAC at the AHRI 1360 rating (Table 3)
TDP_RATED_DX = (52 - 32) / 1.8     # degC, its dew point; outdoor air 95 degF = T_COND_RATED_AIR (Table 4)


def eta_carnot(COP_rated, T_cond_rated, dT_e, dT_c, T_chw_rated=T_CHW_RATED):
    """Fraction of Carnot of a chiller from its rated COP: eta = COP_rated * (T_c - T_e) / T_e at the rating point."""
    T_e = T_chw_rated - dT_e + 273.15
    T_c = T_cond_rated + dT_c + 273.15
    return COP_rated * (T_c - T_e) / T_e


def eta_dx(p):
    """Fraction of Carnot of a DX CRAC from its rated NSenCOP p['NSenCOP_DX'] (AHRI 1360 rating point). The unit is
    selected at its rating point (air dT = delta_T_air) and evaporates at the coil temperature (HTE), as in operation.
    NSenCOP counts the indoor fan and its capacity is net of the fan heat (AHRI 1360, 3.2.27 and 6.3); the model counts
    that fan on its own, so it is taken out here."""
    dT = p['delta_T_air']
    T_sa = T_RA_RATED_DX - dT
    T_e = crah_water_temperatures(T_sa, dT, p['HTE'], p['delta_T_water'])[0]
    T_c = T_COND_RATED_AIR + p['dT_c_air']
    W = HAPropsSI('W', 'T', T_sa + 273.15, 'Tdp', TDP_RATED_DX + 273.15, 'P', 101325.0)
    rho = 1 / HAPropsSI('Vha', 'T', T_sa + 273.15, 'W', W, 'P', 101325.0)
    f = fan_power(1 / (CP_AIR * dT), rho, p['Fan_Pressure_CRAH'], p['Fan_e_CRAH'])  # fan kW per kW of room heat
    COP = (1 + f) / (1 / p['NSenCOP_DX'] - f)        # coil load / (compressor + condenser fans)
    return COP * (T_c - T_e) / (T_e + 273.15)


def cop_carnot(T_chw, T_cond_in, eta, dT_e, dT_c, lift_min):
    """COP with a constant fraction of Carnot eta. T_chw: leaving chilled water, degC (DX: supply air). T_cond_in:
    fluid entering the condenser, degC (outdoor air for air-cooled chillers and DX). dT_e, dT_c: evaporator and
    condenser approaches, K. Below lift_min (K, the lowest rated lift) the COP stops rising. Floats or arrays."""
    T_e = T_chw - dT_e + 273.15
    T_c = np.maximum(T_cond_in + dT_c + 273.15, T_e + lift_min)
    return eta * T_e / (T_c - T_e)


# Full-load COP of large water-cooled centrifugal chillers relative to their COP at 29.4 degC condenser water, at
# 6.7 degC chilled water: median of the 42 chillers of 2 MW or more in EnergyPlus Chillers.idf
COP_REL_T_COND = (12.8, 18.3, 23.9, 29.4)   # degC entering condenser water (55 / 65 / 75 / 85 degF)
COP_REL = (1.3911, 1.2320, 1.1146, 1.0)      # COP / COP at 29.4 degC


def cop_eta_carnot(T_chw, T_cond_in, COP_rated, dT_e, dT_c):
    """Water-cooled chiller COP: the Carnot COP times a fraction eta that changes with the lift, from the COP_REL
    table. At 6.7 degC chilled water it gives COP_rated x COP_REL at the table points; the table is used at any chilled
    water temperature. Below the lift of the first point (condenser water 6.1 K above the chilled water) the COP is
    held. T_cond_in: tower water entering the condenser, degC. Floats or arrays."""
    T_e = T_chw - dT_e + 273.15
    L_pts = np.asarray(COP_REL_T_COND) + dT_c - (T_CHW_RATED - dT_e)   # refrigerant lift of the table points, K
    L = np.maximum(T_cond_in + dT_c + 273.15 - T_e, L_pts[0])
    eta_rel_pts = np.asarray(COP_REL) * L_pts / L_pts[-1]

    eta_r = eta_carnot(COP_rated, T_COND_RATED_WATER, dT_e, dT_c)
    return eta_r * np.interp(L, L_pts, eta_rel_pts) * (T_e / L)


# Alternative for the water-cooled chiller, not used: PUE_WUE_D2C_WE_Chiller takes it with
# p['chiller_model_water'] = 'kadj' instead of the default 'carnot_eta'.
KADJ_LIFT_MIN = 11.0   # K, lowest lift of the range of the Kadj curve from the ASHRAE 90.1 standard, can't be changed as a test parameter


def cop_kadj(T_chw, T_cond_lvg, COP_ref, below_min='hold', clamp_evap=True):
    """Water-cooled chiller COP from the Kadj curve of ASHRAE 90.1 (Section 6.4.1.2.1, SI form):
    COP = COP_ref x Kadj / Kadj at the rating point (44 degF leaving chilled water, 94.3 degF leaving condenser
    water), with Kadj = A(lift) x B(T_chw). T_chw: leaving chilled water, T_cond_lvg: water leaving the condenser, degC.
    below_min 'hold': below 11 K of lift the COP stops rising; 'extrapolate': the polynomial as it is. clamp_evap: B at
    21.1 degC at most. The standard defines Kadj for the design temperatures of a chiller; here it is used hour by
    hour. Floats or arrays."""
    def A(lift):
        return 1.53181e-6 * lift**4 - 2.02076e-4 * lift**3 + 1.01800e-2 * lift**2 - 0.264958 * lift + 3.93073

    def B(T_evap):
        return 0.0027 * T_evap + 0.982

    lift = T_cond_lvg - T_chw
    if below_min == 'hold':
        lift = np.maximum(lift, KADJ_LIFT_MIN)
    elif below_min != 'extrapolate':
        raise ValueError(f"cop_kadj: below_min must be 'hold' or 'extrapolate', got {below_min!r}")
    elif np.any(np.asarray(lift) <= 0):
        raise ValueError('cop_kadj: condenser water not warmer than the chilled water, nothing to extrapolate')
    T_b = np.minimum(T_chw, 21.1) if clamp_evap else T_chw   # 21.1 degC: highest chilled water of the range
    T_evap_r = (44.00 - 32) / 1.8
    T_cond_r = (94.30 - 32) / 1.8
    return COP_ref * A(lift) * B(T_b) / (A(T_cond_r - T_evap_r) * B(T_evap_r))   # Kadj at the rating point: 1.0006


# PART 6 - NEW COMPONENTS
# Liquid cooling (heat split, CDU), dry cooler, adiabatic pads, and the approach of the open cooling tower.
# The plate heat exchanger and the CDU keep a fixed approach as in Lei (AT_HE, AT_cdu). The dry cooler (AT_dry at its
# design point) and the open tower are effectiveness-NTU models, so their approach changes every hour.
def liquid_heat_split(P_IT, f_liquid):
    """Split the IT heat between the liquid loop (cold plates, share f_liquid) and the room air.
    Returns (Q_liquid, Q_air_IT). The UPS, distribution and lighting losses are room air heat, added in the archetype."""
    Q_liquid = f_liquid*P_IT
    Q_air_IT = (1-f_liquid)*P_IT
    return Q_liquid, Q_air_IT


def cdu(Q_liquid, T_fws_supply, AT_cdu, delta_T_tcs, Pump_Pressure_TCS, Pump_e_TCS):
    """Coolant distribution unit: plate heat exchanger between the facility water (FWS) and the loop to the cold
    plates (TCS). The ASHRAE W class (W32, W45) is the facility water supply temperature.
    Returns (T_tcs_supply degC, m_tcs kg/s, P_pump_tcs kW)."""
    T_tcs_supply = T_fws_supply + AT_cdu
    m_tcs = Q_liquid / (CP_WATER * delta_T_tcs)
    P_pump_tcs = pump_power(m_tcs, Pump_Pressure_TCS, Pump_e_TCS)
    return T_tcs_supply, m_tcs, P_pump_tcs


def dry_cooler(T_db, T_sfw, T_rfw, Q, AT_dry, SFP_design, Q_design, P_oa, W, m_air_design, x_min=0.2):
    """Dry cooler (fan coil, no water) with a fixed installed coil, one hour. Q_design: the heat it rejects at full fan
    speed and design water flow with air at T_sfw - AT_dry; m_air_design: its dry air flow at full fans (kg/s).
    The coil keeps the UA of that design point (counterflow effectiveness-NTU). The water flow follows the load at the
    fixed loop dT (T_rfw - T_sfw), as the loop pumps assume, so at part load the coil sees less water than at design.
    Fans: full speed when the coil is the limit, otherwise the lowest speed whose capacity carries the load (UA scaled
    with the air flow); power by the cube law from SFP_design * Q_design, corrected for the air density, never below
    x_min.
    Returns (Q_free kW, P_fan kW, water leaving degC, fan speed fraction x)."""
    if Q <= 0 or T_db >= T_rfw:            # no load, or air as warm as the return water: fans off
        return 0.0, 0.0, T_rfw, 0.0
    T_db_design = T_sfw - AT_dry           # rating point: full fans reject Q_design at this air temperature
    dT = T_rfw - T_sfw
    # UA of the coil from the design point: full fans, design water flow
    C_air = m_air_design * CP_AIR          # kW/K at full fans
    C_water_design = Q_design / dT         # kW/K
    C_min = min(C_air, C_water_design)
    eps_design = Q_design / (C_min * (T_rfw - T_db_design))
    UA = _ntu_counterflow(eps_design, C_min / max(C_air, C_water_design)) * C_min
    # this hour: the water flow carries Q at the loop dT
    C_water = Q / dT
    C_min = min(C_air, C_water)
    Q_cap = _eps_counterflow(UA / C_min, C_min / max(C_air, C_water)) * C_min * (T_rfw - T_db)
    Q_free = min(Q, Q_cap)
    T_out = T_rfw - Q_free / Q * dT        # water leaving the dry cooler, degC
    rho = 1 / HAPropsSI('Vha', 'T', T_db + 273.15, 'W', W, 'P', P_oa)
    rho_design = 1 / HAPropsSI('Vha', 'T', T_db_design + 273.15, 'W', W, 'P', P_oa)
    r = rho / rho_design
    if Q_cap < Q:                          # the coil is the limit: full speed, the chiller trims the rest
        x = 1.0
    else:
        # smallest fan speed whose capacity still carries Q_free; air mass flow ratio x r, and UA ~ (x r)**0.8
        # (ASSUMPTION: the air side dominates the coil)
        def capacity(x):
            C_a = C_air * x * r
            c_min = min(C_a, C_water)
            UA_x = UA * (x * r) ** 0.8
            return _eps_counterflow(UA_x / c_min, c_min / max(C_a, C_water)) * c_min * (T_rfw - T_db)
        if capacity(x_min) >= Q_free:
            x = x_min
        else:
            lo, hi = x_min, 1.0
            for _ in range(30):
                mid = (lo + hi) / 2
                if capacity(mid) >= Q_free:
                    hi = mid
                else:
                    lo = mid
            x = hi
    P_fan = SFP_design * Q_design * r * x**3
    return Q_free, P_fan, T_out, x


def _ntu_counterflow(eps, m):
    """NTU of a counterflow exchanger from its effectiveness eps and capacity ratio m (inverse of _eps_counterflow)."""
    if not 0 < eps < 1:
        raise ValueError(f'dry cooler design point impossible: effectiveness {eps:.3f}')
    if abs(1 - m) < 1e-6:
        return eps / (1 - eps)
    return np.log((1 - eps * m) / (1 - eps)) / (1 - m)


def adiabatic_precooler(T_db, RH, P, eps_pad):
    """Air after wetted pads: T_out = T_db - eps_pad (T_db - T_wb), at constant enthalpy.
    Returns (T_out degC, W_in, W_out, dW kg/kg dry air); saturated air passes unchanged."""
    if eps_pad < 0 or eps_pad > 1:
        raise ValueError("Saturation efficiency eps_pad must be between 0 and 1.")
    T_wb = HAPropsSI('Twb', 'T', T_db + 273.15, 'P', P, 'RH', RH / 100) - 273.15   # degC
    W_in = HAPropsSI('W', 'T', T_db + 273.15, 'P', P, 'RH', RH / 100)               # kg/kg dry air
    # saturated air: the pads cannot cool it (also catches T_wb > T_db by round-off)
    if T_db - T_wb <= 1e-6:
        return (T_db, W_in, W_in, 0.0)
    T_out = T_db - eps_pad * (T_db - T_wb)          # >= T_wb because eps_pad <= 1
    H_in = HAPropsSI('H', 'T', T_db + 273.15, 'P', P, 'RH', RH / 100)
    W_out = HAPropsSI('W', 'T', T_out + 273.15, 'H', H_in, 'P', P)   # same enthalpy
    return (T_out, W_in, W_out, W_out - W_in)


def evaporative_water_use(m_dry_air, dW, CoC, drift_fraction):
    """Water of an evaporative device, kg/s: evaporation m_dry_air * dW, drift as a share of the evaporation (the
    tower's Windage_p is a share of the circulating water instead), blowdown keeping the solids at CoC cycles.
    Returns (evaporation, drift, blowdown, make_up)."""
    evaporation = m_dry_air * dW
    drift = drift_fraction * evaporation
    blowdown = max(evaporation / (CoC - 1) - drift, 0.0)   # drift already carries solids out
    make_up = evaporation + drift + blowdown
    return evaporation, drift, blowdown, make_up


def adiabatic_dry_cooler(T_db, RH, P, T_sfw, T_rfw, Q, AT_dry, SFP_design, Q_design,
                         m_air_design, eps_pad, CoC_pad, drift_pad, adiabatic=True,
                         T_switch=None, x_min=0.2, x_wet=None, wet=None, T_pads_min=None):
    """Dry cooler with adiabatic pads (hybrid), one hour. It runs dry first; if that does not carry Q, the pads pre-cool
    the air (adiabatic_precooler) and the dry cooler runs again. The trim chiller takes what is left (_dry_plant).
    Pad water comes from the air through the pads, x * m_air_design (kg/s).
    Pads: wet=None follows the rule (pads only when the dry cooler at full speed misses the setpoint, or from fan
    speed x_wet if given, and not below T_switch if given); wet=True / False forces them on / off this hour.
    No pads below T_pads_min (cold-weather lockout), and none when they would not help (saturated air).
    Modes: 'dry', 'dry+chiller', 'adiabatic', 'adiabatic+chiller', 'chiller'.
    Returns a dict: mode, Q_free, P_fan, x, T_air_coil, T_water_out, water (evaporation, drift, blowdown, make_up in
    kg/s)."""
    no_water = {'evaporation': 0.0, 'drift': 0.0, 'blowdown': 0.0, 'make_up': 0.0}
    # dry mode
    W_oa = HAPropsSI('W', 'T', T_db + 273.15, 'R', RH / 100, 'P', P)  # kg/kg dry air
    Q_free, P_fan, T_water_out, x = dry_cooler(T_db, T_sfw, T_rfw, Q, AT_dry, SFP_design, Q_design, P, W_oa, m_air_design, x_min)
    dry = {'mode': 'dry' if Q_free >= Q else ('dry+chiller' if Q_free > 0 else 'chiller'),
           'Q_free': Q_free, 'P_fan': P_fan, 'x': x, 'T_air_coil': T_db, 'T_water_out': T_water_out,
           'water': no_water}
    # pads not possible: configuration without pads, decision 'off', or cold-weather lockout
    if not adiabatic or wet is False or (T_pads_min is not None and T_db < T_pads_min):
        return dry
    if wet is None:
        # rule: pads when the dry cooler misses the setpoint, or from fan speed x_wet; not below T_switch
        need = Q_free < Q or (x_wet is not None and x >= x_wet)
        if not need or (T_switch is not None and T_db < T_switch):
            return dry

    # adiabatic mode: pre-cooled, moister air on the coil
    T_pre, _, W_pre, dW = adiabatic_precooler(T_db, RH, P, eps_pad)
    Q_free, P_fan, T_water_out, x = dry_cooler(T_pre, T_sfw, T_rfw, Q, AT_dry, SFP_design, Q_design, P, W_pre, m_air_design, x_min)
    # the pads add no free cooling and save no fan power (e.g. saturated air): keep them dry
    if Q_free < dry['Q_free'] or (Q_free == dry['Q_free'] and P_fan >= dry['P_fan']):
        return dry
    m_air = x * m_air_design              # kg/s dry air through the pads
    evaporation, drift, blowdown, make_up = evaporative_water_use(m_air, dW, CoC_pad, drift_pad)
    return {'mode': 'adiabatic' if Q_free >= Q else 'adiabatic+chiller',
            'Q_free': Q_free, 'P_fan': P_fan, 'x': x, 'T_air_coil': T_pre, 'T_water_out': T_water_out,
            'water': {'evaporation': evaporation, 'drift': drift, 'blowdown': blowdown, 'make_up': make_up}}


# Open cooling tower: Merkel's theory in effectiveness-NTU form, written on the air side. The NTU comes from one
# design point (tower_ntu); each hour, tower_approach gives the approach for the weather of that hour.
def _h_sat(T, P):
    """Enthalpy of saturated air at T degC, kJ/kg dry air."""
    return HAPropsSI('H', 'T', T + 273.15, 'P', P, 'R', 1.0) / 1000


def _cp_liquid(T, P):
    """cp of liquid water at T degC, kJ/(kg K), not below the triple point."""
    return PropsSI('C', 'T', max(T, 0.01) + 273.15, 'P', P, 'IF97::Water') / 1000


def _eps_counterflow(NTU, m):
    """Counterflow effectiveness; NTU and capacity ratio m of the same (air) side."""
    if abs(1 - m) < 1e-6:
        return NTU / (1 + NTU)
    e = np.exp(-NTU * (1 - m))
    return (1 - e) / (1 - m * e)


def tower_ntu(Twb_d, AT_CT, delta_T_CT, LGRatio, P_oa):
    """Air-side NTU(number of transfer units) of the tower from its design point: approach AT_CT (K) and range delta_T_CT (K) at the design wet
    bulb Twb_d (degC), liquid-to-gas ratio LGRatio. Raises ValueError if the approach is too small for this L/G and
    range."""
    T_cold = Twb_d + AT_CT
    T_hot = T_cold + delta_T_CT
    cp_w = _cp_liquid(T_cold + delta_T_CT / 2, P_oa)
    h_hot = _h_sat(T_hot, P_oa)
    m = (h_hot - _h_sat(T_cold, P_oa)) / delta_T_CT / (LGRatio * cp_w)   # m* = c_s / (L/G cp_w)
    eps = LGRatio * cp_w * delta_T_CT / (h_hot - _h_sat(Twb_d, P_oa))   # design air saturated at Twb_d
    if not 0 < eps < min(1.0, 1 / m):
        raise ValueError(f'tower_ntu: design approach too small for this L/G and range '
                         f'(eps_a {eps:.3f}, limit {min(1.0, 1 / m):.3f})')
    if abs(1 - m) < 1e-6:
        return eps / (1 - eps)
    return np.log((1 - eps * m) / (1 - eps)) / (1 - m)


def tower_approach(T_oa, RH_oa, P_oa, NTU, delta_T_CT, LGRatio):
    """Approach of an open counterflow tower (cold water - wet bulb, K) in this hour's weather, at fixed NTU, range
    and L/G. Lei kept the approach fixed, but at fixed flows it grows as the wet bulb falls (the saturation curve
    flattens). Solved for the cold water temperature with brentq."""
    h_in = HAPropsSI('H', 'T', T_oa + 273.15, 'P', P_oa, 'R', RH_oa / 100) / 1000  # kJ/kg dry air
    T_wb = HAPropsSI('Twb', 'T', T_oa + 273.15, 'P', P_oa, 'R', RH_oa / 100) - 273.15

    def balance(T_cold):
        # heat given by the water minus heat taken by the air, per kg of dry air
        T_hot = T_cold + delta_T_CT
        h_hot = _h_sat(T_hot, P_oa)
        cp_w = _cp_liquid(T_cold + delta_T_CT / 2, P_oa)
        m = (h_hot - _h_sat(T_cold, P_oa)) / delta_T_CT / (LGRatio * cp_w)   # m* = c_s / (L/G cp_w)
        return LGRatio * cp_w * delta_T_CT - _eps_counterflow(NTU, m) * (h_hot - h_in)

    T_cold = brentq(balance, T_wb, T_wb + 30, xtol=1e-4)
    return T_cold - T_wb

# PART 7 - NEW ARCHETYPES
# Every archetype computes one hour: f(T_oa degC, RH_oa %, P_oa Pa, p, ..., u). p is a dict of named parameters (a
# full set is DESIGN in example_DC_sim.py); u = IT load / design IT load. The equipment is sized at u = 1 and stays
# the same when u changes. Each returns a dict (_result), per kW of actual IT:
#   PUE, and the power terms P (kW/kW): IT, ups_loss, dist_loss, lighting, fans_air, fans_rejection, pumps, chiller
#   WUE (L/kWh of IT energy), and the water terms: evaporation, drift, blowdown, humidification
#   mode (plant state), Q_free and Q_chiller (kW per kW of design IT), plus extra keys given in each docstring

# Input checks: each archetype calls check_inputs first, so a value in the wrong unit or a forgotten key stops the
# run instead of giving a wrong result. Keys a function reads with p.get (options with a default) are in KNOWN_KEYS,
# so a misspelled one is reported.
KNOWN_KEYS = {
    'UPS_e', 'PD_lr', 'L_percentage', 'T_up', 'T_lw', 'dp_up', 'dp_lw', 'RH_up', 'RH_lw', 'delta_T_air', 'SHR', 'HTE',
    'Fan_Pressure_CRAH', 'Fan_e_CRAH', 'delta_T_water', 'Pump_Pressure_HD', 'Pump_e_HD', 'Pump_Pressure_CW',
    'Pump_e_CW', 'Pump_Pressure_WE', 'Pump_e_WE', 'AT_HE', 'AT_CT', 'delta_T_CT', 'LGRatio', 'Fan_Pressure_CT',
    'Fan_e_CT', 'n_fill', 'tower_fan_control', 'tower_lift_control', 'Pump_Pressure_CT', 'Pump_e_CT', 'CC',
    'Windage_p', 'pcop', 'chiller_model_water', 'kadj_below_min', 'kadj_clamp_evap', 'COP_rated_water',
    'COP_rated_air', 'dT_e', 'dT_c_water', 'dT_c_air', 'lift_min_water', 'lift_min_air', 'AT_dry', 'dry_coil_ref',
    'SFP_dry', 'm_air_dry', 'eps_pad', 'CoC_pad', 'drift_pad', 'T_switch', 'x_wet', 'T_pads_min', 'freeze_protection',
    'glycol', 'f_liquid', 'T_fws_supply', 'dT_fws', 'AT_cdu', 'dT_tcs', 'Pump_Pressure_TCS', 'Pump_e_TCS', 'Twb_d',
    'x_min', 'oversize', 'Q_design_air', 'Q_design_liquid', 'NSenCOP_DX'}


def check_inputs(T_oa, RH_oa, P_oa, p, u, required=()):
    """Stop on weather or load in the wrong unit and on a missing required key; warn once on an unknown key (typo)
    and on RH below 1 % (RH is in %, not a fraction). required: keys that must be in p, even as None."""
    if not -50 <= T_oa <= 60:
        raise ValueError(f'T_oa = {T_oa}: outdoor dry bulb in degC expected')
    if not 0 <= RH_oa <= 100:
        raise ValueError(f'RH_oa = {RH_oa}: relative humidity in % (0 to 100) expected')
    if RH_oa < 1:
        warnings.warn('RH_oa below 1 %: relative humidity is in %, not a fraction')
    if not 5e4 <= P_oa <= 1.1e5:
        raise ValueError(f'P_oa = {P_oa}: station pressure in Pa expected')
    if not 0.1 <= u <= 1.5:
        raise ValueError(f'u = {u}: IT load / design IT load between 0.1 and 1.5 expected')
    if not p['T_lw'] < p['T_up']:
        raise ValueError(f"T_lw = {p['T_lw']} must be below T_up = {p['T_up']} (degC)")
    if not (p['delta_T_air'] > 0 and p['delta_T_water'] > 0):
        raise ValueError('delta_T_air and delta_T_water must be > 0 (K)')
    for key in required:
        if key not in p:
            raise KeyError(f"p['{key}'] missing; give it explicitly (see the docstring)")
    unknown = []
    for key in p:
        if key not in KNOWN_KEYS:
            unknown.append(key)
    if unknown:
        warnings.warn(f'parameters not used by this model (typo?): {sorted(unknown)}')


def _losses(p):
    """UPS, distribution and lighting losses, kW per kW IT (terms of it_heat_load)."""
    return {'ups_loss': 1 / p['UPS_e'] - 1, 'dist_loss': 1 / (1 - p['PD_lr']) - 1,
            'lighting': p['L_percentage']}


def _result(P, water, mode, Q_free, Q_chiller, P_IT=1.0, **extra):
    """Output dict per kW of actual IT power P_IT (kW per kW of design IT): powers in kW per kW IT (they sum to PUE),
    water kg/s -> L per kWh of IT energy. Q_free and Q_chiller stay in kW per kW of design IT."""
    if P_IT <= 0:
        raise ValueError('P_IT (IT load / design IT load) must be > 0')
    P = {k: v / P_IT for k, v in P.items()}
    water = {k: v * 3600 / P_IT for k, v in water.items()}
    return {'PUE': sum(P.values()), 'WUE': sum(water.values()), 'P': P, 'water': water,
            'mode': mode, 'Q_free': Q_free, 'Q_chiller': Q_chiller, 'P_IT': P_IT, **extra}


def _crah(T_oa, RH_oa, P_oa, Q_air, p, Q_air_design=None):
    """Air side of a CRAH room, one hour. Supply air at T_up, humidity in the middle of the window (Chiller_system);
    air flow Q_air / (CP_AIR delta_T_air); fans sized at Q_air_design with the cube law below it (Lei's linear fan if
    None); coil water from crah_water_temperatures. Water condenses only on a wet coil (coil_shr), and the spray
    humidifier puts it back. Coil load = Q_air + fan power.
    Q_air: heat released in the room air, kW per kW IT.
    Returns a dict: Q_coil, P_fan, T_sfw, T_rfw, humidification (kg/s), P_pump_hd, Q_lat."""
    dT_air = p['delta_T_air']
    T_sa, d_sa, _ = Chiller_system(p['T_up'], p['T_lw'], p['dp_up'], p['dp_lw'], p['RH_up'], p['RH_lw'],
                                   T_oa, RH_oa, P_oa, dT_air)
    T_ra = T_sa + dT_air
    m_sa = Q_air / (CP_AIR * dT_air)
    rho_sa = 1 / HAPropsSI('Vha', 'T', T_sa + 273.15, 'W', d_sa, 'P', P_oa)
    if Q_air_design is None:
        P_fan = fan_power(m_sa, rho_sa, p['Fan_Pressure_CRAH'], p['Fan_e_CRAH'])
    else:
        # installed fans sized at the design air flow, cube law below it
        m_sa_d = Q_air_design / (CP_AIR * dT_air)
        P_full = fan_power(m_sa_d, rho_sa, p['Fan_Pressure_CRAH'], p['Fan_e_CRAH'])
        P_fan = fan_cube(P_full, Q_air / Q_air_design, p.get('x_min', 0.2))
    T_sfw, T_rfw = crah_water_temperatures(T_sa, dT_air, p['HTE'], p['delta_T_water'])
    SHR_used = coil_shr(p['SHR'], T_sfw, T_ra, d_sa, P_oa)[0]
    Q_lat = Q_air / SHR_used - Q_air
    hd = 0.0
    if Q_lat > 0:
        T_cond = HAPropsSI('Tdp', 'T', T_sa + 273.15, 'W', d_sa, 'P', P_oa) - 273.15
        hd = Q_lat / latent_heat_condensation(T_ra, T_cond)
    return {'Q_coil': Q_air + P_fan, 'P_fan': P_fan, 'T_sfw': T_sfw, 'T_rfw': T_rfw,
            'humidification': hd, 'P_pump_hd': pump_power(hd, p['Pump_Pressure_HD'], p['Pump_e_HD']),
            'Q_lat': Q_lat}


def dry_coil(p, dT_loop):
    """Fan power (kW) and dry air flow (kg/s) of a loop's dry cooler per kW of design heat, from one vendor coil
    p['dry_coil_ref'] = {'Q': kW, 'ITD': K, 'P_fan': kW, 'm_air': kg/s}. With the ITD rule the same coil carries
    Q * ITD_d / ITD at the loop's design ITD_d = dT_loop + AT_dry. Without 'dry_coil_ref': p['SFP_dry'] and
    p.get('m_air_dry'). Returns (SFP, m_air)."""
    ref = p.get('dry_coil_ref')
    if ref is None:
        if 'SFP_dry' not in p or 'm_air_dry' not in p:
            raise KeyError("dry cooler: give p['dry_coil_ref'] (vendor coil) or both p['SFP_dry'] and p['m_air_dry']")
        return p['SFP_dry'], p['m_air_dry']
    Q_d = ref['Q'] * (dT_loop + p['AT_dry']) / ref['ITD']
    return ref['P_fan'] / Q_d, ref['m_air'] / Q_d


def glycol_props(fluid, T):
    """Density (kg/m3) and cp (kJ/(kg K)) of a loop fluid at T degC, a CoolProp mixture such as 'INCOMP::MPG[0.35]'.
    Viscosity is not modelled: the pump head stays at its water value."""
    T_K = T + 273.15
    return PropsSI('D', 'T', T_K, 'P', 2e5, fluid), PropsSI('C', 'T', T_K, 'P', 2e5, fluid) / 1000


def _dry_plant(T_oa, RH_oa, P_oa, T_sup, T_ret, Q, Q_design, p, adiabatic, free_cooling=True, pads=None):
    """One facility water loop with a dry cooler (pads optional) in series with an air-cooled trim chiller, one hour.
    The dry cooler pre-cools the return water (adiabatic_dry_cooler) and the chiller brings it to T_sup, rejecting its
    heat to the outdoor air. The dry cooler is bypassed when its fans would cost more than the chiller work they save.
    free_cooling=False: no dry cooler, the chiller takes all of Q. pads: None (rule), True or False this hour.
    Q_design: installed capacity of the loop (kW per kW design IT).
    Freeze protection p['freeze_protection']: None (water), 'glycol' (p['glycol'] in the whole loop) or 'hx' (plate
    heat exchanger and a glycol loop to the dry cooler, with its own pump).
    Returns a dict: mode, Q_free, Q_chiller, P_chiller, P_fan, P_pump, evaporation, drift, blowdown (kg/s), x (dry
    cooler fan speed) and over_capacity (Q > Q_design)."""
    if Q <= 0:
        return {'mode': 'off', 'Q_free': 0.0, 'Q_chiller': 0.0, 'P_chiller': 0.0, 'P_fan': 0.0,
                'P_pump': 0.0, 'evaporation': 0.0, 'drift': 0.0, 'blowdown': 0.0, 'x': 0.0, 'over_capacity': False}
    fp = p.get('freeze_protection') if free_cooling else None      # only the loop with a dry cooler goes outdoors
    if fp not in (None, 'glycol', 'hx'):
        raise ValueError("freeze_protection must be None, 'glycol' or 'hx'")
    shift = p['AT_HE'] if fp == 'hx' else 0.0                      # indirect: colder glycol on the dry cooler
    if free_cooling:
        SFP, m_air = dry_coil(p, T_ret - T_sup)
        pad = (lambda k: p[k]) if adiabatic else p.get
        m_air_design = m_air * Q_design
        dc = adiabatic_dry_cooler(T_oa, RH_oa, P_oa, T_sup - shift, T_ret - shift, Q, p['AT_dry'], SFP, Q_design,
                                  m_air_design, pad('eps_pad'), pad('CoC_pad'), pad('drift_pad'),
                                  adiabatic=adiabatic, T_switch=p.get('T_switch'), x_min=p.get('x_min', 0.2),
                                  x_wet=p.get('x_wet'), wet=pads, T_pads_min=p.get('T_pads_min'))
    else:
        # no dry cooler: the air-cooled chiller takes all of Q (2(e), 3(d))
        dc = {'mode': 'chiller', 'Q_free': 0.0, 'P_fan': 0.0,
              'water': {'evaporation': 0.0, 'drift': 0.0, 'blowdown': 0.0}}
    Q_chiller = max(Q - dc['Q_free'], 0.0)
    P_chiller = 0.0
    if Q_chiller > 0:
        eta = eta_carnot(p['COP_rated_air'], T_COND_RATED_AIR, p['dT_e'], p['dT_c_air']) * (1 + p['pcop'])
        COP = cop_carnot(T_sup, T_oa, eta, p['dT_e'], p['dT_c_air'], p['lift_min_air'])
        # the dry cooler runs only if it saves electricity: with a small free share its fans cost more than they save
        if dc['P_fan'] >= dc['Q_free'] / COP:
            dc = {'mode': 'chiller', 'Q_free': 0.0, 'P_fan': 0.0,
                  'water': {'evaporation': 0.0, 'drift': 0.0, 'blowdown': 0.0}}
            Q_chiller = Q
        P_chiller = Q_chiller / COP
    # facility pump; direct glycol changes the volume flow (cp, density), indirect adds the glycol-loop pump
    dT = T_ret - T_sup
    if fp == 'glycol':
        rho_g, cp_g = glycol_props(p['glycol'], (T_sup + T_ret) / 2)
        P_pump = pump_power(Q / (cp_g * dT), p['Pump_Pressure_CW'], p['Pump_e_CW'], liquid_density=rho_g)
    else:
        P_pump = pump_power(Q / (CP_WATER * dT), p['Pump_Pressure_CW'], p['Pump_e_CW'])
        if fp == 'hx' and dc['Q_free'] > 0:
            rho_g, cp_g = glycol_props(p['glycol'], (T_sup + T_ret) / 2 - shift)
            P_pump += pump_power(Q / (cp_g * dT), p['Pump_Pressure_CW'], p['Pump_e_CW'], liquid_density=rho_g)
    w = dc['water']
    return {'mode': dc['mode'], 'Q_free': dc['Q_free'], 'Q_chiller': Q_chiller, 'P_chiller': P_chiller,
            'P_fan': dc['P_fan'], 'P_pump': P_pump, 'evaporation': w['evaporation'], 'drift': w['drift'],
            'blowdown': w['blowdown'], 'x': dc.get('x', 0.0), 'over_capacity': Q > Q_design * (1 + 1e-9)}


def _loop_info(d, Q_loop, P_IT):
    """State of one loop in one hour: mode, x_fan (dry cooler fan speed; None for a tower loop), chiller_share (chiller
    heat / loop heat), pad_water (pad evaporation + drift + blowdown, L per kWh of IT energy)."""
    pad = d.get('evaporation', 0.0) + d.get('drift', 0.0) + d.get('blowdown', 0.0)
    return {'mode': d['mode'], 'x_fan': d.get('x'),
            'chiller_share': d['Q_chiller'] / Q_loop if Q_loop > 0 else 0.0, 'pad_water': pad * 3600 / P_IT}


def PUE_WUE_CRAH_DryCooler_AIRChiller(T_oa, RH_oa, P_oa, p, adiabatic=True, u=1.0, free_cooling=True, pads=None):
    """CRAH room, dry cooler and air-cooled trim chiller: 2(c) with pads (adiabatic=True), 2(d) without; 2(e) with
    free_cooling=False (no dry cooler, the chiller does it all). pads: None (rule of p), True or False this hour.
    Installed capacity: p['Q_design_air'] if given, else the coil load at u = 1 times p.get('oversize', 1.0).
    Extra key: 'loops' = {'air': ...} (_loop_info)."""
    check_inputs(T_oa, RH_oa, P_oa, p, u, required=('freeze_protection',) if free_cooling else ())
    Q = it_heat_load(u, p['UPS_e'], p['PD_lr'], p['L_percentage'])
    Q_air_d = it_heat_load(1, p['UPS_e'], p['PD_lr'], p['L_percentage'])   # room heat at the design IT load
    air = _crah(T_oa, RH_oa, P_oa, Q, p, Q_air_design=Q_air_d)
    # installed capacity: sized at the design IT load (u = 1) and fixed when u changes
    if 'Q_design_air' in p:
        Q_design = p['Q_design_air']
    else:
        air_d = air if u == 1 else _crah(T_oa, RH_oa, P_oa, Q_air_d, p, Q_air_design=Q_air_d)
        Q_design = air_d['Q_coil'] * p.get('oversize', 1.0)
    plant = _dry_plant(T_oa, RH_oa, P_oa, air['T_sfw'], air['T_rfw'], air['Q_coil'], Q_design, p, adiabatic,
                       free_cooling, pads=pads)
    P = {'IT': u, **{k: u * v for k, v in _losses(p).items()}, 'fans_air': air['P_fan'],
         'fans_rejection': plant['P_fan'], 'pumps': air['P_pump_hd'] + plant['P_pump'], 'chiller': plant['P_chiller']}
    water = {'evaporation': plant['evaporation'], 'drift': plant['drift'], 'blowdown': plant['blowdown'],
             'humidification': air['humidification']}
    return _result(P, water, plant['mode'], plant['Q_free'], plant['Q_chiller'], P_IT=u,
                   over_capacity=plant['over_capacity'], loops={'air': _loop_info(plant, air['Q_coil'], u)})


def PUE_WUE_D2C_WE_Chiller(T_oa, RH_oa, P_oa, p, u=1.0, economizer=True):
    """Direct-to-chip liquid cooling (share f_liquid) and CRAH air for the rest, both loops on one open cooling tower:
    3(a); 2(a) with p['f_liquid'] = 0. Each loop: waterside economizer (plate heat exchanger) in series with a
    water-cooled chiller. economizer=False: chillers only, 3(a.2) and 2(b).
    Tower: fixed approach p['AT_CT'], or with p['Twb_d'] (site design wet bulb) the hourly approach (tower_ntu,
    tower_approach). It keeps its design water flow, so the range falls with the load (u * delta_T_CT). Its fan slows
    down (r_CT < 1, not below p.get('x_min', 0.2)) when every loop is fully free, or when the chillers sit at their
    lift floor (p['tower_lift_control']); it runs at full speed while a loop is on partial free cooling. The tower
    rejects the heat of both loops and of the chillers.
    Chiller COP: p['chiller_model_water'] = 'carnot_eta' (default, cop_eta_carnot) or 'kadj' (cop_kadj, not used).
    'mode' is the liquid loop ('free', 'free+chiller', 'chiller'; 'off' at f_liquid = 0), 'mode_air' the air loop.
    Extra keys: mode_air, AT_CT, exit_ok, r_CT, loops."""
    check_inputs(T_oa, RH_oa, P_oa, p, u, required=('Twb_d',))
    losses = {k: u * v for k, v in _losses(p).items()}
    Q_liquid, Q_air_IT = liquid_heat_split(u, p['f_liquid'])
    Q_air = Q_air_IT + sum(losses.values())
    P_tcs = cdu(Q_liquid, p['T_fws_supply'], p['AT_cdu'], p['dT_tcs'], p['Pump_Pressure_TCS'], p['Pump_e_TCS'])[2]
    air = _crah(T_oa, RH_oa, P_oa, Q_air, p,
                Q_air_design=liquid_heat_split(1, p['f_liquid'])[1] + sum(_losses(p).values()))
    # fixed installed tower at design water flow: the range falls with the load
    range_CT = u * p['delta_T_CT']
    # tower water: fixed approach, or hourly from the design wet bulb; NTU from the design range
    Twb_oa = HAPropsSI('Twb', 'T', T_oa + 273.15, 'R', RH_oa / 100, 'P', P_oa) - 273.15
    AT_CT = p['AT_CT']
    if p.get('Twb_d') is not None:
        NTU = tower_ntu(p['Twb_d'], AT_CT, p['delta_T_CT'], p['LGRatio'], P_oa)
        AT_CT = tower_approach(T_oa, RH_oa, P_oa, NTU, range_CT, p['LGRatio'])
    # water-cooled chiller: 'carnot_eta' (default) or 'kadj' (alternative, not used), Kadj on the water leaving the
    # condenser = tower cold water + range_CT
    model = p.get('chiller_model_water', 'carnot_eta')
    if model not in ('carnot_eta', 'kadj'):
        raise ValueError(f"chiller_model_water must be 'carnot_eta' or 'kadj', got {model!r}")
    below_min = p.get('kadj_below_min', 'hold')

    def cop_water(T_sup):
        # COP of the chiller of one loop, with the tower at full fan speed
        if model == 'carnot_eta':
            return cop_eta_carnot(T_sup, Twb_oa + AT_CT, p['COP_rated_water'] * (1 + p['pcop']), p['dT_e'], p['dT_c_water'])
        return cop_kadj(T_sup, Twb_oa + AT_CT + range_CT, p['COP_rated_water'] * (1 + p['pcop']), below_min,
                        p.get('kadj_clamp_evap', True))

    def T_cond_in_min(T_sup):
        # coldest water entering the condenser that the chiller of one loop can still use: below it the COP is held
        # (its lift floor), so the tower fan may slow down to it (fan rule below)
        if model == 'carnot_eta':
            # refrigerant lift L >= L_pts[0] with fixed approaches <=> T_cond_in - T_sup >= 12.8 - 6.7 = 6.1 K
            # (dT_e and dT_c cancel): the water-side lift of the 55 degF point at 44 degF chilled water
            return T_sup + COP_REL_T_COND[0] - T_CHW_RATED
        # 'kadj' held below 11 K: the water leaving the condenser (tower water + range_CT) 11 K above the chilled water
        return T_sup + KADJ_LIFT_MIN - range_CT

    # each loop: economizer (plate heat exchanger) in series with its chiller
    loops = {'liquid': (Q_liquid, p['T_fws_supply'], p['T_fws_supply'] + p['dT_fws']),
             'air': (air['Q_coil'], air['T_sfw'], air['T_rfw'])}
    out = {}
    for name, (Q_loop, T_sup, T_ret) in loops.items():
        Q_free = waterside_economizer(T_sup, T_ret, Twb_oa, AT_CT, p['AT_HE'], Q_loop)[1] if economizer and Q_loop > 0 else 0.0
        Q_ch = Q_loop - Q_free
        P_ch = Q_ch / cop_water(T_sup) if Q_ch > 0 else 0.0
        m = 1 / (CP_WATER * (T_ret - T_sup))      # kg/s of loop water per kW
        P_pump = (pump_power(Q_free * m, p['Pump_Pressure_WE'], p['Pump_e_WE'])
                  + pump_power(Q_ch * m, p['Pump_Pressure_CW'], p['Pump_e_CW']))
        mode = 'off' if Q_loop <= 0 else ('free' if Q_ch <= 0 else ('free+chiller' if Q_free > 0 else 'chiller'))
        out[name] = {'Q_free': Q_free, 'Q_chiller': Q_ch, 'P_chiller': P_ch, 'P_pump': P_pump, 'mode': mode}
    # one tower rejects everything: both loops and both compressors
    P_chiller = out['liquid']['P_chiller'] + out['air']['P_chiller']
    Q_tower = Q_liquid + air['Q_coil'] + P_chiller
    # tower fan speed: r = air flow / design air flow, the water flow stays at design
    x_min = p.get('x_min', 0.2)
    r = 1.0

    def approach(r):
        # fill KaV/L = c (L/G)**-n at fixed water flow: air-side NTU = NTU_d r**(n - 1); None = no root
        try:
            return tower_approach(T_oa, RH_oa, P_oa, NTU * r ** (p['n_fill'] - 1), range_CT, p['LGRatio'] / r)
        except (ValueError, RuntimeError):
            return None

    # Only with the hourly approach (with a fixed approach the air flow changes nothing). The fan takes the smallest r
    # in [x_min, 1] that keeps the approach at or below A_max:
    #   every loop with load fully free at full speed: the loops stay fully free;
    #   chillers with a lift floor ('carnot_eta', or 'kadj' held below 11 K) and no loop on partial free cooling
    #   (p['tower_lift_control']): a free loop stays free and a chiller stays at its floor, so no chiller power
    #   changes. This holds the condenser water at the floor, as a setpoint.
    # A loop on 'free+chiller' keeps the fan at full speed (assumption: free cooling first, no fan vs chiller
    # trade-off), and so does a chiller above its floor at full speed.
    loaded = {name: v for name, v in loops.items() if v[0] > 0}
    A_max = None
    if p.get('Twb_d') is not None and p.get('tower_fan_control', True) and loaded:
        modes = {out[name]['mode'] for name in loaded}
        if modes == {'free'}:
            # full-free condition of waterside_economizer
            A_max = min(T_sup for _, T_sup, _ in loaded.values()) - p['AT_HE'] - Twb_oa
        elif (p.get('tower_lift_control', True) and (model == 'carnot_eta' or (model == 'kadj' and below_min == 'hold'))
              and modes <= {'free', 'chiller'}):
            A_max = min(T_sup - p['AT_HE'] - Twb_oa if out[name]['mode'] == 'free'
                        else T_cond_in_min(T_sup) - Twb_oa
                        for name, (_, T_sup, _) in loaded.items())
            if A_max < AT_CT:
                A_max = None      # a chiller is above its floor at full speed: nothing to give
    if A_max is not None:
        # tower_approach solves up to 30 K above the wet bulb: a larger target (no economizer, wet bulb below about
        # 0 degC) is capped there, and the tower then runs colder than the lift floor needs
        A_max = min(A_max, 30.0)
        a = approach(x_min)
        if a is not None and a <= A_max:
            r, AT_CT = x_min, a
        else:
            # bisection, 10 steps; hi stays on the feasible side (r = 1 is: the approach at full speed <= A_max)
            lo, hi, a_hi = x_min, 1.0, AT_CT
            for _ in range(10):
                mid = (lo + hi) / 2
                a = approach(mid)
                if a is not None and a <= A_max:
                    hi, a_hi = mid, a
                else:
                    lo = mid
            r, AT_CT = hi, a_hi
    # air flow LGRatio / r; drift Windage_p * r (design drift x air flow ratio, as in EnergyPlus)
    ct = Cooling_Tower(T_oa, RH_oa, P_oa, AT_CT, u, Q_tower, range_CT, p['Windage_p'] * r, p['CC'], p['LGRatio'] / r)
    # outlet air hotter than the hot water (exit_ok False, impossible): more air, 0.1 steps
    while not ct[7] and r < 1:
        r = min(r + 0.1, 1.0)
        AT_CT = approach(r)
        ct = Cooling_Tower(T_oa, RH_oa, P_oa, AT_CT, u, Q_tower, range_CT, p['Windage_p'] * r, p['CC'], p['LGRatio'] / r)
    rho_oa = 1 / HAPropsSI('Vha', 'T', T_oa + 273.15, 'R', RH_oa / 100, 'P', P_oa)
    # fan: design air flow ct[1] / r at full speed, cube law; r = 1 gives Lei's fan
    P_fan_CT = fan_cube(fan_power(ct[1] / r, rho_oa, p['Fan_Pressure_CT'], p['Fan_e_CT']), r, x_min)
    P_pump_CT = pump_power(Q_tower / (CP_WATER * range_CT), p['Pump_Pressure_CT'], p['Pump_e_CT'])
    P = {'IT': u, **losses, 'fans_air': air['P_fan'], 'fans_rejection': P_fan_CT,
         'pumps': P_tcs + air['P_pump_hd'] + out['liquid']['P_pump'] + out['air']['P_pump'] + P_pump_CT,
         'chiller': P_chiller}
    water = {'evaporation': ct[3], 'drift': ct[4], 'blowdown': ct[5], 'humidification': air['humidification']}
    return _result(P, water, out['liquid']['mode'], out['liquid']['Q_free'] + out['air']['Q_free'],
                   out['liquid']['Q_chiller'] + out['air']['Q_chiller'], P_IT=u, mode_air=out['air']['mode'],
                   AT_CT=AT_CT, exit_ok=ct[7], r_CT=r,
                   loops={name: _loop_info(out[name], loops[name][0], u) for name in out})


def PUE_WUE_D2C_DryCooler_AIRChiller(T_oa, RH_oa, P_oa, p, adiabatic=True, u=1.0, free_cooling=True, pads=None):
    """Direct-to-chip liquid cooling and CRAH air, each loop on its own dry cooler and air-cooled trim chiller: 3(b) with
    pads (adiabatic=True), 3(c) without; 3(d) with free_cooling=False. Both loops get the same equipment, so
    adiabatic=False keeps the whole site dry. pads: None (rule of p), True or False this hour, both loops.
    Installed capacity: p['Q_design_liquid'] / p['Q_design_air'] if given, else the loop loads at u = 1 times
    p.get('oversize', 1.0). 'mode' is the liquid loop, 'mode_air' the air loop.
    Extra keys: mode_air, over_capacity, loops."""
    check_inputs(T_oa, RH_oa, P_oa, p, u, required=('freeze_protection',) if free_cooling else ())
    losses = {k: u * v for k, v in _losses(p).items()}
    Q_liquid, Q_air_IT = liquid_heat_split(u, p['f_liquid'])
    Q_air = Q_air_IT + sum(losses.values())
    Q_air_d = liquid_heat_split(1, p['f_liquid'])[1] + sum(_losses(p).values())   # room air heat at u = 1
    P_tcs = cdu(Q_liquid, p['T_fws_supply'], p['AT_cdu'], p['dT_tcs'], p['Pump_Pressure_TCS'], p['Pump_e_TCS'])[2]
    air = _crah(T_oa, RH_oa, P_oa, Q_air, p, Q_air_design=Q_air_d)
    # installed capacity of both loops: sized at the design IT load (u = 1), fixed when u changes
    k = p.get('oversize', 1.0)
    Q_liquid_d, Q_air_IT_d = liquid_heat_split(1, p['f_liquid'])
    Q_design_liquid = p.get('Q_design_liquid', Q_liquid_d * k)
    if 'Q_design_air' in p:
        Q_design_air = p['Q_design_air']
    else:
        air_d = air if u == 1 else _crah(T_oa, RH_oa, P_oa, Q_air_IT_d + sum(_losses(p).values()), p,
                                         Q_air_design=Q_air_d)
        Q_design_air = air_d['Q_coil'] * k
    liq = _dry_plant(T_oa, RH_oa, P_oa, p['T_fws_supply'], p['T_fws_supply'] + p['dT_fws'], Q_liquid,
                     Q_design_liquid, p, adiabatic, free_cooling, pads=pads)
    res = _dry_plant(T_oa, RH_oa, P_oa, air['T_sfw'], air['T_rfw'], air['Q_coil'], Q_design_air, p, adiabatic,
                     free_cooling, pads=pads)
    P = {'IT': u, **losses, 'fans_air': air['P_fan'], 'fans_rejection': liq['P_fan'] + res['P_fan'],
         'pumps': P_tcs + air['P_pump_hd'] + liq['P_pump'] + res['P_pump'],
         'chiller': liq['P_chiller'] + res['P_chiller']}
    water = {k: liq[k] + res[k] for k in ('evaporation', 'drift', 'blowdown')}
    water['humidification'] = air['humidification']
    return _result(P, water, liq['mode'], liq['Q_free'] + res['Q_free'], liq['Q_chiller'] + res['Q_chiller'],
                   P_IT=u, mode_air=res['mode'], over_capacity=liq['over_capacity'] or res['over_capacity'],
                   loops={'liquid': _loop_info(liq, Q_liquid, u), 'air': _loop_info(res, air['Q_coil'], u)})


def PUE_WUE_CRAC_DX(T_oa, RH_oa, P_oa, p, u=1.0):
    """CRAC units with direct expansion and air-cooled condensers: 1(a). Room side as in the CRAH rooms (_crah), supply
    air at T_up. The refrigerant evaporates in the room coil at the water temperature a CRAH coil would need (same
    effectiveness HTE); COP from cop_carnot with the fraction of Carnot of CRAC units (eta_dx, from p['NSenCOP_DX']).
    'mode' is always 'chiller'; water: humidification only."""
    check_inputs(T_oa, RH_oa, P_oa, p, u, required=('NSenCOP_DX',))
    losses = {k: u * v for k, v in _losses(p).items()}
    Q = it_heat_load(u, p['UPS_e'], p['PD_lr'], p['L_percentage'])
    Q_d = it_heat_load(1, p['UPS_e'], p['PD_lr'], p['L_percentage'])   # room heat at the design IT load
    air = _crah(T_oa, RH_oa, P_oa, Q, p, Q_air_design=Q_d)
    COP = cop_carnot(air['T_sfw'], T_oa, eta_dx(p) * (1 + p['pcop']), 0.0, p['dT_c_air'], p['lift_min_air'])
    P = {'IT': u, **losses, 'fans_air': air['P_fan'], 'fans_rejection': 0.0, 'pumps': air['P_pump_hd'],
         'chiller': air['Q_coil'] / COP}
    water = {'evaporation': 0.0, 'drift': 0.0, 'blowdown': 0.0, 'humidification': air['humidification']}
    return _result(P, water, 'chiller', 0.0, air['Q_coil'], P_IT=u)


def PUE_WUE_AE(T_oa, RH_oa, P_oa, p, adiabatic=True, chiller='water', u=1.0):
    """Airside economizer: 4(a) adiabatic=True, chiller='water'; 4(b) False, 'water'; 4(c) False, 'air'; 4(d) True,
    'air'. Each hour is either an economizer hour or a chiller hour (all or nothing, as in Lei).
    adiabatic=True: Air_side_economizer (humidifies too-dry air); an hour that needs the dehumidifying coil is a
    chiller hour. Above T_up, hot outside air first goes through wetted media (adiabatic_precooler): economizer hour if
    it leaves at or below T_up and inside the humidity window. adiabatic=False: Air_side_economizer_colo (no humidity
    treatment).
    Economizer hour: CRAH fans only (cube law from the design air flow), plus humidifier or media water (same
    parameters as the dry cooler pads). Chiller hour: the plant of 2(b) (chiller='water') or 2(e) ('air') for the whole
    hour. 'mode': 'economizer', 'economizer+humidifier', 'economizer+adiabatic', or the mode of the plant."""
    check_inputs(T_oa, RH_oa, P_oa, p, u)
    if chiller not in ('water', 'air'):
        raise ValueError("chiller must be 'water' or 'air'")
    window = (p['T_up'], p['T_lw'], p['dp_up'], p['dp_lw'], p['RH_up'], p['RH_lw'], T_oa, RH_oa, P_oa)
    HD_use, delta_d, dW_media = 0, 0.0, 0.0
    if adiabatic:
        (AE_use, HD_use, DHD_use, _, delta_d, T_sa, H_sa, _, H_cd, d_sa, _, _, _) = Air_side_economizer(
            *window, p['delta_T_air'])
        econ = AE_use == 1 and DHD_use == 0
        if not econ and T_oa >= p['T_up']:
            # direct evaporative cooling of hot outside air (constant enthalpy)
            T_out, _, W_out, dW = adiabatic_precooler(T_oa, RH_oa, P_oa, p['eps_pad'])
            T_mix = max(T_out, p['T_lw'])             # mixed with return air up to T_lw when colder
            W_max = min(HAPropsSI('W', 'T', T_mix + 273.15, 'RH', p['RH_up'] / 100, 'P', P_oa),
                        HAPropsSI('W', 'T', T_mix + 273.15, 'Tdp', p['dp_up'] + 273.15, 'P', P_oa))
            if T_out <= p['T_up'] and W_out <= W_max:
                econ, HD_use, dW_media = True, 0, dW
                T_sa, d_sa = T_mix, W_out
                H_cd = HAPropsSI('H', 'T', T_oa + 273.15, 'RH', RH_oa / 100, 'P', P_oa)   # media keep the enthalpy
                H_sa = HAPropsSI('H', 'T', T_sa + 273.15, 'W', d_sa, 'P', P_oa)
    else:
        AE_use, d_sa, T_sa, H_sa, _, H_cd = Air_side_economizer_colo(*window)
        econ = AE_use == 1

    if not econ:
        # chiller hour: the CRAH plant of 2(b) or 2(e)
        if chiller == 'water':
            r = PUE_WUE_D2C_WE_Chiller(T_oa, RH_oa, P_oa, {**p, 'f_liquid': 0.0}, u=u, economizer=False)
            mode = r['mode_air']                       # f_liquid = 0: the plant mode is in the air loop
        else:
            r = PUE_WUE_CRAH_DryCooler_AIRChiller(T_oa, RH_oa, P_oa, p, adiabatic=False, u=u, free_cooling=False)
            mode = r['mode']
        return {**{k: v for k, v in r.items() if k not in ('mode_air', 'r_CT')}, 'mode': mode}

    # economizer hour: fans, humidifier or evaporative media, nothing else
    losses = {k: u * v for k, v in _losses(p).items()}
    Q = it_heat_load(u, p['UPS_e'], p['PD_lr'], p['L_percentage'])
    Q_d = it_heat_load(1, p['UPS_e'], p['PD_lr'], p['L_percentage'])   # room heat at the design IT load
    dT_air = p['delta_T_air']
    rho_sa = 1 / HAPropsSI('Vha', 'T', T_sa + 273.15, 'W', d_sa, 'P', P_oa)
    m_sa = Q / (CP_AIR * dT_air)
    P_fan = fan_cube(fan_power(Q_d / (CP_AIR * dT_air), rho_sa, p['Fan_Pressure_CRAH'], p['Fan_e_CRAH']),
                     Q / Q_d, p.get('x_min', 0.2))
    H_sa, H_cd = H_sa / 1000, H_cd / 1000                        # J/kg -> kJ/kg dry air
    H_ra = H_sa + CP_AIR * dT_air
    m_cd = m_sa * (H_sa - H_ra) / (H_cd - H_ra)                  # outside-air share of the supply air
    m_cd_dry = m_cd / (1 + d_sa)
    hd = max(HD_use * m_cd_dry * delta_d, 0.0)                   # Lei's humidification of too-dry air, kg/s
    evaporation, drift, blowdown, _ = evaporative_water_use(m_cd_dry, dW_media, p['CoC_pad'], p['drift_pad'])
    mode = 'economizer+adiabatic' if dW_media > 0 else ('economizer+humidifier' if hd > 0 else 'economizer')
    P = {'IT': u, **losses, 'fans_air': P_fan, 'fans_rejection': 0.0,
         'pumps': pump_power(hd, p['Pump_Pressure_HD'], p['Pump_e_HD']), 'chiller': 0.0}
    water = {'evaporation': evaporation, 'drift': drift, 'blowdown': blowdown, 'humidification': hd}
    return _result(P, water, mode, Q, 0.0, P_IT=u)
