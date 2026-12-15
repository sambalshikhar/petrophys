"""
SP-based Rw calculation.

This module provides formation water resistivity calculation
from spontaneous potential (SP) log.

References
----------
Asquith, G. and Krygowski, D. (2004). *Basic Well Log Analysis*, 2nd ed. AAPG
Methods in Exploration 16.

Schlumberger (1989). *Log Interpretation Principles/Applications*.

Bateman, R.M. and Konen, C.E. (1977). The log analyst and the programmable
pocket calculator. *The Log Analyst* 18.
"""

from typing import Any, Tuple, Union

import numpy as np

from petrophys._internal.benchmark import reproducing_benchmark


def calculate_ssp(
    sp: Union[float, np.ndarray],
    sp_shale: Union[float, np.ndarray]
) -> Union[float, np.ndarray]:
    """
    Calculate static spontaneous potential (SSP).

    SSP = SP - SP_shale

    Parameters
    ----------
    sp : float or np.ndarray
        Measured SP values
    sp_shale : float or np.ndarray
        Shale baseline SP

    Returns
    -------
    float or np.ndarray
        Static SP (mV)
    """
    return sp - sp_shale


def sp_lines(sp: Union[float, np.ndarray]) -> Tuple[float, float]:
    """
    Estimate clean-sand and shale SP lines from the SP log itself.

    Parameters
    ----------
    sp : float or np.ndarray
        SP log values (mV)

    Returns
    -------
    tuple[float, float]
        Clean-line SP and shale-line SP in mV
    """
    sp_array = np.asarray(sp, dtype=float)
    valid_sp = sp_array[~np.isnan(sp_array)]
    if valid_sp.size == 0:
        raise ValueError("SP log contains no valid values")

    sp_clean = float(np.percentile(valid_sp, 5))
    sp_shale = float(np.percentile(valid_sp, 95))
    return sp_clean, sp_shale


def rw_from_ssp(
    ssp: Union[float, np.ndarray],
    rmf: float,
    temperature: Union[float, np.ndarray],
    temp_unit: str = "F"
) -> Union[float, np.ndarray]:
    """
    Calculate Rw from static spontaneous potential (SSP).

    ``temp_unit`` is "F", "C", "K" or a label such as "degC"; unknown labels
    raise ``ValueError``. The result is not limited: a value outside
    0.01-10 ohm.m shows that the SP route does not apply (the benchmark
    packages clipped it to that range). Missing (NaN) inputs give NaN.
    """
    from petrophys.model.units import UnitConverter, temperature_unit

    if temperature_unit(temp_unit, strict=True) != "F":
        temperature = UnitConverter.temperature(temperature, temp_unit, "F")

    k = 61 + 0.133 * temperature
    rw = rmf / np.power(10, -ssp / k)

    if reproducing_benchmark():
        # Apply the selected benchmark context profile's calculation rules.
        if isinstance(rw, np.ndarray):
            return np.clip(rw, 0.01, 10.0)
        return max(0.01, min(rw, 10.0))

    return rw if isinstance(rw, np.ndarray) else float(rw)


def _arps_to_75f(resistivity: Any, temperature_f: Any) -> Any:
    """A water's resistivity at 75 degF from its value at ``temperature_f`` (Arps)."""
    return resistivity * (temperature_f + 6.77) / 81.77


def rw_from_ssp_bateman_konen(
    ssp: Union[float, np.ndarray],
    rmf: Union[float, np.ndarray],
    rmf_temperature: Union[float, np.ndarray],
    formation_temperature: Union[float, np.ndarray],
    temp_unit: str = "F",
) -> Union[float, np.ndarray]:
    """
    Rw from the static SP by the chart procedure, with equivalent resistivities.

    :func:`petrophys.interpret`, :func:`rw_from_sp` and ``sp_rw_in_window``
    take Rmf and Rw themselves as the equivalent resistivities; this function
    applies the chart conversions for a caller who wants them.

    The SP responds to the activities of the two waters, not their
    resistivities: ``SSP = -K log10(Rmfe / Rwe)`` with ``K = 61 + 0.133 T``
    (T in degF) relates the *equivalent* resistivities (Schlumberger chart
    SP-1). The steps, in the form Bateman and Konen (1977) fitted to the
    charts and Asquith and Krygowski (2004) tabulate:

    1. Rmf at 75 degF, by Arps: ``Rmf75 = Rmf (T + 6.77) / 81.77``.
    2. ``Rmfe = 0.85 Rmf75`` where Rmf75 is above 0.1 ohm.m, else
       ``(146 Rmf75 - 5) / (337 Rmf75 + 77)``.
    3. ``Rwe = Rmfe / 10^(-SSP / K)`` at the formation temperature.
    4. Rw at 75 degF: ``(77 Rwe + 5) / (146 - 337 Rwe)`` where Rwe is at most
       0.12 ohm.m, else ``10^(0.69 Rwe - 0.24) - 0.58``.
    5. Rw at the formation temperature, by Arps.

    The two fits of step 4 do not meet: at Rwe = 0.12 ohm.m the first gives
    0.135 and the second 0.116 ohm.m, so an Rw near that value (a brine of
    about 45,000 to 55,000 ppm NaCl) carries that much uncertainty from the
    conversion alone.

    Parameters
    ----------
    ssp : float or np.ndarray
        Static SP, mV: the clean water sand's SP less the shale baseline
        (negative where the formation water is the saltier).
    rmf : float or np.ndarray
        Mud filtrate resistivity, ohm.m, at ``rmf_temperature``.
    rmf_temperature : float or np.ndarray
        Temperature of ``rmf``.
    formation_temperature : float or np.ndarray
        Temperature of the sand the SSP was read in.
    temp_unit : str, optional
        Unit of both temperatures: "F", "C", "K" or a label such as "degC".

    Returns
    -------
    float or np.ndarray
        Rw at the formation temperature, ohm.m; NaN where a step leaves the
        range of the fit (a filtrate below about 0.034 ohm.m at 75 degF, as
        in salt-saturated mud, or an Rwe that gives no positive Rw).

    Examples
    --------
    The inputs of the example on Schlumberger chart SP-1: an SSP of -100 mV
    at 250 degF with a filtrate of 0.33 ohm.m at that temperature.

    >>> round(float(rw_from_ssp_bateman_konen(-100.0, 0.33, 250.0, 250.0)), 3)
    0.029
    """
    from petrophys.model.units import UnitConverter, temperature_unit

    if temperature_unit(temp_unit, strict=True) != "F":
        rmf_temperature = UnitConverter.temperature(rmf_temperature, temp_unit, "F")
        formation_temperature = UnitConverter.temperature(formation_temperature, temp_unit, "F")
    ssp_arr = np.asarray(ssp, dtype=float)
    formation = np.asarray(formation_temperature, dtype=float)
    rmf_75 = np.asarray(_arps_to_75f(np.asarray(rmf, dtype=float), np.asarray(rmf_temperature, dtype=float)), dtype=float)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        rmfe = np.where(rmf_75 > 0.1, 0.85 * rmf_75, (146.0 * rmf_75 - 5.0) / (337.0 * rmf_75 + 77.0))
        rmfe = np.where(rmfe > 0, rmfe, np.nan)
        rwe = rmfe / np.power(10.0, -ssp_arr / (61.0 + 0.133 * formation))
        rw_75 = np.where(rwe > 0.12, np.power(10.0, 0.69 * rwe - 0.24) - 0.58, (77.0 * rwe + 5.0) / (146.0 - 337.0 * rwe))
        rw_75 = np.where(rw_75 > 0, rw_75, np.nan)
        rw = rw_75 * 81.77 / (formation + 6.77)
    return rw if rw.ndim else float(rw)


def rw_from_sp(
    sp: Union[float, np.ndarray],
    sp_shale: float,
    rmf: float,
    temperature: Union[float, np.ndarray],
    temp_unit: str = "F"
) -> Union[float, np.ndarray]:
    """
    Calculate Rw from SP using the SSP equation.

    SSP = -K * log10(Rmf/Rw)
    where K = 61 + 0.133*T (T in degF)

    Solving for Rw:
    Rw = Rmf / 10^(-SSP/K)

    Rmf and Rw stand directly for the equivalent resistivities Rmfe and Rwe
    of the textbook relation; no Rweq-to-Rw chart conversion is applied.
    :func:`rw_from_ssp_bateman_konen` applies those conversions.

    Parameters
    ----------
    sp : float or np.ndarray
        SP log values (mV)
    sp_shale : float
        Shale baseline SP (mV)
    rmf : float
        Mud filtrate resistivity at formation temperature
    temperature : float or np.ndarray
        Formation temperature
    temp_unit : str, optional
        Temperature unit: "F", "C", "K" or a label such as "degC"

    Returns
    -------
    float or np.ndarray
        Formation water resistivity (ohm.m)

    Notes
    -----
    This method should not be used when:
    - Formation contains significant clay
    - KCl is in the drilling mud
    - Formation water salinity is very low
    """
    ssp = calculate_ssp(sp, sp_shale)
    return rw_from_ssp(ssp, rmf, temperature, temp_unit=temp_unit)


def rw_from_rxo_rt(
    rxo: Union[float, np.ndarray],
    rt: Union[float, np.ndarray],
    rmf: float
) -> Union[float, np.ndarray]:
    """
    Calculate Rw from Rxo/Rt ratio.

    In a clean water zone: Rxo/Rt = Rmf/Rw
    Therefore: Rw = Rmf * Rt / Rxo

    Parameters
    ----------
    rxo : float or np.ndarray
        Flushed zone resistivity
    rt : float or np.ndarray
        True formation resistivity
    rmf : float
        Mud filtrate resistivity

    Returns
    -------
    float or np.ndarray
        Formation water resistivity; NaN where Rxo is zero or negative

    Notes
    -----
    This method is most accurate in clean water zones
    where Sw = Sxo = 1.0
    """
    if not reproducing_benchmark():
        # A zero or negative Rxo has no Rw. Benchmark context profiles
        # evaluate the equation without this input mask.
        rxo_arr = np.asarray(rxo, dtype=float)
        rxo_arr = np.where(rxo_arr > 0, rxo_arr, np.nan)
        rxo = rxo_arr if rxo_arr.ndim else float(rxo_arr)
        return rmf * rt / rxo
    rxo = np.where(rxo == 0, 1e-10, rxo) if isinstance(rxo, np.ndarray) else max(rxo, 1e-10)
    return rmf * rt / rxo
