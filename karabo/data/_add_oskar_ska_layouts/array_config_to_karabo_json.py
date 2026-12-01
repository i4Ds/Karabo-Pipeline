"""Converts the SKA-Mid and SKA-Low array configs into Karabo telescope JSONs with SEFDs.

Positions, names and diameters come from ska_ost_array_config, SEFDs from
ska_ost_senscalc: per dish type and receiver band for Mid, from the AAVS2 station
lookup table for Low.
"""  # noqa: E501

import json
import os
import re
from importlib.metadata import version

import astropy.units as u
import numpy as np
import ska_ost_senscalc.mid_utilities as mid_utils
from ska_ost_array_config.array_config import LowSubArray, MidSubArray
from ska_ost_senscalc.low.sefd_lookup import SEFDTable
from ska_ost_senscalc.mid.calculator import DEFAULT_ALPHA, DEFAULT_EL, DEFAULT_PWV
from ska_ost_senscalc.mid.sefd import SEFD_antenna
from ska_ost_senscalc.mid.validation import BAND_LIMITS
from ska_ost_senscalc.utilities import DishType, TelParams

MID_SUBARRAY_TYPES = ["AA0.5", "AA1", "AA2", "AA*", "AA4"]
# Low AA2 in ska-ost-array-config 3.2.0 (68 stations) differs from the bundled
# SKA-LOW-AA2.ska-ost-array-config-2.3.1.tm (64 stations), so it is not converted
LOW_SUBARRAY_TYPES = ["AA0.5", "AA1", "AA*", "AA4"]
SENSCALC_SOURCE = f"ska-ost-senscalc {version('ska-ost-senscalc')}"

# Reference conditions for the SEFD curves, recorded in sefd_reference: the
# defaults of the senscalc Mid calculator (ska_ost_senscalc/mid/calculator.py)
ELEVATION = DEFAULT_EL
PWV_MM = DEFAULT_PWV
GALACTIC_ALPHA = DEFAULT_ALPHA
SAMPLES_PER_BAND = 5
# SKA-Mid receiver bands; Bands 3 and 4 are not part of the current SKA plans
BANDS = ["Band 1", "Band 2", "Band 5a", "Band 5b"]
# calculate_Trcv rejects SKA Band 5b above 15.3 GHz, although BAND_LIMITS allows 15.4
MAX_FREQUENCY_HZ = 15.3e9

DISH_TYPES = {
    "MID": (DishType.SKA1, "ska"),
    "MEERKAT": (DishType.MeerKAT, "meerkat"),
}

# Low SEFD: AAVS2 lookup table at zenith, median over LST; single band
LOW_BAND = "Low"

TEMP_CASA_FILE = "casa_antenna_list.txt"


def sefd_jy(freq: u.Quantity, band: str, dish_type: DishType) -> float:
    # mid_utils.Tgal needs a target direction, which a telescope description has
    # not; use the direction-independent median formula commented out in
    # ska_ost_senscalc Celestial.calculate_Tgal instead
    t_gal = 17.1 * u.K * (0.408 / freq.to_value(u.GHz)) ** GALACTIC_ALPHA
    t_sky = mid_utils.Tsky(t_gal, freq, ELEVATION, PWV_MM)
    t_sys = mid_utils.Tsys_dish(
        mid_utils.Trcv(freq, band, dish_type),
        mid_utils.Tspl(dish_type),
        t_sky,
        freq,
    )
    area = mid_utils.eta_dish(freq, dish_type) * TelParams.dish_area(dish_type)
    return float(np.squeeze(SEFD_antenna(t_sys, area).to_value(u.Jy)))


def sefd_curves(dish_type: DishType, limits_type: str) -> dict:
    curves = {}
    for band in BANDS:
        for entry in BAND_LIMITS[band]:
            if entry["type"] != limits_type:
                continue
            low, high = entry["limits"][0], min(entry["limits"][1], MAX_FREQUENCY_HZ)
            freqs_ghz = np.round(np.linspace(low, high, SAMPLES_PER_BAND) / 1e9, 6)
            curves[band] = [
                [float(round(f * 1e9)), round(sefd_jy(f * u.GHz, band, dish_type), 1)]
                for f in freqs_ghz
            ]
    return curves


def low_sefd_curve() -> dict:
    table = SEFDTable()
    # Indexed as (lst, azimuth, zenith angle, frequency, polarisation); the zenith
    # entry is at azimuth 0 and zenith angle 0, as in SEFDTable._select_data
    assert table.za[0] == 0 and table.az[0] == 0
    assert list(table.pol) == [b"X", b"Y"]
    zenith = table.sefd[:, 0, 0, :, :]
    # Per polarisation, consistent with Mid: senscalc's Stokes I SEFD,
    # 0.5 * sqrt(X^2 + Y^2), times sqrt(2)
    per_pol = np.sqrt((zenith[..., 0] ** 2 + zenith[..., 1] ** 2) / 2)
    median = np.median(per_pol, axis=0)
    return {
        LOW_BAND: [
            [float(round(f_mhz * 1e6)), round(float(sefd), 1)]
            for f_mhz, sefd in zip(table.freqs, median)
        ]
    }


def convert(
    name: str,
    array: MidSubArray | LowSubArray,
    element_layout: str,
    curves: dict,
    sefd_reference: dict,
) -> None:
    output_file = f"{name}.ska-ost-array-config-{version('ska-ost-array-config')}.json"

    vp_types = dict(zip(array.array_config.names.data, array.array_config.vp_type.data))
    array.generate_casa_antenna_list(TEMP_CASA_FILE)

    long = None
    lat = None
    coordsys = None
    stations = []
    with open(TEMP_CASA_FILE, "r") as f:
        for line in f:
            line = line.rstrip()
            if line.startswith("# COFA="):
                long, lat = [float(s) for s in line.replace("# COFA=", "").split(",")]
            elif line.startswith("# coordsys="):
                coordsys = line.replace("# coordsys=", "")
            elif not line.startswith("#") and not line == "":
                x, y, z, diameter, station_name = line.split("\t")[:5]
                stations.append(
                    (float(x), float(y), float(z), float(diameter), station_name)
                )
    os.remove(TEMP_CASA_FILE)
    assert long is not None
    assert lat is not None
    assert coordsys == "LOC"
    assert len(stations) > 0
    print(f"{name}: parsed {len(stations)} stations")

    used_vp_types = [vp for vp in curves if vp in vp_types.values()]
    telescope = {
        "format": "karabo-telescope",
        "version": 1,
        "name": name,
        "centre": {"longitude_deg": long, "latitude_deg": lat, "altitude_m": 0.0},
        "sefd_reference": sefd_reference,
        "element_layouts": {element_layout: [[0.0, 0.0, 0.0]]},
        "sefd_curves": {vp: curves[vp] for vp in used_vp_types},
        "stations": [
            {
                "name": station_name,
                "position_m": [x, y, z],
                "elements": element_layout,
                "dish_diameter_m": diameter,
                "sefd": vp_types[station_name],
            }
            for x, y, z, diameter, station_name in stations
        ],
    }

    text = json.dumps(telescope, indent=2)
    text = re.sub(
        r"\[\s+([-+0-9.eE,\s]+?)\s+\]",
        lambda m: "[" + re.sub(r",\s+", ", ", m.group(1)) + "]",
        text,
    )
    with open(output_file, "w") as f:
        f.write(text + "\n")
    print(f"Wrote {output_file}")


mid_curves = {
    vp_type: sefd_curves(dish_type, limits_type)
    for vp_type, (dish_type, limits_type) in DISH_TYPES.items()
}
mid_sefd_reference = {
    "source": SENSCALC_SOURCE,
    "convention": "per dish and per polarisation; excludes system "
    "efficiency and atmospheric attenuation",
    "elevation_deg": ELEVATION.to_value(u.deg),
    "pwv_mm": PWV_MM,
    "galactic_temperature": f"17.1 K (0.408 GHz / f)^{GALACTIC_ALPHA}",
}
for subarray_type in MID_SUBARRAY_TYPES:
    convert(
        f"SKA-MID-{subarray_type.replace('*', 'star')}",
        MidSubArray(subarray_type=subarray_type),
        "dish",
        mid_curves,
        mid_sefd_reference,
    )

low_curves = {"LOW": low_sefd_curve()}
low_sefd_reference = {
    "source": f"{SENSCALC_SOURCE}, ska_station_sensitivity_AAVS2.h5",
    "convention": "per station and per polarisation, sqrt((X^2 + Y^2) / 2), "
    "i.e. sqrt(2) times the senscalc Stokes I SEFD",
    "elevation_deg": 90.0,
    "lst": "median over the lookup table LSTs",
}
for subarray_type in LOW_SUBARRAY_TYPES:
    array = LowSubArray(subarray_type=subarray_type)
    assert np.all(array.array_config.offset.data == 0.0)
    convert(
        f"SKA-LOW-{subarray_type.replace('*', 'star')}",
        array,
        "station",
        low_curves,
        low_sefd_reference,
    )
