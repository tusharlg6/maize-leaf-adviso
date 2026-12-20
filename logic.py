"""Small helper functions for the Maize Leaf Advisor (no Streamlit here, so they are easy to test)."""

ACRE_IN_HECTARE = 0.4047  # 1 acre = 0.4047 hectare


def num(x):
    """2.0 -> '2', 2.5 -> '2.5'."""
    return f"{x:g}"


def dose_range(lo, hi):
    """(2, 2.5) -> '2–2.5'; (1, 1) -> '1'."""
    return num(lo) if lo == hi else f"{num(lo)}–{num(hi)}"


def per_pump(lo, hi, litres=15):
    """Amount of chemical for one pump (default 15 litre knapsack sprayer)."""
    return dose_range(lo * litres, hi * litres)


def fertilizer_plan(levels, level_key, acres):
    """kg of DAP, urea and potash (MOP) for the chosen NPK level and field size in acres.

    DAP = 18% N, 46% P2O5 | Urea = 46% N | MOP (muriate of potash) = 60% K2O
    Half of the N goes at sowing (DAP + some urea), the other half about 30 days later.
    """
    lv = levels[level_key]
    ha = ACRE_IN_HECTARE * acres
    n, p, k = lv["N"] * ha, lv["P2O5"] * ha, lv["K2O"] * ha

    dap = p / 0.46
    n_from_dap = dap * 0.18
    basal_urea_n = max(0.0, 0.5 * n - n_from_dap)
    top_n = n - n_from_dap - basal_urea_n

    return {
        "n": n,
        "p2o5": p,
        "k2o": k,
        "dap": dap,
        "urea_basal": basal_urea_n / 0.46,
        "mop": k / 0.60,
        "urea_top": top_n / 0.46,
    }


def kg(x):
    return f"{x:.1f}"


# Simple rules of thumb for spraying (to be confirmed with the local KVK).
RAIN_MM = 1.0      # mm of rain in the day or more -> wait
RAIN_CHANCE = 60   # % chance of rain or more -> wait
WIND_KMH = 15      # km/h or more -> wait (spray drifts)
HOT_C = 35         # deg C or more -> spray early morning / evening only
HUMID_PCT = 80     # % or more -> disease spreads faster


def spray_check(rain_mm, rain_chance, wind_kmh, temp_c):
    """Return (level, reasons). level is 'ok', 'careful' or 'wait'."""
    reasons = []
    if (rain_mm or 0) >= RAIN_MM or (rain_chance or 0) >= RAIN_CHANCE:
        reasons.append("rain")
    if (wind_kmh or 0) >= WIND_KMH:
        reasons.append("wind")
    if reasons:
        return "wait", reasons
    if (temp_c or 0) >= HOT_C:
        return "careful", ["hot"]
    return "ok", []


# Weather that suits each disease (general ranges, not specific to Karnataka).
# Sources: Iowa State University Extension IPM table of favourable conditions;
# Frontiers in Plant Science (2024) review of maize leaf diseases.
DISEASE_WEATHER = {
    "Common_Rust": {"t": (18, 27), "h": 80},
    "Northern_Leaf_Blight": {"t": (18, 27), "h": 80},
    "Gray_Leaf_Spot": {"t": (22, 30), "h": 90},
}


def disease_weather(disease, temp, humidity, rain_mm, rain_prob, wind):
    """How well today's weather suits a disease. level is 'high', 'medium' or 'low'."""
    r = DISEASE_WEATHER[disease]
    lo, hi = r["t"]
    temp_ok = lo <= temp <= hi
    hum_ok = humidity >= r["h"]
    wet = (rain_mm or 0) >= 0.1 or (rain_prob or 0) >= 40
    windy = (wind or 0) >= WIND_KMH
    if temp_ok and hum_ok:
        level = "high"
    elif temp_ok or hum_ok or wet:
        level = "medium"
    else:
        level = "low"
    return {"level": level, "temp_ok": temp_ok, "hum_ok": hum_ok, "wet": wet, "windy": windy,
            "t_lo": lo, "t_hi": hi, "h_min": r["h"]}


# Plain-word bands for the weather tiles
def temp_band(t):
    return "cool" if t < 18 else "mod" if t < 30 else "warm" if t < 35 else "hot"


def hum_band(h):
    return "dry" if h < 60 else "normal" if h < 80 else "high" if h < 90 else "vhigh"


def rain_band(mm, prob):
    if (mm or 0) >= 1.0 or (prob or 0) >= 60:
        return "likely"
    if (mm or 0) > 0 or (prob or 0) >= 20:
        return "maybe"
    return "none"


def wind_band(w):
    return "calm" if w < 8 else "breezy" if w < 15 else "strong"


# Fertilizer timing (urea top dressing). Sources: University of Minnesota Extension
# (about 0.25 inch = 6 mm of rain moves urea into the soil; losses rise with temperature)
# and Manitoba Agriculture (hot, dry weather is not suitable for most fertilizer work).
FERT_LIGHT_RAIN_MM = 6.0
FERT_HEAVY_RAIN_MM = 15.0


def fert_check(rain_mm, temp_max):
    """Return (level, key). level: 'ok', 'careful' or 'wait'."""
    rain_mm = rain_mm or 0
    temp_max = temp_max or 0
    if rain_mm >= FERT_HEAVY_RAIN_MM:
        return "wait", "heavy_rain"
    if temp_max >= HOT_C and rain_mm < FERT_LIGHT_RAIN_MM:
        return "careful", "hot_dry"
    if rain_mm >= FERT_LIGHT_RAIN_MM:
        return "ok", "light_rain"
    return "ok", "normal"


def spray_plan(today_level, tomorrow_level):
    """Which day to spray: plan key for the app text."""
    if today_level == "ok":
        return "today"
    if today_level == "careful":
        return "today_early"
    if tomorrow_level == "ok":
        return "tomorrow"
    if tomorrow_level == "careful":
        return "tomorrow_early"
    return "recheck"


def fert_plan(today_level, tomorrow_level):
    if today_level != "wait":
        return "today"
    return "tomorrow" if tomorrow_level in ("ok", "careful") else "recheck"
