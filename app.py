import io
import json
import re

import numpy as np
import requests
import streamlit as st
from PIL import Image
import tensorflow as tf
from tensorflow import keras

import logic

st.set_page_config(page_title="Maize Leaf Advisor", page_icon="🌽", layout="wide")

st.markdown(
    """
    <style>
    .stApp {background: linear-gradient(180deg, #f1f8e9 0%, #fffde7 55%, #e3f2fd 100%);}
    .block-container {padding-top: 1.2rem; max-width: 1500px;}
    .stApp label, .stApp p, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
    .stApp [data-testid="stCaptionContainer"] {color: #1f2d17;}

    /* header */
    .hero {background: linear-gradient(120deg, #1b5e20 0%, #43a047 55%, #f9a825 130%);
           padding: 28px 36px; border-radius: 20px; box-shadow: 0 8px 22px rgba(27,94,32,.28);
           position: relative; overflow: hidden;}
    .hero:after {content: "🌽🌿🌽🌿"; position: absolute; right: 24px; top: 10px; font-size: 2.6rem;
                 letter-spacing: 10px; opacity: .22;}
    .hero h1, .hero p, .hero span {color: #ffffff !important;}
    .hero h1 {margin: 0; font-size: 2.5rem; font-weight: 800;}
    .hero p {margin: 6px 0 12px 0; font-size: 1.08rem; color: #f1f8e9 !important;}
    .pill {display: inline-block; background: rgba(255,255,255,.22); border: 1px solid rgba(255,255,255,.5);
           padding: 4px 14px; border-radius: 999px; margin: 0 8px 4px 0; font-size: .9rem; font-weight: 600;}

    /* section titles */
    .sec {margin: 6px 0 10px 0; padding-left: 12px; border-left: 6px solid #f9a825;
          font-size: 1.25rem; font-weight: 700; color: #1b5e20 !important;}

    /* weather tiles */
    .wgrid {display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 14px; margin-bottom: 8px;}
    .wtile {border-radius: 16px; padding: 14px 18px; color: #fff !important; box-shadow: 0 4px 12px rgba(0,0,0,.15);}
    .wtile div {color: #fff !important;}
    .wic {font-size: 1.7rem;} .wval {font-size: 1.9rem; font-weight: 800; line-height: 1.1;} .wlab {font-size: .95rem; opacity: .95;}
    .wsub {font-size: .85rem; opacity: .95; margin-top: 4px;}
    .t1 {background: linear-gradient(135deg, #ff7043, #f9a825);}
    .t2 {background: linear-gradient(135deg, #29b6f6, #0277bd);}
    .t3 {background: linear-gradient(135deg, #7e57c2, #3949ab);}
    .t4 {background: linear-gradient(135deg, #26a69a, #00796b);}

    /* cards and result */
    .card {border: 1px solid #c5e1a5; background: #ffffff; color: #1b2a10; padding: 16px 20px;
           border-radius: 16px; margin-bottom: 14px; box-shadow: 0 3px 10px rgba(104,159,56,.15);}
    .card h4 {margin: 0 0 8px 0; color: #2e7d32 !important;}
    .card li, .card p {color: #1b2a10 !important;}
    .res-ok  {background: linear-gradient(120deg, #2e7d32, #66bb6a); padding: 18px 24px; border-radius: 18px;
              margin-bottom: 12px; box-shadow: 0 6px 16px rgba(46,125,50,.3);}
    .res-bad {background: linear-gradient(120deg, #d84315, #ff9800); padding: 18px 24px; border-radius: 18px;
              margin-bottom: 12px; box-shadow: 0 6px 16px rgba(216,67,21,.3);}
    .res-ok h2, .res-bad h2, .res-ok p, .res-bad p {color: #ffffff !important;}
    .res-ok h2, .res-bad h2 {margin: 0; font-size: 1.9rem; font-weight: 800;}
    .res-ok p, .res-bad p {margin: 4px 0 0 0; font-size: 1.05rem;}

    .vd {border-radius: 18px; padding: 16px 22px; margin-bottom: 12px; box-shadow: 0 5px 14px rgba(0,0,0,.15);}
    .vd h3, .vd p, .vd li {color: #ffffff !important; margin: 0;}
    .vd h3 {font-size: 1.4rem; font-weight: 800;}
    .vd .big {font-size: 1.2rem; font-weight: 700; margin-top: 4px;}
    .vd ul {margin: 6px 0 0 0; padding-left: 20px;}
    .dw-high {background: #ffebee; border-left: 8px solid #c62828;}
    .dw-medium {background: #fff8e1; border-left: 8px solid #f9a825;}
    .dw-low {background: #e8f5e9; border-left: 8px solid #2e7d32;}
    .dw {border-radius: 12px; padding: 12px 18px; margin: 6px 0 10px 0;}
    .dw p {color: #1b2a10 !important; margin: 0; font-weight: 600;}
    .vd-ok   {background: linear-gradient(120deg, #2e7d32, #66bb6a);}
    .vd-care {background: linear-gradient(120deg, #ef6c00, #fbc02d);}
    .vd-wait {background: linear-gradient(120deg, #b71c1c, #e53935);}

    /* tabs, button, uploader */
    .stTabs [data-baseweb="tab-list"] {gap: 8px;}
    .stTabs [data-baseweb="tab"] {background: #e8f5e9; border-radius: 12px 12px 0 0; padding: 8px 20px;}
    .stTabs [aria-selected="true"] {background: #2e7d32;}
    .stTabs [aria-selected="true"] p {color: #ffffff !important; font-weight: 700;}
    .stButton > button {background: linear-gradient(90deg, #f9a825, #ef6c00); border: none; border-radius: 999px;
                        padding: .5rem 1.6rem; box-shadow: 0 4px 10px rgba(239,108,0,.35);}
    .stButton > button p {color: #ffffff !important; font-weight: 700;}
    [data-testid="stFileUploaderDropzone"] {background: #fffde7; border: 2px dashed #7cb342; border-radius: 16px;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return keras.models.load_model("maize_model.keras", compile=False)


@st.cache_data
def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(ttl=600)
def get_weather(lat, lon):
    r = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
        },
        timeout=10,
    )
    r.raise_for_status()
    return r.json()["current"]


@st.cache_data(ttl=600)
def get_forecast(lat, lon):
    """Today and tomorrow: rain, rain chance, max temperature, max wind."""
    r = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "daily": "precipitation_sum,precipitation_probability_max,temperature_2m_max,temperature_2m_min,wind_speed_10m_max",
            "forecast_days": 2,
            "timezone": "auto",
        },
        timeout=10,
    )
    r.raise_for_status()
    return r.json()["daily"]


@st.cache_data(show_spinner=False)
def make_audio(text, lang):
    """Turn text into an MP3 with Google text-to-speech (needs internet)."""
    from gtts import gTTS

    buf = io.BytesIO()
    if lang == "kn":
        gTTS(text=text, lang="kn").write_to_fp(buf)
    else:
        gTTS(text=text, lang="en", tld="co.in").write_to_fp(buf)
    return buf.getvalue()


model = load_model()
class_names = load_json("class_names.json")
advice = load_json("advice.json")
treat = load_json("treatment.json")

# All 31 districts of Karnataka: English name -> (Kannada name, latitude, longitude of the district town)
DISTRICTS = {
    "Bagalkote": ("ಬಾಗಲಕೋಟೆ", 16.1817, 75.6958),
    "Ballari": ("ಬಳ್ಳಾರಿ", 15.1394, 76.9214),
    "Belagavi": ("ಬೆಳಗಾವಿ", 15.8497, 74.4977),
    "Bengaluru Rural": ("ಬೆಂಗಳೂರು ಗ್ರಾಮಾಂತರ", 13.2957, 77.5377),
    "Bengaluru South (Ramanagara)": ("ಬೆಂಗಳೂರು ದಕ್ಷಿಣ (ರಾಮನಗರ)", 12.7159, 77.2814),
    "Bengaluru Urban": ("ಬೆಂಗಳೂರು ನಗರ", 12.9716, 77.5946),
    "Bidar": ("ಬೀದರ್", 17.9104, 77.5199),
    "Chamarajanagar": ("ಚಾಮರಾಜನಗರ", 11.9261, 76.9400),
    "Chikkaballapura": ("ಚಿಕ್ಕಬಳ್ಳಾಪುರ", 13.4355, 77.7315),
    "Chikkamagaluru": ("ಚಿಕ್ಕಮಗಳೂರು", 13.3161, 75.7720),
    "Chitradurga": ("ಚಿತ್ರದುರ್ಗ", 14.2251, 76.3980),
    "Dakshina Kannada": ("ದಕ್ಷಿಣ ಕನ್ನಡ", 12.9141, 74.8560),
    "Davanagere": ("ದಾವಣಗೆರೆ", 14.4644, 75.9218),
    "Dharwad": ("ಧಾರವಾಡ", 15.4589, 75.0078),
    "Gadag": ("ಗದಗ", 15.4166, 75.6270),
    "Hassan": ("ಹಾಸನ", 13.0068, 76.1004),
    "Haveri": ("ಹಾವೇರಿ", 14.7951, 75.4047),
    "Kalaburagi": ("ಕಲಬುರಗಿ", 17.3297, 76.8343),
    "Kodagu": ("ಕೊಡಗು", 12.4244, 75.7382),
    "Kolar": ("ಕೋಲಾರ", 13.1357, 78.1294),
    "Koppal": ("ಕೊಪ್ಪಳ", 15.3459, 76.1548),
    "Mandya": ("ಮಂಡ್ಯ", 12.5218, 76.8951),
    "Mysuru": ("ಮೈಸೂರು", 12.2958, 76.6394),
    "Raichur": ("ರಾಯಚೂರು", 16.2076, 77.3463),
    "Shivamogga": ("ಶಿವಮೊಗ್ಗ", 13.9299, 75.5681),
    "Tumakuru": ("ತುಮಕೂರು", 13.3379, 77.1173),
    "Udupi": ("ಉಡುಪಿ", 13.3409, 74.7421),
    "Uttara Kannada": ("ಉತ್ತರ ಕನ್ನಡ", 14.8137, 74.1290),
    "Vijayanagara": ("ವಿಜಯನಗರ", 15.2689, 76.3909),
    "Vijayapura": ("ವಿಜಯಪುರ", 16.8302, 75.7100),
    "Yadgir": ("ಯಾದಗಿರಿ", 16.7700, 77.1380),
}

TEXT = {
    "en": {
        "title": "Maize Leaf Advisor",
        "badges": ["🔍 Disease check", "💧 Spray and fertilizer", "🔊 Kannada audio", "⛅ Live weather"],
        "weather_title": "Weather today",
        "subtitle": "Upload a photo of a maize leaf. Get the disease, what to spray, how much fertilizer to give, and today's weather.",
        "lang": "Language / ಭಾಷೆ",
        "district": "Your district",
        "acres": "Field size (in acres)",
        "acres_caption": "Type how big your field is, for example 2.5. We work out the fertilizer for that area.",
        "level": "How much fertilizer",
        "level_caption": "Choose 'Normal' unless your KVK advises more. The numbers are kg of nitrogen : phosphorus : potash per hectare.",
        "level_standard": "Normal – recommended (100:50:25)",
        "level_higher": "Higher – good soil and irrigation (150:75:37.5)",
        "howto_title": "How to use",
        "howto": [
            "Pick your district and type your field size.",
            "Upload a close photo of one maize leaf.",
            "Read the result, then open the spray, fertilizer and safety tabs.",
            "Press Listen to hear the advice.",
        ],
        "upload": "Upload a photo of a maize leaf",
        "tips_title": "For a good result",
        "tips": [
            "Take a close, clear photo of one leaf.",
            "Use daylight. Avoid shadows and blur.",
            "Fill most of the photo with the leaf.",
            "If unsure, take photos of 2 or 3 different leaves.",
        ],
        "start": "Upload a photo on the left to begin.",
        "result": "Result",
        "confidence": "Confidence",
        "unsure": "Not sure. Please upload a clearer, closer photo of a single leaf.",
        "maybe": "It could also be:",
        "tab_diag": "Diagnosis",
        "tab_spray": "What to spray",
        "tab_fert": "Fertilizer",
        "tab_safety": "Safety",
        "symptoms": "Symptoms",
        "precautions": "What to do",
        "weather": "Today's weather in",
        "temp": "Temperature",
        "humidity": "Humidity",
        "rain": "Rain",
        "wind": "Wind",
        "spray_title": "Good time to spray?",
        "verdict_ok": "Yes. The weather is fine for spraying.",
        "verdict_careful": "Spray only in the early morning or evening.",
        "verdict_wait": "Wait. Do not spray today.",
        "tv_ok": "Good for spraying.",
        "tv_careful": "Spray in the early morning or evening.",
        "tv_wait": "Not good for spraying.",
        "reason_rain": "Rain is falling or expected. It will wash the chemical off.",
        "reason_wind": "The wind is strong. The spray will drift away.",
        "reason_hot": "It is very hot today. The spray dries too fast and can burn the leaves.",
        "risk_title": "Disease risk from weather",
        "risk_high": "High. Humidity is 80% or more, so disease spreads faster. Check your field often.",
        "risk_normal": "Normal. Keep checking your leaves every few days.",
        "tomorrow_line": "Tomorrow: up to {tmax}°C, rain chance {prob}%, wind up to {wind} km/h. {verdict}",
        "rule_note": "These are simple rules of thumb. Check with your KVK.",
        "w_temp_cool": "Cool", "w_temp_mod": "Moderate", "w_temp_warm": "Warm", "w_temp_hot": "Hot",
        "w_hum_dry": "Dry air", "w_hum_normal": "Normal", "w_hum_high": "High", "w_hum_vhigh": "Very high",
        "w_rain_none": "No rain expected", "w_rain_maybe": "Rain possible", "w_rain_likely": "Rain likely",
        "w_wind_calm": "Calm", "w_wind_breezy": "Breezy", "w_wind_strong": "Strong wind",
        "w_today_range": "Today {tmin}° to {tmax}°C",
        "w_rain_detail": "Chance {prob}%, about {mm} mm today",
        "w_wind_max": "Up to {w} km/h today",
        "tab_wx": "Weather and disease",
        "risk_badge": "Weather risk for this disease",
        "lvl_high": "High", "lvl_medium": "Medium", "lvl_low": "Low",
        "adv_high": "High risk. Today's weather suits {name}. It can spread fast.",
        "adv_medium": "Medium risk. Today's weather partly suits {name}.",
        "adv_low": "Lower risk. Today's weather does not suit {name} well, so it may spread slowly.",
        "do_high": "What to do: spray as shown in the Spray tab when the spray card says it is OK, and check the whole field every 2 to 3 days.",
        "do_medium": "What to do: follow the Spray tab and check the field every 3 to 4 days.",
        "do_low": "What to do: follow the Spray tab and keep checking the field every week.",
        "factors_title": "How today's weather matches this disease",
        "f_temp_yes": "⚠️ Average temperature today {t}°C is in the range this disease likes ({lo} to {hi}°C).",
        "f_temp_no": "✔️ Average temperature today {t}°C is outside the range this disease likes ({lo} to {hi}°C).",
        "f_hum_yes": "⚠️ Humidity {h}% is high enough for this disease (it needs {min}% or more).",
        "f_hum_no": "✔️ Humidity {h}% is lower than this disease likes (it needs {min}% or more).",
        "f_rain_yes": "⚠️ Rain, or a chance of rain, keeps the leaves wet. This helps the disease.",
        "f_rain_no": "✔️ No rain expected, so the leaves dry faster.",
        "f_wind_yes": "⚠️ Wind of {w} km/h can carry spores to nearby plants and fields.",
        "f_wind_no": "✔️ The wind is light, so spores spread less.",
        "watch_title": "Disease watch",
        "watch_none": "Today's weather does not strongly favour any of the three diseases. Keep checking your leaves every few days.",
        "watch_some": "Today's weather favours: {names}. Check your leaves every 2 to 3 days.",
        "wx_spray_title": "How today's weather helps your spraying",
        "sp_rain_bad": "🚫 Rain is expected. Do not spray. Rain washes the chemical off before it works. Wait for a dry day.",
        "sp_rain_ok": "✔️ No rain expected. The spray has time to dry on the leaves.",
        "sp_wind_bad": "🚫 The wind is strong ({w} km/h). The spray drifts away and you may breathe it in. Wait for calm weather.",
        "sp_wind_ok": "✔️ The wind is light ({w} km/h). Good for an even spray.",
        "sp_temp_bad": "🕗 It is hot ({t}°C). Spray in the early morning or evening, not at midday. Why: in the heat the spray dries on the leaf very fast, so less chemical gets in and it works less. A hot leaf can also get burn spots from the chemical, and plants already stressed by heat are damaged more easily.",
        "sp_temp_ok": "✔️ The temperature is fine for spraying ({t}°C).",
        "sp_hum_bad": "⚠️ Humidity is high ({h}%). Leaves stay wet and the disease spreads faster, so do not delay the spray once the weather allows.",
        "sp_hum_ok": "✔️ Humidity is {h}%. Leaves dry quickly after spraying.",
        "plan_today": "Plan: spray today.",
        "plan_today_early": "Plan: spray today, but only in the early morning or evening.",
        "plan_tomorrow": "Plan: do not spray today. Tomorrow's weather is fine, so spray tomorrow morning.",
        "plan_tomorrow_early": "Plan: do not spray today. Spray tomorrow, in the early morning or evening.",
        "plan_recheck": "Plan: do not spray today. Tomorrow's weather is not good either, so check again tomorrow.",
        "wx_fert_title": "How today's weather helps your fertilizer",
        "fw_heavy_rain": "🚫 Heavy rain is expected ({mm} mm). It can wash urea and potash out of the field. Wait until the rain stops and the soil is moist, not flooded.",
        "fw_hot_dry": "🕗 It is hot and dry ({t}°C). A lot of urea nitrogen can be lost as gas. Apply in the evening, then irrigate or cover it with soil.",
        "fw_light_rain": "✔️ Some rain is expected ({mm} mm). About 6 mm of rain helps carry urea into the soil, so less nitrogen is lost.",
        "fw_normal": "✔️ The weather is fine. Put the fertilizer on moist soil and cover it with soil or irrigate lightly.",
        "fplan_today": "Plan: apply the fertilizer today.",
        "fplan_tomorrow": "Plan: do not apply today. Tomorrow's weather is better, so apply tomorrow.",
        "fplan_recheck": "Plan: do not apply today. Check the weather again tomorrow.",
        "fert_wx_source": "Fertilizer weather rules: University of Minnesota Extension (about 6 mm of rain moves urea into the soil; losses rise with temperature) and Manitoba Agriculture (hot, dry weather is not suitable for most fertilizer work). The spraying rules are general good practice, so always follow the product label.",
        "adv_source": "Weather ranges: Iowa State University Extension IPM table and a 2024 review of maize diseases (Frontiers in Plant Science). These are general ranges, not specific to Karnataka.",
        "no_weather": "Weather not available. Check your internet connection.",
        "humid_note": "Humidity is high, so disease can spread faster.",
        "rain_note": "Rain today: delay spraying until the leaves are dry.",
        "healthy_humid": "Humidity is high, so disease is more likely. Keep checking the field.",
        "col_chem": "Chemical",
        "col_litre": "Per 1 litre of water",
        "col_pump": "Per 15 litre pump",
        "col_when": "When",
        "per_litre": "per litre of water",
        "fert_for": "Fertilizer for",
        "acre_word": "acre(s)",
        "fert_total": "Total nutrients needed",
        "col_when_fert": "When",
        "col_fert": "Fertilizer",
        "col_amount": "Amount (kg)",
        "when_sowing": "At sowing",
        "when_30": "About 30 days after sowing",
        "dap": "DAP (18:46:0)",
        "urea": "Urea",
        "mop": "Potash (MOP)",
        "fert_help": "Amounts are worked out from the nutrient level above, using DAP (46% P2O5), urea (46% N) and potash/MOP (60% K2O).",
        "listen": "🔊 Listen to the advice",
        "audio_fail": "Could not make the audio. Check your internet connection and try again.",
        "sources": "Sources",
        "safety_title": "Stay safe when spraying",
        "sp_intro": "Spray advice.",
        "sp_line": "{name}. {dose} {unit} per litre of water. {when}",
        "fert_intro": "Fertilizer for one acre.",
        "fert_sow": "At sowing: DAP {dap} kilogram, urea {urea} kilogram, potash {mop} kilogram.",
        "fert_top": "After 30 days: urea {urea} kilogram.",
        "unit_g": "gram",
        "unit_ml": "ml",
        "unit_g_short": "g",
        "unit_ml_short": "ml",
    },
    "kn": {
        "title": "ಮೆಕ್ಕೆಜೋಳ ಎಲೆ ಸಲಹೆಗಾರ",
        "badges": ["🔍 ರೋಗ ಪತ್ತೆ", "💧 ಸಿಂಪಡಣೆ ಮತ್ತು ಗೊಬ್ಬರ", "🔊 ಕನ್ನಡ ಆಡಿಯೋ", "⛅ ಇಂದಿನ ಹವಾಮಾನ"],
        "weather_title": "ಇಂದಿನ ಹವಾಮಾನ",
        "subtitle": "ಮೆಕ್ಕೆಜೋಳದ ಎಲೆಯ ಫೋಟೋ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ. ರೋಗ, ಯಾವ ಔಷಧ ಸಿಂಪಡಿಸಬೇಕು, ಎಷ್ಟು ಗೊಬ್ಬರ ಕೊಡಬೇಕು ಮತ್ತು ಇಂದಿನ ಹವಾಮಾನ ತಿಳಿಯಿರಿ.",
        "lang": "Language / ಭಾಷೆ",
        "district": "ನಿಮ್ಮ ಜಿಲ್ಲೆ",
        "acres": "ಹೊಲದ ಗಾತ್ರ (ಎಕರೆಗಳಲ್ಲಿ)",
        "acres_caption": "ನಿಮ್ಮ ಹೊಲ ಎಷ್ಟು ಎಕರೆ ಇದೆ ಎಂದು ಬರೆಯಿರಿ, ಉದಾಹರಣೆಗೆ 2.5. ಅಷ್ಟು ಹೊಲಕ್ಕೆ ಬೇಕಾದ ಗೊಬ್ಬರವನ್ನು ನಾವು ಲೆಕ್ಕ ಮಾಡುತ್ತೇವೆ.",
        "level": "ಎಷ್ಟು ಗೊಬ್ಬರ",
        "level_caption": "ನಿಮ್ಮ ಕೃಷಿ ವಿಜ್ಞಾನ ಕೇಂದ್ರ (KVK) ಹೆಚ್ಚು ಹೇಳದ ಹೊರತು 'ಸಾಮಾನ್ಯ' ಆರಿಸಿ. ಸಂಖ್ಯೆಗಳು ಒಂದು ಹೆಕ್ಟೇರ್‌ಗೆ ಸಾರಜನಕ : ರಂಜಕ : ಪೊಟ್ಯಾಶ್ ಕೆ.ಜಿ.",
        "level_standard": "ಸಾಮಾನ್ಯ – ಶಿಫಾರಸು (100:50:25)",
        "level_higher": "ಹೆಚ್ಚು – ಒಳ್ಳೆಯ ಮಣ್ಣು ಮತ್ತು ನೀರಾವರಿ (150:75:37.5)",
        "howto_title": "ಹೇಗೆ ಬಳಸುವುದು",
        "howto": [
            "ನಿಮ್ಮ ಜಿಲ್ಲೆ ಆರಿಸಿ ಮತ್ತು ಹೊಲದ ಗಾತ್ರ ಬರೆಯಿರಿ.",
            "ಒಂದು ಮೆಕ್ಕೆಜೋಳದ ಎಲೆಯ ಹತ್ತಿರದ ಫೋಟೋ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ.",
            "ಫಲಿತಾಂಶ ಓದಿ, ನಂತರ ಸಿಂಪಡಣೆ, ಗೊಬ್ಬರ ಮತ್ತು ಸುರಕ್ಷತೆ ಟ್ಯಾಬ್‌ಗಳನ್ನು ನೋಡಿ.",
            "ಸಲಹೆ ಕೇಳಲು 'ಆಲಿಸಿ' ಒತ್ತಿ.",
        ],
        "upload": "ಮೆಕ್ಕೆಜೋಳದ ಎಲೆಯ ಫೋಟೋ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ",
        "tips_title": "ಉತ್ತಮ ಫಲಿತಾಂಶಕ್ಕಾಗಿ",
        "tips": [
            "ಒಂದು ಎಲೆಯ ಹತ್ತಿರದ, ಸ್ಪಷ್ಟ ಫೋಟೋ ತೆಗೆಯಿರಿ.",
            "ಹಗಲು ಬೆಳಕಿನಲ್ಲಿ ತೆಗೆಯಿರಿ. ನೆರಳು ಮತ್ತು ಮಸುಕು ಬೇಡ.",
            "ಫೋಟೋದ ಹೆಚ್ಚಿನ ಭಾಗವನ್ನು ಎಲೆ ಆವರಿಸಲಿ.",
            "ಖಚಿತವಿಲ್ಲದಿದ್ದರೆ 2 ಅಥವಾ 3 ಬೇರೆ ಬೇರೆ ಎಲೆಗಳ ಫೋಟೋ ತೆಗೆಯಿರಿ.",
        ],
        "start": "ಪ್ರಾರಂಭಿಸಲು ಎಡಭಾಗದಲ್ಲಿ ಫೋಟೋ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ.",
        "result": "ಫಲಿತಾಂಶ",
        "confidence": "ವಿಶ್ವಾಸಾರ್ಹತೆ",
        "unsure": "ಖಚಿತವಿಲ್ಲ. ದಯವಿಟ್ಟು ಒಂದು ಎಲೆಯ ಹತ್ತಿರದ, ಸ್ಪಷ್ಟ ಫೋಟೋ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ.",
        "maybe": "ಇದೂ ಆಗಿರಬಹುದು:",
        "tab_diag": "ರೋಗ ಪತ್ತೆ",
        "tab_spray": "ಏನು ಸಿಂಪಡಿಸಬೇಕು",
        "tab_fert": "ಗೊಬ್ಬರ",
        "tab_safety": "ಸುರಕ್ಷತೆ",
        "symptoms": "ಲಕ್ಷಣಗಳು",
        "precautions": "ಏನು ಮಾಡಬೇಕು",
        "weather": "ಇಂದಿನ ಹವಾಮಾನ:",
        "temp": "ತಾಪಮಾನ",
        "humidity": "ತೇವಾಂಶ",
        "rain": "ಮಳೆ",
        "wind": "ಗಾಳಿ",
        "spray_title": "ಈಗ ಸಿಂಪಡಿಸಲು ಒಳ್ಳೆಯ ಸಮಯವೇ?",
        "verdict_ok": "ಹೌದು. ಸಿಂಪಡಿಸಲು ಹವಾಮಾನ ಚೆನ್ನಾಗಿದೆ.",
        "verdict_careful": "ಬೆಳಿಗ್ಗೆ ಬೇಗ ಅಥವಾ ಸಂಜೆ ಮಾತ್ರ ಸಿಂಪಡಿಸಿ.",
        "verdict_wait": "ಕಾಯಿರಿ. ಇಂದು ಸಿಂಪಡಿಸಬೇಡಿ.",
        "tv_ok": "ಸಿಂಪಡಿಸಲು ಒಳ್ಳೆಯದು.",
        "tv_careful": "ಬೆಳಿಗ್ಗೆ ಬೇಗ ಅಥವಾ ಸಂಜೆ ಸಿಂಪಡಿಸಿ.",
        "tv_wait": "ಸಿಂಪಡಿಸಲು ಸೂಕ್ತವಲ್ಲ.",
        "reason_rain": "ಮಳೆ ಬರುತ್ತಿದೆ ಅಥವಾ ಬರುವ ಸಾಧ್ಯತೆ ಇದೆ. ಔಷಧ ತೊಳೆದುಹೋಗುತ್ತದೆ.",
        "reason_wind": "ಗಾಳಿ ಜೋರಾಗಿದೆ. ಸಿಂಪಡಣೆ ಗಾಳಿಯಲ್ಲಿ ಹಾರಿಹೋಗುತ್ತದೆ.",
        "reason_hot": "ಇಂದು ತುಂಬಾ ಬಿಸಿಲು ಇದೆ. ಸಿಂಪಡಣೆ ಬೇಗ ಒಣಗುತ್ತದೆ ಮತ್ತು ಎಲೆಗಳನ್ನು ಸುಡಬಹುದು.",
        "risk_title": "ಹವಾಮಾನದಿಂದ ರೋಗದ ಅಪಾಯ",
        "risk_high": "ಹೆಚ್ಚು. ತೇವಾಂಶ 80% ಅಥವಾ ಹೆಚ್ಚು ಇರುವುದರಿಂದ ರೋಗ ವೇಗವಾಗಿ ಹರಡುತ್ತದೆ. ಹೊಲವನ್ನು ಆಗಾಗ ಗಮನಿಸಿ.",
        "risk_normal": "ಸಾಮಾನ್ಯ. ಕೆಲವು ದಿನಗಳಿಗೊಮ್ಮೆ ಎಲೆಗಳನ್ನು ಪರೀಕ್ಷಿಸುತ್ತಿರಿ.",
        "tomorrow_line": "ನಾಳೆ: ಗರಿಷ್ಠ {tmax}°C, ಮಳೆ ಸಾಧ್ಯತೆ {prob}%, ಗಾಳಿ {wind} ಕಿ.ಮೀ/ಗಂ. {verdict}",
        "rule_note": "ಇವು ಸರಳ ಅಂದಾಜು ನಿಯಮಗಳು. ನಿಮ್ಮ ಕೃಷಿ ವಿಜ್ಞಾನ ಕೇಂದ್ರವನ್ನು (KVK) ಕೇಳಿ.",
        "w_temp_cool": "ತಂಪು", "w_temp_mod": "ಸಾಧಾರಣ", "w_temp_warm": "ಬೆಚ್ಚಗೆ", "w_temp_hot": "ತುಂಬಾ ಬಿಸಿ",
        "w_hum_dry": "ಒಣ ಗಾಳಿ", "w_hum_normal": "ಸಾಮಾನ್ಯ", "w_hum_high": "ಹೆಚ್ಚು", "w_hum_vhigh": "ತುಂಬಾ ಹೆಚ್ಚು",
        "w_rain_none": "ಮಳೆ ಇಲ್ಲ", "w_rain_maybe": "ಮಳೆ ಬರಬಹುದು", "w_rain_likely": "ಮಳೆ ಸಾಧ್ಯತೆ ಹೆಚ್ಚು",
        "w_wind_calm": "ಶಾಂತ", "w_wind_breezy": "ಸ್ವಲ್ಪ ಗಾಳಿ", "w_wind_strong": "ಜೋರು ಗಾಳಿ",
        "w_today_range": "ಇಂದು {tmin}° ರಿಂದ {tmax}°C",
        "w_rain_detail": "ಸಾಧ್ಯತೆ {prob}%, ಇಂದು ಸುಮಾರು {mm} ಮಿ.ಮೀ.",
        "w_wind_max": "ಇಂದು ಗರಿಷ್ಠ {w} ಕಿ.ಮೀ/ಗಂ",
        "tab_wx": "ಹವಾಮಾನ ಮತ್ತು ರೋಗ",
        "risk_badge": "ಈ ರೋಗಕ್ಕೆ ಹವಾಮಾನದ ಅಪಾಯ",
        "lvl_high": "ಹೆಚ್ಚು", "lvl_medium": "ಮಧ್ಯಮ", "lvl_low": "ಕಡಿಮೆ",
        "adv_high": "ಹೆಚ್ಚಿನ ಅಪಾಯ. ಇಂದಿನ ಹವಾಮಾನ {name} ರೋಗಕ್ಕೆ ಅನುಕೂಲಕರವಾಗಿದೆ. ಇದು ವೇಗವಾಗಿ ಹರಡಬಹುದು.",
        "adv_medium": "ಮಧ್ಯಮ ಅಪಾಯ. ಇಂದಿನ ಹವಾಮಾನ {name} ರೋಗಕ್ಕೆ ಭಾಗಶಃ ಅನುಕೂಲಕರವಾಗಿದೆ.",
        "adv_low": "ಕಡಿಮೆ ಅಪಾಯ. ಇಂದಿನ ಹವಾಮಾನ {name} ರೋಗಕ್ಕೆ ಹೆಚ್ಚು ಅನುಕೂಲಕರವಲ್ಲ, ಆದ್ದರಿಂದ ನಿಧಾನವಾಗಿ ಹರಡಬಹುದು.",
        "do_high": "ಏನು ಮಾಡಬೇಕು: ಸಿಂಪಡಣೆ ಕಾರ್ಡ್ ಸರಿ ಎಂದಾಗ 'ಏನು ಸಿಂಪಡಿಸಬೇಕು' ಟ್ಯಾಬ್‌ನಲ್ಲಿರುವಂತೆ ಸಿಂಪಡಿಸಿ, ಮತ್ತು ಇಡೀ ಹೊಲವನ್ನು 2 ರಿಂದ 3 ದಿನಗಳಿಗೊಮ್ಮೆ ಪರೀಕ್ಷಿಸಿ.",
        "do_medium": "ಏನು ಮಾಡಬೇಕು: 'ಏನು ಸಿಂಪಡಿಸಬೇಕು' ಟ್ಯಾಬ್ ಅನ್ನು ಅನುಸರಿಸಿ ಮತ್ತು 3 ರಿಂದ 4 ದಿನಗಳಿಗೊಮ್ಮೆ ಹೊಲ ಪರೀಕ್ಷಿಸಿ.",
        "do_low": "ಏನು ಮಾಡಬೇಕು: 'ಏನು ಸಿಂಪಡಿಸಬೇಕು' ಟ್ಯಾಬ್ ಅನ್ನು ಅನುಸರಿಸಿ ಮತ್ತು ವಾರಕ್ಕೊಮ್ಮೆ ಹೊಲ ಪರೀಕ್ಷಿಸಿ.",
        "factors_title": "ಇಂದಿನ ಹವಾಮಾನ ಈ ರೋಗಕ್ಕೆ ಹೇಗೆ ಹೊಂದುತ್ತದೆ",
        "f_temp_yes": "⚠️ ಇಂದಿನ ಸರಾಸರಿ ಉಷ್ಣಾಂಶ {t}°C: ಈ ರೋಗ ಇಷ್ಟಪಡುವ ವ್ಯಾಪ್ತಿಯಲ್ಲಿದೆ ({lo} ರಿಂದ {hi}°C).",
        "f_temp_no": "✔️ ಇಂದಿನ ಸರಾಸರಿ ಉಷ್ಣಾಂಶ {t}°C: ಈ ರೋಗ ಇಷ್ಟಪಡುವ ವ್ಯಾಪ್ತಿಯ ಹೊರಗಿದೆ ({lo} ರಿಂದ {hi}°C).",
        "f_hum_yes": "⚠️ ತೇವಾಂಶ {h}%: ಈ ರೋಗಕ್ಕೆ ಸಾಕಷ್ಟು ಹೆಚ್ಚಿದೆ ({min}% ಅಥವಾ ಹೆಚ್ಚು ಬೇಕು).",
        "f_hum_no": "✔️ ತೇವಾಂಶ {h}%: ಈ ರೋಗ ಇಷ್ಟಪಡುವುದಕ್ಕಿಂತ ಕಡಿಮೆ ({min}% ಅಥವಾ ಹೆಚ್ಚು ಬೇಕು).",
        "f_rain_yes": "⚠️ ಮಳೆ ಅಥವಾ ಮಳೆ ಸಾಧ್ಯತೆ ಎಲೆಗಳನ್ನು ಒದ್ದೆಯಾಗಿಡುತ್ತದೆ. ಇದು ರೋಗಕ್ಕೆ ಸಹಾಯ ಮಾಡುತ್ತದೆ.",
        "f_rain_no": "✔️ ಮಳೆ ನಿರೀಕ್ಷೆ ಇಲ್ಲ, ಆದ್ದರಿಂದ ಎಲೆಗಳು ಬೇಗ ಒಣಗುತ್ತವೆ.",
        "f_wind_yes": "⚠️ {w} ಕಿ.ಮೀ/ಗಂ ಗಾಳಿ ಬೀಜಕಣಗಳನ್ನು ಹತ್ತಿರದ ಗಿಡ ಮತ್ತು ಹೊಲಗಳಿಗೆ ಒಯ್ಯಬಹುದು.",
        "f_wind_no": "✔️ ಗಾಳಿ ಕಡಿಮೆ ಇದೆ, ಆದ್ದರಿಂದ ಬೀಜಕಣಗಳು ಕಡಿಮೆ ಹರಡುತ್ತವೆ.",
        "watch_title": "ರೋಗ ಗಮನ",
        "watch_none": "ಇಂದಿನ ಹವಾಮಾನ ಮೂರು ರೋಗಗಳಲ್ಲಿ ಯಾವುದಕ್ಕೂ ಹೆಚ್ಚು ಅನುಕೂಲಕರವಾಗಿಲ್ಲ. ಕೆಲವು ದಿನಗಳಿಗೊಮ್ಮೆ ಎಲೆಗಳನ್ನು ಪರೀಕ್ಷಿಸುತ್ತಿರಿ.",
        "watch_some": "ಇಂದಿನ ಹವಾಮಾನ ಇವುಗಳಿಗೆ ಅನುಕೂಲಕರ: {names}. 2 ರಿಂದ 3 ದಿನಗಳಿಗೊಮ್ಮೆ ಎಲೆಗಳನ್ನು ಪರೀಕ್ಷಿಸಿ.",
        "wx_spray_title": "ಇಂದಿನ ಹವಾಮಾನ ನಿಮ್ಮ ಸಿಂಪಡಣೆಗೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡುತ್ತದೆ",
        "sp_rain_bad": "🚫 ಮಳೆ ನಿರೀಕ್ಷೆ ಇದೆ. ಸಿಂಪಡಿಸಬೇಡಿ. ಔಷಧ ಕೆಲಸ ಮಾಡುವ ಮೊದಲೇ ಮಳೆ ಅದನ್ನು ತೊಳೆದುಬಿಡುತ್ತದೆ. ಒಣ ದಿನಕ್ಕಾಗಿ ಕಾಯಿರಿ.",
        "sp_rain_ok": "✔️ ಮಳೆ ನಿರೀಕ್ಷೆ ಇಲ್ಲ. ಸಿಂಪಡಣೆ ಎಲೆಗಳ ಮೇಲೆ ಒಣಗಲು ಸಮಯ ಸಿಗುತ್ತದೆ.",
        "sp_wind_bad": "🚫 ಗಾಳಿ ಜೋರಾಗಿದೆ ({w} ಕಿ.ಮೀ/ಗಂ). ಸಿಂಪಡಣೆ ಹಾರಿಹೋಗುತ್ತದೆ ಮತ್ತು ನೀವು ಉಸಿರಾಡುವ ಸಾಧ್ಯತೆ ಇದೆ. ಶಾಂತ ಹವಾಮಾನಕ್ಕಾಗಿ ಕಾಯಿರಿ.",
        "sp_wind_ok": "✔️ ಗಾಳಿ ಕಡಿಮೆ ಇದೆ ({w} ಕಿ.ಮೀ/ಗಂ). ಸಮನಾಗಿ ಸಿಂಪಡಿಸಲು ಒಳ್ಳೆಯದು.",
        "sp_temp_bad": "🕗 ತುಂಬಾ ಬಿಸಿ ಇದೆ ({t}°C). ಮಧ್ಯಾಹ್ನ ಬೇಡ, ಬೆಳಿಗ್ಗೆ ಬೇಗ ಅಥವಾ ಸಂಜೆ ಸಿಂಪಡಿಸಿ. ಕಾರಣ: ಬಿಸಿಯಲ್ಲಿ ಸಿಂಪಡಣೆ ಎಲೆಯ ಮೇಲೆ ಬೇಗ ಒಣಗುತ್ತದೆ, ಆದ್ದರಿಂದ ಕಡಿಮೆ ಔಷಧ ಎಲೆಗೆ ಸೇರಿ ಅದರ ಪರಿಣಾಮ ಕಡಿಮೆಯಾಗುತ್ತದೆ. ಬಿಸಿ ಎಲೆಯ ಮೇಲೆ ಔಷಧದಿಂದ ಸುಟ್ಟ ಕಲೆಗಳು ಆಗಬಹುದು, ಮತ್ತು ಬಿಸಿಲಿನಿಂದ ಒತ್ತಡದಲ್ಲಿರುವ ಗಿಡಗಳಿಗೆ ಹಾನಿ ಬೇಗ ಆಗುತ್ತದೆ.",
        "sp_temp_ok": "✔️ ಸಿಂಪಡಿಸಲು ಉಷ್ಣಾಂಶ ಸರಿಯಾಗಿದೆ ({t}°C).",
        "sp_hum_bad": "⚠️ ತೇವಾಂಶ ಹೆಚ್ಚಿದೆ ({h}%). ಎಲೆಗಳು ಒದ್ದೆಯಾಗಿರುತ್ತವೆ ಮತ್ತು ರೋಗ ವೇಗವಾಗಿ ಹರಡುತ್ತದೆ. ಹವಾಮಾನ ಅನುಕೂಲವಾದ ತಕ್ಷಣ ಸಿಂಪಡಿಸಿ, ತಡ ಮಾಡಬೇಡಿ.",
        "sp_hum_ok": "✔️ ತೇವಾಂಶ {h}%. ಸಿಂಪಡಿಸಿದ ನಂತರ ಎಲೆಗಳು ಬೇಗ ಒಣಗುತ್ತವೆ.",
        "plan_today": "ಯೋಜನೆ: ಇಂದು ಸಿಂಪಡಿಸಿ.",
        "plan_today_early": "ಯೋಜನೆ: ಇಂದು ಸಿಂಪಡಿಸಿ, ಆದರೆ ಬೆಳಿಗ್ಗೆ ಬೇಗ ಅಥವಾ ಸಂಜೆ ಮಾತ್ರ.",
        "plan_tomorrow": "ಯೋಜನೆ: ಇಂದು ಸಿಂಪಡಿಸಬೇಡಿ. ನಾಳೆಯ ಹವಾಮಾನ ಚೆನ್ನಾಗಿದೆ, ನಾಳೆ ಬೆಳಿಗ್ಗೆ ಸಿಂಪಡಿಸಿ.",
        "plan_tomorrow_early": "ಯೋಜನೆ: ಇಂದು ಸಿಂಪಡಿಸಬೇಡಿ. ನಾಳೆ ಬೆಳಿಗ್ಗೆ ಬೇಗ ಅಥವಾ ಸಂಜೆ ಸಿಂಪಡಿಸಿ.",
        "plan_recheck": "ಯೋಜನೆ: ಇಂದು ಸಿಂಪಡಿಸಬೇಡಿ. ನಾಳೆಯ ಹವಾಮಾನವೂ ಸರಿಯಿಲ್ಲ, ನಾಳೆ ಮತ್ತೆ ನೋಡಿ.",
        "wx_fert_title": "ಇಂದಿನ ಹವಾಮಾನ ನಿಮ್ಮ ಗೊಬ್ಬರಕ್ಕೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡುತ್ತದೆ",
        "fw_heavy_rain": "🚫 ಭಾರೀ ಮಳೆ ನಿರೀಕ್ಷೆ ಇದೆ ({mm} ಮಿ.ಮೀ.). ಅದು ಯೂರಿಯಾ ಮತ್ತು ಪೊಟ್ಯಾಶ್ ಅನ್ನು ಹೊಲದಿಂದ ತೊಳೆದುಬಿಡಬಹುದು. ಮಳೆ ನಿಂತು ಮಣ್ಣು ತೇವವಾಗಿರುವವರೆಗೆ (ನೀರು ನಿಂತಿರದಂತೆ) ಕಾಯಿರಿ.",
        "fw_hot_dry": "🕗 ಬಿಸಿ ಮತ್ತು ಒಣ ಹವೆ ಇದೆ ({t}°C). ಯೂರಿಯಾದ ಸಾರಜನಕ ಬಹಳಷ್ಟು ಅನಿಲವಾಗಿ ಹೋಗಬಹುದು. ಸಂಜೆ ಹಾಕಿ, ನಂತರ ನೀರು ಹಾಯಿಸಿ ಅಥವಾ ಮಣ್ಣಿನಿಂದ ಮುಚ್ಚಿ.",
        "fw_light_rain": "✔️ ಸ್ವಲ್ಪ ಮಳೆ ನಿರೀಕ್ಷೆ ಇದೆ ({mm} ಮಿ.ಮೀ.). ಸುಮಾರು 6 ಮಿ.ಮೀ. ಮಳೆ ಯೂರಿಯಾವನ್ನು ಮಣ್ಣಿನೊಳಗೆ ಸೇರಿಸಲು ಸಹಾಯ ಮಾಡುತ್ತದೆ, ಆದ್ದರಿಂದ ಸಾರಜನಕ ಕಡಿಮೆ ನಷ್ಟವಾಗುತ್ತದೆ.",
        "fw_normal": "✔️ ಹವಾಮಾನ ಸರಿಯಾಗಿದೆ. ಗೊಬ್ಬರವನ್ನು ತೇವ ಮಣ್ಣಿನ ಮೇಲೆ ಹಾಕಿ, ಮಣ್ಣಿನಿಂದ ಮುಚ್ಚಿ ಅಥವಾ ಸ್ವಲ್ಪ ನೀರು ಹಾಯಿಸಿ.",
        "fplan_today": "ಯೋಜನೆ: ಇಂದು ಗೊಬ್ಬರ ಹಾಕಿ.",
        "fplan_tomorrow": "ಯೋಜನೆ: ಇಂದು ಹಾಕಬೇಡಿ. ನಾಳೆಯ ಹವಾಮಾನ ಉತ್ತಮ, ನಾಳೆ ಹಾಕಿ.",
        "fplan_recheck": "ಯೋಜನೆ: ಇಂದು ಹಾಕಬೇಡಿ. ನಾಳೆ ಹವಾಮಾನ ಮತ್ತೆ ನೋಡಿ.",
        "fert_wx_source": "ಗೊಬ್ಬರ ಹವಾಮಾನ ನಿಯಮಗಳ ಮೂಲ: ಮಿನ್ನೆಸೋಟ ವಿಶ್ವವಿದ್ಯಾಲಯ ವಿಸ್ತರಣೆ (ಸುಮಾರು 6 ಮಿ.ಮೀ. ಮಳೆ ಯೂರಿಯಾವನ್ನು ಮಣ್ಣಿಗೆ ಸೇರಿಸುತ್ತದೆ; ಉಷ್ಣಾಂಶ ಹೆಚ್ಚಿದಂತೆ ನಷ್ಟ ಹೆಚ್ಚು) ಮತ್ತು ಮ್ಯಾನಿಟೋಬಾ ಕೃಷಿ ಇಲಾಖೆ (ಬಿಸಿ, ಒಣ ಹವೆ ಹೆಚ್ಚಿನ ಗೊಬ್ಬರ ಕೆಲಸಗಳಿಗೆ ಸೂಕ್ತವಲ್ಲ). ಸಿಂಪಡಣೆ ನಿಯಮಗಳು ಸಾಮಾನ್ಯ ಉತ್ತಮ ಪದ್ಧತಿ; ಯಾವಾಗಲೂ ಉತ್ಪನ್ನದ ಲೇಬಲ್ ಅನುಸರಿಸಿ.",
        "adv_source": "ಹವಾಮಾನ ವ್ಯಾಪ್ತಿಗಳ ಮೂಲ: ಐಓವಾ ರಾಜ್ಯ ವಿಶ್ವವಿದ್ಯಾಲಯದ IPM ಕೋಷ್ಟಕ ಮತ್ತು 2024ರ ಮೆಕ್ಕೆಜೋಳ ರೋಗಗಳ ವಿಮರ್ಶೆ (Frontiers in Plant Science). ಇವು ಸಾಮಾನ್ಯ ವ್ಯಾಪ್ತಿಗಳು, ಕರ್ನಾಟಕಕ್ಕೇ ನಿರ್ದಿಷ್ಟವಲ್ಲ.",
        "no_weather": "ಹವಾಮಾನ ಲಭ್ಯವಿಲ್ಲ. ಇಂಟರ್ನೆಟ್ ಪರಿಶೀಲಿಸಿ.",
        "humid_note": "ತೇವಾಂಶ ಹೆಚ್ಚಿದೆ, ರೋಗ ವೇಗವಾಗಿ ಹರಡಬಹುದು.",
        "rain_note": "ಇಂದು ಮಳೆ ಇದೆ; ಎಲೆಗಳು ಒಣಗುವವರೆಗೆ ಸಿಂಪಡಣೆ ಮುಂದೂಡಿ.",
        "healthy_humid": "ತೇವಾಂಶ ಹೆಚ್ಚಿರುವುದರಿಂದ ರೋಗ ಬರುವ ಸಾಧ್ಯತೆ ಇದೆ; ಹೊಲವನ್ನು ಗಮನಿಸುತ್ತಿರಿ.",
        "col_chem": "ಔಷಧ",
        "col_litre": "1 ಲೀಟರ್ ನೀರಿಗೆ",
        "col_pump": "15 ಲೀಟರ್ ಪಂಪ್‌ಗೆ",
        "col_when": "ಯಾವಾಗ",
        "per_litre": "ಒಂದು ಲೀಟರ್ ನೀರಿಗೆ",
        "fert_for": "ಗೊಬ್ಬರ:",
        "acre_word": "ಎಕರೆ",
        "fert_total": "ಬೇಕಾದ ಒಟ್ಟು ಪೋಷಕಾಂಶ",
        "col_when_fert": "ಯಾವಾಗ",
        "col_fert": "ಗೊಬ್ಬರ",
        "col_amount": "ಪ್ರಮಾಣ (ಕೆ.ಜಿ.)",
        "when_sowing": "ಬಿತ್ತನೆ ಸಮಯದಲ್ಲಿ",
        "when_30": "ಬಿತ್ತನೆಯಾದ ಸುಮಾರು 30 ದಿನಗಳ ನಂತರ",
        "dap": "ಡಿಎಪಿ (18:46:0)",
        "urea": "ಯೂರಿಯಾ",
        "mop": "ಪೊಟ್ಯಾಶ್ (MOP)",
        "fert_help": "ಮೇಲಿನ ಪೋಷಕಾಂಶ ಪ್ರಮಾಣದಿಂದ ಲೆಕ್ಕ ಮಾಡಲಾಗಿದೆ: ಡಿಎಪಿ (46% P2O5), ಯೂರಿಯಾ (46% N), ಪೊಟ್ಯಾಶ್/MOP (60% K2O).",
        "listen": "🔊 ಸಲಹೆಯನ್ನು ಆಲಿಸಿ",
        "audio_fail": "ಆಡಿಯೋ ಮಾಡಲು ಆಗಲಿಲ್ಲ. ಇಂಟರ್ನೆಟ್ ಪರಿಶೀಲಿಸಿ ಮತ್ತು ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ.",
        "sources": "ಮೂಲಗಳು",
        "safety_title": "ಸಿಂಪಡಿಸುವಾಗ ಸುರಕ್ಷತೆ",
        "sp_intro": "ಸಿಂಪಡಣೆ ಸಲಹೆ.",
        "sp_line": "{name}. ಒಂದು ಲೀಟರ್ ನೀರಿಗೆ {dose} {unit}. {when}",
        "fert_intro": "ಒಂದು ಎಕರೆಗೆ ಗೊಬ್ಬರ.",
        "fert_sow": "ಬಿತ್ತನೆ ಸಮಯದಲ್ಲಿ: ಡಿಎಪಿ {dap} ಕೆ.ಜಿ., ಯೂರಿಯಾ {urea} ಕೆ.ಜಿ., ಪೊಟ್ಯಾಶ್ {mop} ಕೆ.ಜಿ.",
        "fert_top": "30 ದಿನಗಳ ನಂತರ: ಯೂರಿಯಾ {urea} ಕೆ.ಜಿ.",
        "unit_g": "ಗ್ರಾಂ",
        "unit_ml": "ಮಿಲಿ ಲೀಟರ್",
        "unit_g_short": "ಗ್ರಾಂ",
        "unit_ml_short": "ಮಿ.ಲೀ.",
    },
}

# ---------------------------------------------------------------- top bar
hero_col, lang_col = st.columns([5, 1.3])
with lang_col:
    lang_choice = st.selectbox("🌐 Language / ಭಾಷೆ", ["English", "ಕನ್ನಡ"])
lang = "kn" if lang_choice == "ಕನ್ನಡ" else "en"
t = TEXT[lang]

pills = "".join(f"<span class='pill'>{b}</span>" for b in t["badges"])
with hero_col:
    st.markdown(
        f"<div class='hero'><h1>🌽 {t['title']}</h1><p>{t['subtitle']}</p>{pills}</div>",
        unsafe_allow_html=True,
    )

dist_col, acre_col, level_col = st.columns([1.3, 1, 1.4])
with dist_col:
    district_names = list(DISTRICTS.keys())
    district = st.selectbox(
        t["district"],
        district_names,
        index=district_names.index("Davanagere"),
        format_func=lambda d: DISTRICTS[d][0] if lang == "kn" else d,
    )
with acre_col:
    acres = st.number_input(
        t["acres"], min_value=0.25, max_value=500.0, value=1.0, step=0.5, format="%.1f"
    )
    st.caption(t["acres_caption"])
with level_col:
    level_key = st.selectbox(
        t["level"],
        ["standard", "higher"],
        format_func=lambda k: t["level_" + k],
    )
    st.caption(t["level_caption"])

# ---------------------------------------------------------------- weather
weather = None
forecast = None
dname = DISTRICTS[district][0] if lang == "kn" else district
try:
    _, lat, lon = DISTRICTS[district]
    weather = get_weather(lat, lon)
except Exception:
    st.info(t["no_weather"])

if weather:
    try:
        forecast = get_forecast(lat, lon)
    except Exception:
        forecast = None


def pick(key, i):
    try:
        return forecast[key][i]
    except Exception:
        return None


today_check = tom_check = None
fert_today = fert_tom = None
spray_plan_key = fert_plan_key = None
wx = None  # today's numbers, used by the spray card and the disease advisory
if weather:
    tmin, tmax = pick("temperature_2m_min", 0), pick("temperature_2m_max", 0)
    rain_prob = pick("precipitation_probability_max", 0)
    rain_mm = max(weather["precipitation"], pick("precipitation_sum", 0) or 0)
    wind_max = pick("wind_speed_10m_max", 0)
    temp_avg = (tmin + tmax) / 2 if (tmin is not None and tmax is not None) else weather["temperature_2m"]
    wx = {
        "temp": temp_avg,
        "humidity": weather["relative_humidity_2m"],
        "rain_mm": rain_mm,
        "rain_prob": rain_prob,
        "wind": weather["wind_speed_10m"],
    }

    # ---- four weather tiles: value, a plain word, and a detail line
    temp_sub = t["w_temp_" + logic.temp_band(weather["temperature_2m"])]
    if tmin is not None and tmax is not None:
        temp_sub += " · " + t["w_today_range"].format(tmin=f"{tmin:.0f}", tmax=f"{tmax:.0f}")
    hum_sub = t["w_hum_" + logic.hum_band(weather["relative_humidity_2m"])]
    rain_sub = t["w_rain_" + logic.rain_band(rain_mm, rain_prob)]
    if rain_prob is not None:
        rain_sub += " · " + t["w_rain_detail"].format(prob=int(rain_prob), mm=f"{rain_mm:.1f}")
    wind_sub = t["w_wind_" + logic.wind_band(weather["wind_speed_10m"])]
    if wind_max is not None:
        wind_sub += " · " + t["w_wind_max"].format(w=f"{wind_max:.0f}")

    st.markdown(f"<div class='sec'>⛅ {t['weather']} {dname}</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='wgrid'>"
        f"<div class='wtile t1'><div class='wic'>🌡️</div><div class='wval'>{weather['temperature_2m']}°C</div><div class='wlab'>{t['temp']}</div><div class='wsub'>{temp_sub}</div></div>"
        f"<div class='wtile t2'><div class='wic'>💧</div><div class='wval'>{weather['relative_humidity_2m']}%</div><div class='wlab'>{t['humidity']}</div><div class='wsub'>{hum_sub}</div></div>"
        f"<div class='wtile t3'><div class='wic'>🌧️</div><div class='wval'>{weather['precipitation']} mm</div><div class='wlab'>{t['rain']}</div><div class='wsub'>{rain_sub}</div></div>"
        f"<div class='wtile t4'><div class='wic'>🍃</div><div class='wval'>{weather['wind_speed_10m']} km/h</div><div class='wlab'>{t['wind']}</div><div class='wsub'>{wind_sub}</div></div>"
        "</div>",
        unsafe_allow_html=True,
    )

    # ---- spray card (rain, wind, heat) and humidity risk
    today_check = logic.spray_check(
        rain_mm, rain_prob, weather["wind_speed_10m"], tmax if tmax is not None else weather["temperature_2m"]
    )
    if forecast:
        tom_check = logic.spray_check(
            pick("precipitation_sum", 1),
            pick("precipitation_probability_max", 1),
            pick("wind_speed_10m_max", 1),
            pick("temperature_2m_max", 1),
        )

    temp_top = tmax if tmax is not None else weather["temperature_2m"]
    fert_today = logic.fert_check(rain_mm, temp_top)
    fert_tom = logic.fert_check(pick("precipitation_sum", 1), pick("temperature_2m_max", 1)) if forecast else None
    tom_level = tom_check[0] if tom_check else None
    spray_plan_key = logic.spray_plan(today_check[0], tom_level)
    fert_plan_key = logic.fert_plan(fert_today[0], fert_tom[0] if fert_tom else None)

    level, reasons = today_check
    vd_css = {"ok": "vd-ok", "careful": "vd-care", "wait": "vd-wait"}[level]
    vd_icon = {"ok": "✅", "careful": "🕗", "wait": "🚫"}[level]
    why = "".join(f"<li>{t['reason_' + r]}</li>" for r in reasons)
    why = f"<ul>{why}</ul>" if why else ""
    humid_high = weather["relative_humidity_2m"] >= logic.HUMID_PCT
    risk_text = t["risk_high"] if humid_high else t["risk_normal"]
    risk_icon = "🔴" if humid_high else "🟢"

    tom_html = ""
    if tom_check:
        tom_html = "<p style='margin-top:10px'>" + t["tomorrow_line"].format(
            tmax=f"{pick('temperature_2m_max', 1):.0f}",
            prob=int(pick("precipitation_probability_max", 1) or 0),
            wind=f"{pick('wind_speed_10m_max', 1):.0f}",
            verdict=t["tv_" + tom_check[0]],
        ) + "</p>"

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown(
            f"<div class='vd {vd_css}'><h3>{vd_icon} {t['spray_title']}</h3>"
            f"<p class='big'>{t['verdict_' + level]}</p>{why}</div>",
            unsafe_allow_html=True,
        )
    with c_right:
        st.markdown(
            f"<div class='card'><h4>{risk_icon} {t['risk_title']}</h4><p>{risk_text}</p>{tom_html}</div>",
            unsafe_allow_html=True,
        )
    st.caption(t["rule_note"])

st.markdown("---")

# ---------------------------------------------------------------- main area
left, right = st.columns([4, 8], gap="large")

with left:
    steps = "".join(f"<li>{x}</li>" for x in t["howto"])
    st.markdown(
        f"<div class='card'><h4>{t['howto_title']}</h4><ol style='margin:0;padding-left:20px'>{steps}</ol></div>",
        unsafe_allow_html=True,
    )
    file = st.file_uploader(t["upload"], type=["jpg", "jpeg", "png"])
    img = None
    if file is not None:
        img = Image.open(file).convert("RGB")
        st.image(img, width=480)
    tips = "".join(f"<li>{x}</li>" for x in t["tips"])
    st.markdown(
        f"<div class='card'><h4>{t['tips_title']}</h4><ul style='margin:0;padding-left:20px'>{tips}</ul></div>",
        unsafe_allow_html=True,
    )

with right:
    if img is None:
        st.info(t["start"])
    else:
        # Same preprocessing as training: bilinear resize to 224x224, then scale pixels from 0-255 to -1..1.
        # The saved model has NO scaling layer inside it, so this step must happen here.
        x = tf.image.resize(np.array(img, dtype="float32"), (224, 224)).numpy()
        x = np.expand_dims(x / 127.5 - 1.0, 0).astype("float32")
        probs = model.predict(x, verbose=0)[0]
        order = np.argsort(probs)[::-1]
        top, second = class_names[order[0]], class_names[order[1]]
        conf = float(probs[order[0]])

        if conf < 0.60:
            st.warning(t["unsure"])
        else:
            info = advice[top]
            tr = treat["diseases"][top]
            plan = logic.fertilizer_plan(treat["fertilizer"]["levels"], level_key, acres)
            plan_1 = logic.fertilizer_plan(treat["fertilizer"]["levels"], level_key, 1)
            humid = bool(weather) and weather["relative_humidity_2m"] >= 80

            dname_top = info["name_" + lang]
            dw = logic.disease_weather(top, **wx) if (wx and top != "Healthy") else None
            watch = {}
            if wx and top == "Healthy":
                watch = {d: logic.disease_weather(d, **wx) for d in logic.DISEASE_WEATHER}

            css = "res-ok" if top == "Healthy" else "res-bad"
            st.markdown(
                f"<div class='{css}'><h2>{'✅' if top == 'Healthy' else '⚠️'} {info['name_' + lang]}</h2>"
                f"<p>{t['confidence']}: {conf * 100:.0f}%</p></div>",
                unsafe_allow_html=True,
            )
            if top != "Healthy" and probs[order[1]] > 0.15 and second != "Healthy":
                st.caption(f"{t['maybe']} {advice[second]['name_' + lang]} ({probs[order[1]] * 100:.0f}%)")

            if dw:
                badge = {"high": "🔴", "medium": "🟠", "low": "🟢"}[dw["level"]]
                st.markdown(f"**{t['risk_badge']}: {badge} {t['lvl_' + dw['level']]}**")

            # ---- audio text (one acre, so the numbers are easy to say)
            parts = [info["name_" + lang] + "."]
            parts += list(info["precautions_" + lang])
            if tr["options"]:
                parts.append(t["sp_intro"])
                for o in tr["options"]:
                    unit = t["unit_" + o["unit"]]
                    parts.append(
                        t["sp_line"].format(
                            name=o["name_" + lang],
                            dose=logic.dose_range(o["lo"], o["hi"]),
                            unit=unit,
                            when=o["when_" + lang],
                        )
                    )
            parts.append(tr["note_" + lang])
            if today_check and top != "Healthy":
                parts.append(
                    t["verdict_" + today_check[0]] + " " + " ".join(t["reason_" + r] for r in today_check[1])
                )
            if spray_plan_key and top != "Healthy":
                parts.append(t["plan_" + spray_plan_key])
            if dw:
                parts.append(t["adv_" + dw["level"]].format(name=dname_top) + " " + t["do_" + dw["level"]])
            parts.append(t["fert_intro"])
            parts.append(
                t["fert_sow"].format(
                    dap=logic.kg(plan_1["dap"]),
                    urea=logic.kg(plan_1["urea_basal"]),
                    mop=logic.kg(plan_1["mop"]),
                )
            )
            parts.append(t["fert_top"].format(urea=logic.kg(plan_1["urea_top"])))
            if fert_plan_key:
                parts.append(t["fw_" + fert_today[1]].format(
                    mm=f"{rain_mm:.0f}", t=f"{(tmax if tmax is not None else wx['temp']):.0f}") + " " + t["fplan_" + fert_plan_key])
            speech = re.sub(r"[\U0001F000-\U0001FFFF\u2600-\u27BF\uFE0F]", "", " ".join(parts))

            if st.button(t["listen"]):
                try:
                    st.audio(make_audio(speech, lang), format="audio/mp3")
                except Exception:
                    st.warning(t["audio_fail"])

            tab_diag, tab_wx, tab_spray, tab_fert, tab_safe = st.tabs(
                [t["tab_diag"], t["tab_wx"], t["tab_spray"], t["tab_fert"], t["tab_safety"]]
            )

            # ---------------- Diagnosis
            with tab_diag:
                st.markdown(f"**{t['symptoms']}**")
                st.write(info["symptoms_" + lang])
                st.markdown(f"**{t['precautions']}**")
                for step in info["precautions_" + lang]:
                    st.markdown(f"- {step}")
                if weather:
                    if top == "Healthy" and humid:
                        st.write("• " + t["healthy_humid"])
                    elif top != "Healthy":
                        if humid:
                            st.write("• " + t["humid_note"])
                        if weather["precipitation"] >= 5:
                            st.write("• " + t["rain_note"])

            # ---------------- Weather and disease
            with tab_wx:
                if not wx:
                    st.info(t["no_weather"])
                elif dw:
                    st.markdown(
                        f"<div class='dw dw-{dw['level']}'><p>{t['adv_' + dw['level']].format(name=dname_top)}</p></div>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(f"**{t['factors_title']}**")
                    st.markdown(
                        "- " + (t["f_temp_yes"] if dw["temp_ok"] else t["f_temp_no"]).format(
                            t=f"{wx['temp']:.0f}", lo=dw["t_lo"], hi=dw["t_hi"])
                    )
                    st.markdown(
                        "- " + (t["f_hum_yes"] if dw["hum_ok"] else t["f_hum_no"]).format(
                            h=f"{wx['humidity']:.0f}", min=dw["h_min"])
                    )
                    st.markdown("- " + (t["f_rain_yes"] if dw["wet"] else t["f_rain_no"]))
                    st.markdown(
                        "- " + (t["f_wind_yes"] if dw["windy"] else t["f_wind_no"]).format(w=f"{wx['wind']:.0f}")
                    )
                    st.write(t["do_" + dw["level"]])
                else:
                    st.markdown(f"**{t['watch_title']}**")
                    icons = {"high": "🔴", "medium": "🟠", "low": "🟢"}
                    for d, r in watch.items():
                        st.markdown(f"- {advice[d]['name_' + lang]}: {icons[r['level']]} {t['lvl_' + r['level']]}")
                    high = [advice[d]["name_" + lang] for d, r in watch.items() if r["level"] == "high"]
                    st.write(t["watch_some"].format(names=", ".join(high)) if high else t["watch_none"])

            # ---------------- What to spray
            with tab_spray:
                if tr["options"]:
                    rows = [
                        f"| {t['col_chem']} | {t['col_litre']} | {t['col_pump']} | {t['col_when']} |",
                        "|---|---|---|---|",
                    ]
                    for o in tr["options"]:
                        us = t["unit_" + o["unit"] + "_short"]
                        rows.append(
                            f"| **{o['name_' + lang]}** "
                            f"| {logic.dose_range(o['lo'], o['hi'])} {us} "
                            f"| {logic.per_pump(o['lo'], o['hi'])} {us} "
                            f"| {o['when_' + lang]} |"
                        )
                    st.markdown("\n".join(rows))
                    st.warning(tr["note_" + lang])
                    if wx:
                        st.markdown(f"**{t['wx_spray_title']}**")
                        bad_rain = "rain" in today_check[1]
                        bad_wind = "wind" in today_check[1]
                        hot = "hot" in today_check[1] or (tmax is not None and tmax >= logic.HOT_C)
                        st.markdown("- " + (t["sp_rain_bad"] if bad_rain else t["sp_rain_ok"]))
                        st.markdown("- " + (t["sp_wind_bad"] if bad_wind else t["sp_wind_ok"]).format(w=f"{wx['wind']:.0f}"))
                        st.markdown("- " + (t["sp_temp_bad"] if hot else t["sp_temp_ok"]).format(
                            t=f"{(tmax if tmax is not None else wx['temp']):.0f}"))
                        st.markdown("- " + (t["sp_hum_bad"] if wx["humidity"] >= logic.HUMID_PCT else t["sp_hum_ok"]).format(
                            h=f"{wx['humidity']:.0f}"))
                        st.info(t["plan_" + spray_plan_key])
                        st.caption(t["rule_note"])
                else:
                    st.success(tr["note_" + lang])

            # ---------------- Fertilizer
            with tab_fert:
                fert = treat["fertilizer"]
                st.write(fert["basis_" + lang])
                lv = fert["levels"][level_key]
                st.markdown(
                    f"**{t['fert_for']} {logic.num(acres)} {t['acre_word']}**  \n"
                    f"{t['fert_total']}: N {logic.kg(plan['n'])} kg, "
                    f"P2O5 {logic.kg(plan['p2o5'])} kg, K2O {logic.kg(plan['k2o'])} kg "
                    f"({logic.num(lv['N'])}:{logic.num(lv['P2O5'])}:{logic.num(lv['K2O'])} kg/ha)"
                )
                rows = [
                    f"| {t['col_when_fert']} | {t['col_fert']} | {t['col_amount']} |",
                    "|---|---|---|",
                    f"| {t['when_sowing']} | {t['dap']} | {logic.kg(plan['dap'])} |",
                    f"| {t['when_sowing']} | {t['urea']} | {logic.kg(plan['urea_basal'])} |",
                    f"| {t['when_sowing']} | {t['mop']} | {logic.kg(plan['mop'])} |",
                    f"| {t['when_30']} | {t['urea']} | {logic.kg(plan['urea_top'])} |",
                ]
                st.markdown("\n".join(rows))
                st.caption(t["fert_help"])
                st.write(fert["schedule_" + lang])
                st.info(fert["note_" + lang])
                if wx and fert_today:
                    st.markdown(f"**{t['wx_fert_title']}**")
                    st.markdown(
                        "- " + t["fw_" + fert_today[1]].format(
                            mm=f"{rain_mm:.0f}", t=f"{(tmax if tmax is not None else wx['temp']):.0f}")
                    )
                    st.info(t["fplan_" + fert_plan_key])

            # ---------------- Safety
            with tab_safe:
                st.markdown(f"**{t['safety_title']}**")
                for s in treat["safety_" + lang]:
                    st.markdown(f"- {s}")

