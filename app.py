import streamlit as st
import io
import re
import requests
import easyocr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from PIL import Image, ImageOps
from datetime import datetime

st.set_page_config(layout="wide", page_title="Kings Point Dashboard")

st.title("📱 Kings Point & Execution Rocks Marine Dashboard")
st.markdown("Live Observations vs 3-Day Forecast Models.")

# =====================================================================
# 1. SETUP PARAMETERS & STATIONS
# =====================================================================
LAT = 40.906160
LON = -73.770328
TIDE_STATION = "8516945"  # Kings Point, NY
start_date = datetime.today().strftime('%Y%m%d')

IMAGE_URL = "https://clydebank.dms.uconn.edu/exrx_wx1.png"
LAYOUT = {
    "last_update": (89, 56, 269, 70),
    "wind_avg_kts": (19, 279, 57, 295),
    "wind_gust_kts": (108, 279, 146, 295),
    "wind_dir_deg": (209, 289, 260, 306),
}

# =====================================================================
# 2. LOAD AI ENGINE (CACHED FOR SPEED)
# =====================================================================
@st.cache_resource
def load_ocr_engine():
    # This runs exactly once when the server starts up
    return easyocr.Reader(["en"], gpu=False)

reader = load_ocr_engine()

# =====================================================================
# 3. OCR IMAGE SCRAPE PIPELINE
# =====================================================================
def get_execution_rocks_ocr_data():
    try:
        response = requests.get(IMAGE_URL, timeout=15)
        if response.status_code != 200:
            return None, None, None

        img = Image.open(io.BytesIO(response.content))
        results = {}

        for name, coords in LAYOUT.items():
            cropped = img.crop(coords)
            gray = cropped.convert('L')
            resized = gray.resize((gray.width * 3, gray.height * 3), Image.Resampling.LANCZOS)
            padded = ImageOps.expand(resized, border=10, fill='white')
            cropped_np = np.array(padded)

            if name == "last_update":
                ocr_result = reader.readtext(cropped_np, detail=0)
                raw_text = " ".join(ocr_result).strip() if ocr_result else "N/A"
                for am_pm in [" AM", " PM"]:
                    if len(raw_text.split(am_pm)) == 2:
                        parts = raw_text.split(am_pm)
                        raw_text = f"{parts[0].replace('.', ':')}{am_pm}{parts[1]}"
                results[name] = raw_text
            else:
                ocr_result = reader.readtext(cropped_np, detail=0, allowlist='0123456789.')
                results[name] = " ".join(ocr_result).strip() if ocr_result else "N/A"

        time_str = results.get('last_update')
        # Clean out confusing timezone codes dynamically
        time_str_clean = re.sub(r'\s*(EDT|EST|DST|AST|PST|PDT)\s*[,]?\s*', ' ', time_str)
        ocr_datetime = pd.to_datetime(time_str_clean.strip()).to_pydatetime()
        
        speed = float(results['wind_avg_kts'])
        gust = float(results['wind_gust_kts'])
        
        return speed, gust, ocr_datetime

    except Exception as e:
        return None, None, None

# =====================================================================
# 4. MAIN APP EXECUTION
# =====================================================================
with st.spinner("Initializing AI Reader & Fetching Sensor Data..."):
    
    # 1. Grab Execution Rocks via OCR
    exrx_speed, exrx_gust, exrx_time = get_execution_rocks_ocr_data()
    
    if exrx_speed is not None and exrx_gust is not None and exrx_time is not None:
        st.info(f"⚓ **Execution Rocks Buoy Real-Time (OCR):** {exrx_speed} kn *(Gusts: {exrx_gust} kn)* at {exrx_time.strftime('%I:%M %p')}")
    else:
        st.warning("⚠️ **Execution Rocks Unavailable:** The OCR pipeline could not match the live image timestamp formatting. Points hidden to protect chart accuracy.")

    # 2. Grab Forecasts and Tides
    try:
        wind_url = "https://api.open-meteo.com/v1/forecast"
        wind_params = {
            "latitude": LAT, "longitude": LON,
            # FIXED: Strings instead of lists to satisfy the Open-Meteo URL standards
            "hourly": "wind_speed_10m,wind_gusts_10m,wind_direction_10m",
            "models": "gfs_seamless,ecmwf_ifs,icon_seamless",
            "wind_speed_unit": "kn", "forecast_days": 3, "timezone": "auto"
        }
        wind_res = requests.get(wind_url, params=wind_params)
        
        # FIXED: Catch rejection states before attempting data framework lookups
        if wind_res.status_code != 200:
            raise ValueError(f"Open-Meteo API Error (Status {wind_res.status_code}): {wind_res.text}")
            
        wind_df = pd.DataFrame(wind_res.json()["hourly"])
        wind_df['time'] = pd.to_datetime(wind_df['time'])

        tide_url = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
        tide_params = {
            "begin_date": start_date, "range": "72", "station": TIDE_STATION,
            "product": "predictions", "datum": "MLLW", "time_zone": "lst_ldt",
            "units": "english", "format": "json"
        }
        tide_res = requests.get(tide_url, params=tide_params)
        tide_df = pd.DataFrame(tide_res.json()["predictions"])
        tide_df['time'] = pd.to_datetime(tide_df['t'])
        tide_df['height'] = pd.to_numeric(tide_df['v'])

        obs_wind_params = {
            "begin_date": start_date, "range": "24", "station": TIDE_STATION,
            "product": "wind", "time_zone": "lst_ldt", "units": "english", "format": "json"
        }
        obs_wind_res = requests.get(tide_url, params=obs_wind_params)
        obs_wind_df = pd.DataFrame(obs_wind_res.json().get("data", []))
        if not obs_wind_df.empty:
            obs_wind_df['time'] = pd.to_datetime(obs_wind_df['t'])
            obs_wind_df['speed'] = pd.to_numeric(obs_wind_df['s'])
            obs_wind_df['gust'] = pd.to_numeric(obs_wind_df['g'])

        obs_tide_params = {
            "begin_date": start_date, "range": "24", "station": TIDE_STATION,
            "product": "water_level", "datum": "MLLW", "time_zone": "lst_ldt", "units": "english", "format": "json"
        }
        obs_tide_res = requests.get(tide_url, params=obs_tide_params)
        obs_tide_df = pd.DataFrame(obs_tide_res.json().get("data", []))
        if not obs_tide_df.empty:
            obs_tide_df['time'] = pd.to_datetime(obs_tide_df['t'])
            obs_tide_df['height'] = pd.to_numeric(obs_tide_df['v'])

        # 3. Plotting Configuration
        fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, figsize=(14, 10), sharex=True, 
                                       gridspec_kw={'height_ratios': [3, 1]}, dpi=100)

        model_configs = {
            "GFS": {"speed": "wind_speed_10m_gfs_seamless", "gust": "wind_gusts_10m_gfs_seamless", "color": "#1f77b4"},
            "ECMWF": {"speed": "wind_speed_10m_ecmwf_ifs", "gust": "wind_gusts_10m_ecmwf_ifs", "color": "#ff7f0e"},
            "ICON": {"speed": "wind_speed_10m_icon_seamless", "gust": "wind_gusts_10m_icon_seamless", "color": "#2ca02c"}
        }
        for name, cfg in model_configs.items():
            ax1.plot(wind_df['time'], wind_df[cfg['speed']], color=cfg['color'], linewidth=2.0)
            ax1.plot(wind_df['time'], wind_df[cfg['gust']], color=cfg['color'], linewidth=1.0, linestyle='--')

        if not obs_wind_df.empty:
            ax1.plot(obs_wind_df['time'], obs_wind_df['speed'], color='#333333', linewidth=2.5, zorder=4)
            ax1.plot(obs_wind_df['time'], obs_wind_df['gust'], color='#333333', linewidth=1.5, linestyle=':', zorder=4)

        if exrx_speed is not None and exrx_gust is not None and exrx_time is not None:
            ax1.scatter(exrx_time, exrx_speed, color='#d62728', s=120, edgecolor='black', zorder=6)
            ax1.scatter(exrx_time, exrx_gust, color='none', edgecolor='#d62728', linewidth=2.5, s=120, zorder=6)

        y_max_wind = max(wind_df[['wind_gusts_10m_gfs_seamless', 'wind_gusts_10m_ecmwf_ifs', 'wind_gusts_10m_icon_seamless']].max().max(), exrx_gust if exrx_gust else 0)
        if not obs_wind_df.empty:
            y_max_wind = max(y_max_wind, obs_wind_df['gust'].max())

        ax1.axhspan(0, 10, color='lightgrey', alpha=0.3)
        ax1.axhspan(10, 12, color='lightgreen', alpha=0.3)
        ax1.axhspan(12, 15, color='#ffffcc', alpha=0.4)
        ax1.axhspan(15, y_max_wind + 2, color='moccasin', alpha=0.3)

        ax1.set_ylim(0, y_max_wind + 2)
        ax1.set_ylabel('Wind Speed / Gusts (knots)', fontsize=11, fontweight='bold')
        ax1.grid(True, linestyle=':', alpha=0.5)

        custom_legend_lines = [
            plt.Line2D([0], [0], color='#1f77b4', lw=2.5),
            plt.Line2D([0], [0], color='#ff7f0e', lw=2.5),
            plt.Line2D([0], [0], color='#2ca02c', lw=2.5),
            plt.Line2D([0], [0], color='#333333', lw=2.5),
            plt.Line2D([0], [0], marker='o', color='none', markerfacecolor='#d62728', markeredgecolor='black', markersize=8)
        ]
        custom_labels = ['GFS', 'ECMWF', 'ICON', 'KINGS POINT', 'EXECUTION ROCKS']
        ax1.legend(custom_legend_lines, custom_labels, loc='upper left', ncol=5, frameon=True, facecolor='white', framealpha=0.9, fontsize=9)
        
        ax2.plot(tide_df['time'], tide_df['height'], color='#7f7f7f', alpha=0.4, linewidth=1.5)
        if not obs_tide_df.empty:
            ax2.plot(obs_tide_df['time'], obs_tide_df['height'], color='#17becf', linewidth=2.5)

        ax2.set_ylabel('Tide (Feet)', fontsize=11, fontweight='bold')
        ax2.grid(True, linestyle=':', alpha=0.5)

        angles_rad = np.radians(wind_df['wind_direction_10m_ecmwf_ifs'])
        u, v = -np.sin(angles_rad), -np.cos(angles_rad)
        y_max_tide = max(tide_df['height'].max(), obs_tide_df['height'].max() if not obs_tide_df.empty else -99)
        y_min_tide = min(tide_df['height'].min(), obs_tide_df['height'].min() if not obs_tide_df.empty else 99)
        ax2.set_ylim(y_min_tide, y_max_tide + (y_max_tide * 0.20))
        arrow_y = np.full(len(wind_df), y_max_tide + (y_max_tide * 0.03))
        ax2.quiver(mdates.date2num(wind_df['time']), arrow_y, u, v, pivot='middle', color='#444444', scale=35, width=0.003)

        ax2.set_xlim(wind_df['time'].iloc[0], wind_df['time'].iloc[-1])
        ax2.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 4)))
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%a\n%H:%M'))
        ax2.set_xlabel('Day of Week & Time (Local)', fontsize=12, fontweight='bold')

        plt.subplots_adjust(hspace=0.0)
        plt.setp(ax1.get_xticklabels(), visible=False)

        st.pyplot(fig)

    except Exception as e:
        st.error(f"Failed to load background dashboard maps: {e}")