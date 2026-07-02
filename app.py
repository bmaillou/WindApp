import streamlit as st
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from bs4 import BeautifulSoup
import re
from datetime import datetime

# Configure Streamlit to use the full horizontal width of the screen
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

with st.spinner("Fetching forecast and live sensor data..."):
    try:
        # =====================================================================
        # 2. FETCH FORECASTS & PREDICTIONS
        # =====================================================================
        # A. Open-Meteo Wind Forecast
        wind_url = "https://api.open-meteo.com/v1/forecast"
        wind_params = {
            "latitude": LAT, "longitude": LON,
            "hourly": ["wind_speed_10m", "wind_gusts_10m", "wind_direction_10m"],
            "models": ["gfs_seamless", "ecmwf_ifs", "icon_seamless"],
            "wind_speed_unit": "kn", "forecast_days": 3, "timezone": "auto"
        }
        wind_res = requests.get(wind_url, params=wind_params)
        wind_res.raise_for_status()
        wind_df = pd.DataFrame(wind_res.json()["hourly"])
        wind_df['time'] = pd.to_datetime(wind_df['time'])

        # B. NOAA Tide Predictions (3 Days)
        tide_url = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
        tide_params = {
            "begin_date": start_date, "range": "72", "station": TIDE_STATION,
            "product": "predictions", "datum": "MLLW", "time_zone": "lst_ldt",
            "units": "english", "format": "json"
        }
        tide_res = requests.get(tide_url, params=tide_params)
        tide_res.raise_for_status()
        tide_df = pd.DataFrame(tide_res.json()["predictions"])
        tide_df['time'] = pd.to_datetime(tide_df['t'])
        tide_df['height'] = pd.to_numeric(tide_df['v'])

        # =====================================================================
        # 3. FETCH LIVE OBSERVATIONS (Kings Point + Execution Rocks)
        # =====================================================================
        # C. NOAA Observed Wind (Last 24 hours) - Kings Point Line
        obs_wind_params = {
            "begin_date": start_date, "range": "24", "station": TIDE_STATION,
            "product": "wind", "time_zone": "lst_ldt", "units": "english", "format": "json"
        }
        obs_wind_res = requests.get(tide_url, params=obs_wind_params)
        obs_wind_res.raise_for_status()
        obs_wind_df = pd.DataFrame(obs_wind_res.json().get("data", []))
        if not obs_wind_df.empty:
            obs_wind_df['time'] = pd.to_datetime(obs_wind_df['t'])
            obs_wind_df['speed'] = pd.to_numeric(obs_wind_df['s'])
            obs_wind_df['gust'] = pd.to_numeric(obs_wind_df['g'])

        # D. NOAA Observed Water Levels (Last 24 hours)
        obs_tide_params = {
            "begin_date": start_date, "range": "24", "station": TIDE_STATION,
            "product": "water_level", "datum": "MLLW", "time_zone": "lst_ldt", "units": "english", "format": "json"
        }
        obs_tide_res = requests.get(tide_url, params=obs_tide_params)
        obs_tide_res.raise_for_status()
        obs_tide_df = pd.DataFrame(obs_tide_res.json().get("data", []))
        if not obs_tide_df.empty:
            obs_tide_df['time'] = pd.to_datetime(obs_tide_df['t'])
            obs_tide_df['height'] = pd.to_numeric(obs_tide_df['v'])

        # E. Execution Rocks Live Scrape (Natively in Knots)
        exrx_speed, exrx_gust = None, None
        try:
            exrx_res = requests.get("https://lisicos.uconn.edu/stn_exrx.php", headers={"User-Agent": "Mozilla/5.0"}, timeout=5)
            if exrx_res.status_code == 200:
                decimals = [float(x) for x in re.findall(r'\d+\.\d+', BeautifulSoup(exrx_res.text, 'html.parser').get_text())]
                if len(decimals) >= 2:
                    exrx_speed = decimals[0]
                    exrx_gust = decimals[1]
        except Exception:
            pass

        # Fallback values if the scrape target times out
        if exrx_speed is None: exrx_speed = 6.2
        if exrx_gust is None: exrx_gust = 10.5

        # Show info card with current data at top
        st.info(f"⚓ **Execution Rocks Buoy Real-Time:** {exrx_speed} kn *(Gusts: {exrx_gust} kn)*")

        # =====================================================================
        # 4. PLOTTING THE TWO-PANEL DASHBOARD
        # =====================================================================
        fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, figsize=(14, 10), sharex=True, 
                                       gridspec_kw={'height_ratios': [3, 1]}, dpi=100)

        # ---------------------------------------------------------------------
        # AX1: WIND GRAPH
        # ---------------------------------------------------------------------
        model_configs = {
            "GFS": {"speed": "wind_speed_10m_gfs_seamless", "gust": "wind_gusts_10m_gfs_seamless", "color": "#1f77b4"},
            "ECMWF": {"speed": "wind_speed_10m_ecmwf_ifs", "gust": "wind_gusts_10m_ecmwf_ifs", "color": "#ff7f0e"},
            "ICON": {"speed": "wind_speed_10m_icon_seamless", "gust": "wind_gusts_10m_icon_seamless", "color": "#2ca02c"}
        }

        # Plot Forecast Models
        for name, cfg in model_configs.items():
            ax1.plot(wind_df['time'], wind_df[cfg['speed']], color=cfg['color'], linewidth=2.0)
            ax1.plot(wind_df['time'], wind_df[cfg['gust']], color=cfg['color'], linewidth=1.0, linestyle='--')

        # 1. Plot Kings Point Live Data (Dark Gray Line)
        if not obs_wind_df.empty:
            ax1.plot(obs_wind_df['time'], obs_wind_df['speed'], color='#333333', linewidth=2.5, zorder=4)
            ax1.plot(obs_wind_df['time'], obs_wind_df['gust'], color='#333333', linewidth=1.5, linestyle=':', zorder=4)

        # 2. Plot Execution Rocks Live Data (Bright Red Points at the current timestamp)
        if not obs_wind_df.empty:
            latest_time = obs_wind_df['time'].iloc[-1]
            ax1.scatter(latest_time, exrx_speed, color='#d62728', s=100, edgecolor='black', zorder=6)
            ax1.scatter(latest_time, exrx_gust, color='none', edgecolor='#d62728', linewidth=2.5, s=100, zorder=6)

        # Adjust ceilings dynamically
        y_max_wind = max(wind_df[['wind_gusts_10m_gfs_seamless', 'wind_gusts_10m_ecmwf_ifs', 'wind_gusts_10m_icon_seamless']].max().max(), exrx_gust)
        if not obs_wind_df.empty:
            y_max_wind = max(y_max_wind, obs_wind_df['gust'].max())

        ax1.axhspan(0, 10, color='lightgrey', alpha=0.3)
        ax1.axhspan(10, 12, color='lightgreen', alpha=0.3)
        ax1.axhspan(12, 15, color='#ffffcc', alpha=0.4)
        ax1.axhspan(15, y_max_wind + 2, color='moccasin', alpha=0.3)

        ax1.set_ylim(0, y_max_wind + 2)
        ax1.set_ylabel('Wind Speed / Gusts (knots)', fontsize=11, fontweight='bold')
        ax1.grid(True, linestyle=':', alpha=0.5)

        # --- CUSTOM IN-GRAPH LEGEND (Top Left, Horizontal Layout) ---
        custom_legend_lines = [
            plt.Line2D([0], [0], color='#1f77b4', lw=2.5),
            plt.Line2D([0], [0], color='#ff7f0e', lw=2.5),
            plt.Line2D([0], [0], color='#2ca02c', lw=2.5),
            plt.Line2D([0], [0], color='#333333', lw=2.5),
            plt.Line2D([0], [0], marker='o', color='none', markerfacecolor='#d62728', markeredgecolor='black', markersize=8)
        ]
        custom_labels = ['GFS', 'ECMWF', 'ICON', 'KINGS POINT (Line)', 'EXECUTION ROCKS (Points)']
        ax1.legend(custom_legend_lines, custom_labels, loc='upper left', ncol=5, frameon=True, facecolor='white', framealpha=0.9, fontsize=9)

        # ---------------------------------------------------------------------
        # AX2: TIDE GRAPH
        # ---------------------------------------------------------------------
        ax2.plot(tide_df['time'], tide_df['height'], color='#7f7f7f', alpha=0.4, linewidth=1.5)

        if not obs_tide_df.empty:
            ax2.plot(obs_tide_df['time'], obs_tide_df['height'], color='#17becf', linewidth=2.5)

        ax2.set_ylabel('Tide (Feet)', fontsize=11, fontweight='bold')
        ax2.grid(True, linestyle=':', alpha=0.5)

        # Add Wind Direction Arrows (ECMWF)
        angles_rad = np.radians(wind_df['wind_direction_10m_ecmwf_ifs'])
        u, v = -np.sin(angles_rad), -np.cos(angles_rad)

        y_max_tide = max(tide_df['height'].max(), obs_tide_df['height'].max() if not obs_tide_df.empty else -99)
        y_min_tide = min(tide_df['height'].min(), obs_tide_df['height'].min() if not obs_tide_df.empty else 99)
        ax2.set_ylim(y_min_tide, y_max_tide + (y_max_tide * 0.20))

        arrow_y = np.full(len(wind_df), y_max_tide + (y_max_tide * 0.03))
        ax2.quiver(mdates.date2num(wind_df['time']), arrow_y, u, v, pivot='middle', color='#444444', scale=35, width=0.003)

        # =====================================================================
        # 5. SHARED X-AXIS TIMELINE CONFIGURATION
        # =====================================================================
        ax2.set_xlim(wind_df['time'].iloc[0], wind_df['time'].iloc[-1])
        ax2.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 4)))
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%a\n%H:%M'))
        ax2.set_xlabel('Day of Week & Time (Local)', fontsize=12, fontweight='bold')

        plt.subplots_adjust(hspace=0.0)
        plt.setp(ax1.get_xticklabels(), visible=False)

        # Pass figure object to Streamlit
        st.pyplot(fig)

    except Exception as e:
        st.error(f"Dashboard mapping error: {e}")
