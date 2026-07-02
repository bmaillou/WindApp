import streamlit as st
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime

# Configure Streamlit to use the full horizontal width of the mobile device screen
st.set_page_config(layout="wide", page_title="Kings Point Dashboard")

st.title("📱 Kings Point Marine Dashboard")
st.markdown("Live 3-day multi-model wind forecast and NOAA tide predictions.")

# =====================================================================
# 1. SETUP PARAMETERS & STATIONS
# =====================================================================
LAT = 40.906160
LON = -73.770328
TIDE_STATION = "8516945"  # Kings Point, NY
start_date = datetime.today().strftime('%Y%m%d')

# Add a status spinner while data pulls from the marine APIs
with st.spinner("Fetching latest marine data..."):
    try:
        # =====================================================================
        # 2. FETCH DATA FROM APIS
        # =====================================================================
        # A. Open-Meteo API (Wind)
        wind_url = "https://api.open-meteo.com/v1/forecast"
        wind_params = {
            "latitude": LAT,
            "longitude": LON,
            "hourly": ["wind_speed_10m", "wind_gusts_10m", "wind_direction_10m"],
            "models": ["gfs_seamless", "ecmwf_ifs", "icon_seamless"],
            "wind_speed_unit": "kn",
            "forecast_days": 3,
            "timezone": "auto"
        }
        wind_res = requests.get(wind_url, params=wind_params)
        wind_res.raise_for_status()
        wind_df = pd.DataFrame(wind_res.json()["hourly"])
        wind_df['time'] = pd.to_datetime(wind_df['time'])

        # B. NOAA CO-OPS API (Tides)
        tide_url = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
        tide_params = {
            "begin_date": start_date,
            "range": "72",
            "station": TIDE_STATION,
            "product": "predictions",
            "datum": "MLLW",
            "time_zone": "lst_ldt",
            "units": "english",
            "format": "json"
        }
        tide_res = requests.get(tide_url, params=tide_params)
        tide_res.raise_for_status()
        tide_df = pd.DataFrame(tide_res.json()["predictions"])
        tide_df['time'] = pd.to_datetime(tide_df['t'])
        tide_df['height'] = pd.to_numeric(tide_df['v'])

        # =====================================================================
        # 3. BUILD COMBINED PLOT
        # =====================================================================
        fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, figsize=(14, 10), sharex=True, 
                                       gridspec_kw={'height_ratios': [3, 1]}, dpi=100)

        # ---------------------------------------------------------------------
        # AX1: WIND GRAPH (Top)
        # ---------------------------------------------------------------------
        model_configs = {
            "GFS (Seamless)": {"speed": "wind_speed_10m_gfs_seamless", "gust": "wind_gusts_10m_gfs_seamless", "color": "#1f77b4"},
            "ECMWF (IFS)": {"speed": "wind_speed_10m_ecmwf_ifs", "gust": "wind_gusts_10m_ecmwf_ifs", "color": "#ff7f0e"},
            "ICON (Seamless)": {"speed": "wind_speed_10m_icon_seamless", "gust": "wind_gusts_10m_icon_seamless", "color": "#2ca02c"}
        }

        # Plot model lines
        for model_name, config in model_configs.items():
            ax1.plot(wind_df['time'], wind_df[config['speed']], label=f"{model_name} Speed", color=config['color'], linewidth=2.5)
            ax1.plot(wind_df['time'], wind_df[config['gust']], label=f"{model_name} Gust", color=config['color'], linewidth=1.2, linestyle='--')

        # Calculate tight y-axis max (exactly at the maximum wind gust value)
        y_max_wind = wind_df[['wind_gusts_10m_gfs_seamless', 'wind_gusts_10m_ecmwf_ifs', 'wind_gusts_10m_icon_seamless']].max().max()

        # Threshold Background Shading
        ax1.axhspan(0, 10, color='lightgrey', alpha=0.4, zorder=0, label='<10 kn (Light)')
        ax1.axhspan(10, 12, color='lightgreen', alpha=0.4, zorder=0, label='10-12 kn (Moderate)')
        ax1.axhspan(12, 15, color='#ffffcc', alpha=0.5, zorder=0, label='12-15 kn (Brisk)')
        ax1.axhspan(15, y_max_wind, color='moccasin', alpha=0.4, zorder=0, label='>15 kn (Strong)')

        # Style ax1 (Max set strictly to top of the axis)
        ax1.set_ylim(0, y_max_wind)
        ax1.set_ylabel('Wind Speed / Gusts (knots)', fontsize=11, fontweight='bold')
        ax1.grid(True, linestyle=':', alpha=0.6)
        ax1.legend(loc='upper left', bbox_to_anchor=(1.01, 1), borderaxespad=0)

        # ---------------------------------------------------------------------
        # AX2: TIDE GRAPH (Bottom - Arrows Added, No Legend, No 0 Line)
        # ---------------------------------------------------------------------
        ax2.plot(tide_df['time'], tide_df['height'], color='#17becf', linewidth=2.0)
        ax2.set_ylabel('Tide (Feet)', fontsize=11, fontweight='bold')
        ax2.grid(True, linestyle=':', alpha=0.6)

        # Add Wind Direction Arrows (ECMWF) along the top boundary of the tide graph
        angles_rad = np.radians(wind_df['wind_direction_10m_ecmwf_ifs'])
        u, v = -np.sin(angles_rad), -np.cos(angles_rad)

        # Set dynamic height for the arrows near the ceiling of the tide subplot
        y_max_tide = tide_df['height'].max()
        y_min_tide = tide_df['height'].min()
        ax2.set_ylim(y_min_tide, y_max_tide + (y_max_tide * 0.15))

        arrow_y = np.full(len(wind_df), y_max_tide + (y_max_tide * 0.02))
        ax2.quiver(mdates.date2num(wind_df['time']), arrow_y, u, v, pivot='middle', color='#444444', scale=35, width=0.003)

        # =====================================================================
        # 4. SHARED X-AXIS FORMATTING & ZERO-SPACE ALIGNMENT
        # =====================================================================
        ax2.set_xlim(wind_df['time'].iloc[0], wind_df['time'].iloc[-1])
        ax2.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 4)))
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%a\n%H:%M'))
        ax2.set_xlabel('Day of Week & Time', fontsize=12, fontweight='bold')

        # Force layout to remove vertical gap between subplots
        plt.subplots_adjust(hspace=0.0)
        plt.setp(ax1.get_xticklabels(), visible=False)

        # Hand off matplotlib graph element straight to Streamlit window canvas
        st.pyplot(fig)

    except Exception as e:
        st.error(f"Error loading dashboard: {e}")
