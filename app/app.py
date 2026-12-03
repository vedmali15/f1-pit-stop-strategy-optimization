import streamlit as st
import os
import base64
import pandas as pd
import plotly.express as px
import requests

# =========================
# App Config
# =========================
st.set_page_config(
    page_title="F1 Strategy Lab",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =========================
# Paths
# =========================
BASE_PATH = os.path.dirname(os.path.dirname(__file__))
ASSETS_PATH = os.path.join(os.path.dirname(__file__), "assets")

pit_video_path = os.path.join(ASSETS_PATH, "pit_video.mp4")
mclaren_bg = os.path.join(ASSETS_PATH, "mclaren_bg.jpg")
redbull_bg = os.path.join(ASSETS_PATH, "redbull_bg.jpg")

# =========================
# Backend API
# =========================
BACKEND_URL = "http://127.0.0.1:8000"

def fetch_team_strategy(team_key: str):
    try:
        url = f"{BACKEND_URL}/strategy/pit-window/{team_key}"
        response = requests.get(url, timeout=5)

        if response.status_code != 200:
            return None

        return response.json()

    except Exception:
        return None

# =========================
# Utility
# =========================
def get_base64_file(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

video_base64 = get_base64_file(pit_video_path)
mclaren_base64 = get_base64_file(mclaren_bg)
redbull_base64 = get_base64_file(redbull_bg)

# =========================
# Routing
# =========================
page = st.query_params.get("page", "home")

# =========================
# HOME PAGE
# =========================
def render_home():

    html = f"""
    <video autoplay loop muted playsinline
        style="position:fixed;inset:0;width:100%;height:100%;
        object-fit:cover;z-index:1;">
        <source src="data:video/mp4;base64,{video_base64}" type="video/mp4">
    </video>

    <div style="position:fixed;inset:0;
        background:rgba(5,8,15,0.65);z-index:2;"></div>

    <div style="position:fixed;inset:0;z-index:3;
        display:flex;flex-direction:column;
        justify-content:center;align-items:center;
        text-align:center;">

        <div style="font-size:72px;font-weight:900;color:white;">
            F1 Strategy Lab
        </div>

        <div style="font-size:24px;color:#cbd5e1;
            max-width:900px;margin:20px 0 70px;">
            Pit Stop Strategy & Performance Engineering Platform<br>
            Decision-support analytics for Formula 1 teams
        </div>

        <div style="display:flex;gap:100px;">
            <a href="/?page=mclaren"
               style="width:340px;height:230px;border-radius:28px;
               backdrop-filter:blur(14px);
               background:rgba(255,255,255,0.08);
               border:2px solid #ff7f32;
               display:flex;align-items:center;
               justify-content:center;
               font-size:36px;font-weight:900;
               color:white;text-decoration:none;">
               McLaren
            </a>

            <a href="/?page=redbull"
               style="width:340px;height:230px;border-radius:28px;
               backdrop-filter:blur(14px);
               background:rgba(255,255,255,0.08);
               border:2px solid #facc15;
               display:flex;align-items:center;
               justify-content:center;
               font-size:36px;font-weight:900;
               color:white;text-decoration:none;">
               Red Bull
            </a>
        </div>
    </div>
    """

    st.components.v1.html(html, height=1000, scrolling=False)

# =========================
# TEAM STRATEGY PAGE
# =========================
def render_team_strategy(team_name, team_key, accent_color, bg_base64):

    if st.button("⬅ Back to Home"):
        st.query_params.clear()
        st.query_params["page"] = "home"
        st.rerun()

    strategy = fetch_team_strategy(team_key)

    if strategy is None:
        st.error("Backend service unavailable or no data for this team.")
        return

    baseline_lap = strategy["baseline_pit_lap"]
    best_lap = strategy["optimal_pit_lap"]
    best_delta = strategy["expected_position_gain"]

    curve_df = pd.DataFrame(strategy["strategy_curve"])

    # Header
    st.markdown(
        f"""
        <div style="
            background-image:url('data:image/jpg;base64,{bg_base64}');
            background-size:cover;
            background-position:center;
            padding:90px;
            border-radius:28px;
            margin:40px 0;
            border:2px solid {accent_color};
        ">
            <h1 style="color:{accent_color};font-size:54px;">
                {team_name} Strategy Lab
            </h1>
            <p style="color:#e5e7eb;font-size:18px;max-width:900px;">
                Simulation-driven pit window optimization using
                machine-learning-based decision intelligence.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Summary
    st.markdown("## 🧠 Pit Window Optimization Summary")

    st.markdown(
        f"""
        **Baseline Pit Lap:** {baseline_lap}  
        **Optimal Pit Lap:** {best_lap}  

        🟢 **Expected Gain:** **+{best_delta:.2f} positions vs baseline**
        """
    )

    # Plot
    fig = px.line(
        curve_df,
        x="pit_lap",
        y="predicted_positions_gained",
        markers=True,
        title=f"Pit Lap vs Predicted Positions Gained — {team_name}"
    )

    fig.add_vline(
        x=best_lap,
        line_dash="dash",
        line_color=accent_color,
        annotation_text="Optimal Pit Window"
    )

    fig.update_layout(
        template="plotly_dark",
        height=520,
        xaxis_title="Pit Lap",
        yaxis_title="Predicted Positions Gained"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Interpretation
    st.markdown(
        """
### 📌 Strategy Interpretation

- Early pit stops lose track position  
- Late pit stops suffer tyre degradation  
- The model identifies a **sweet-spot pit window**
  where tyre offset, traffic, and race evolution
  maximize net positions gained.

This output represents **real decision-support intelligence**,
not a static visualization.
"""
    )

# =========================
# ROUTER
# =========================
if page == "home":
    render_home()

elif page == "mclaren":
    render_team_strategy(
        team_name="McLaren",
        team_key="mclaren",
        accent_color="#ff7f32",
        bg_base64=mclaren_base64
    )

elif page == "redbull":
    render_team_strategy(
        team_name="Red Bull Racing",
        team_key="red-bull",
        accent_color="#facc15",
        bg_base64=redbull_base64
    )
