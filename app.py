import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import Ridge

# Basic setup for the Streamlit dashboard layout
st.set_page_config(page_title="Bristol Transport Decarbonization Suite", layout="wide")

# Loading the cleaned data and training the Ridge model from our notebook
@st.cache_data
def load_and_train():
    # Reading the final dataset Ritu prepared
    df = pd.read_csv('Master_Modeling_Data_Final.csv')
    df = df[df['Year'] != 2020]  # Skipping 2020 because the COVID data was an outlier
    
    # We decided to use these 8 features to keep the model steady
    features = [
        'Domestic', 'Industry_Business', 'PETROL', 'DIESEL', 
        'Green_Transition', 'Cycling_Percentage', 
        'Mid-year Population (thousands)', 'Other local bus'
    ]
    
    X = df[features]
    y = df['Territorial emissions (kt CO2e)']
    
    # Using Ridge regression with alpha=500 to prevent overfitting
    model = Ridge(alpha=500.0)
    model.fit(X, y)
    
    return df, model, features

# Initializing the model and base statistics
df_hist, model, feature_names = load_and_train()
latest_actuals = df_hist.iloc[-1]
total_ice_baseline = latest_actuals['PETROL'] + latest_actuals['DIESEL']
baseline_2005 = df_hist[df_hist['Year'] == 2005]['Territorial emissions (kt CO2e)'].values[0]

# Sidebar section for the strategy presets and inputs
st.sidebar.title("Regional Strategy Presets")

# This function updates the sliders automatically when a city framework is picked
def apply_preset_callback():
    selection = st.session_state.framework_selector
    if selection == "Greater Manchester: Bee Network":
        st.session_state.cycling, st.session_state.pt_share, st.session_state.ev_share = 12.0, 45.0, 25.0
    elif selection == "Birmingham: CAZ Framework":
        st.session_state.cycling, st.session_state.pt_share, st.session_state.ev_share = 10.0, 30.0, 45.0
    elif selection == "Nottingham: WPL Strategy":
        st.session_state.cycling, st.session_state.pt_share, st.session_state.ev_share = 22.0, 25.0, 30.0
    elif selection == "London: ULEZ Expansion":
        st.session_state.cycling, st.session_state.pt_share, st.session_state.ev_share = 18.0, 35.0, 47.0

# Dropdown menu to select a regional framework to compare against
framework = st.sidebar.selectbox(
    "Select Comparison Framework:",
    ("Custom Baseline", 
     "Greater Manchester: Bee Network", 
     "Birmingham: CAZ Framework", 
     "Nottingham: WPL Strategy", 
     "London: ULEZ Expansion"),
    key="framework_selector",
    on_change=apply_preset_callback 
)

# Using session state so the slider values don't reset on every click
if 'cycling' not in st.session_state:
    st.session_state.cycling = 15.0
if 'pt_share' not in st.session_state:
    st.session_state.pt_share = 25.0
if 'ev_share' not in st.session_state:
    st.session_state.ev_share = 20.0

# Balancing logic: making sure the transport shares always add up to 100% total
def update_shares(changed_key):
    total_other = 100 - st.session_state[changed_key]
    current_others = sum([st.session_state[k] for k in ['cycling', 'pt_share', 'ev_share'] if k != changed_key])
    
    if current_others > 0:
        for k in ['cycling', 'pt_share', 'ev_share']:
            if k != changed_key:
                st.session_state[k] = (st.session_state[k] / current_others) * total_other
    else:
        for k in ['cycling', 'pt_share', 'ev_share']:
            if k != changed_key:
                st.session_state[k] = total_other / 2

# Main sliders for population growth and transport mode shifts
pop_val = st.sidebar.slider("Projected Population (thousands)", 450, 600, 485)
st.sidebar.markdown("---")

active_travel = st.sidebar.slider("Cycling Share (%)", 0.0, 100.0, key='cycling', on_change=update_shares, args=('cycling',))
pt_share = st.sidebar.slider("Public Transport Share (%)", 0.0, 100.0, key='pt_share', on_change=update_shares, args=('pt_share',))
ev_share = st.sidebar.slider("EV Fleet Share (%)", 0.0, 100.0, key='ev_share', on_change=update_shares, args=('ev_share',))

# Figuring out how many ICE cars are left based on the shares we picked
ice_share = max(0.0, 100.0 - (active_travel + pt_share + ev_share))
residual_vehicles = int(total_ice_baseline * (ice_share / 100))
st.sidebar.markdown(f"**Residual ICE Vehicles**")
st.sidebar.title(f"{residual_vehicles:,}")

# Calculating the 2030 scenario results using the model prediction
# Converting % from sliders into the specific units the model was trained on
bus_index_mapped = (pt_share / 25.0) * 100 

baseline_2030 = {
    'Domestic': latest_actuals['Domestic'] * 0.6, # Assuming 40% efficiency gains elsewhere
    'Industry_Business': latest_actuals['Industry_Business'] * 0.6,
    'Mid-year Population (thousands)': pop_val, 
    'PETROL': latest_actuals['PETROL'] * (ice_share / 100),
    'DIESEL': latest_actuals['DIESEL'] * (ice_share / 100),
    'Green_Transition': latest_actuals['Green_Transition'] + (latest_actuals['PETROL'] * (ev_share / 100)),
    'Cycling_Percentage': active_travel,
    'Other local bus': bus_index_mapped
}

# Getting the final prediction from the Ridge model
input_df = pd.DataFrame([baseline_2030])[feature_names]
prediction_2030 = model.predict(input_df)[0]
reduction_pct = ((baseline_2005 - prediction_2030) / baseline_2005) * 100

# Setting up the main dashboard metrics display
st.title("Bristol Transport Decarbonization Suite 🌿")
st.markdown(f"**Selected Strategy:** {framework} (Ridge Alpha=500)")

col1, col2, col3 = st.columns(3)
col1.metric("2030 Carbon Forecast", f"{prediction_2030:.1f} kt", f"-{latest_actuals['Territorial emissions (kt CO2e)'] - prediction_2030:.1f} kt")
col2.metric("Net Zero Progress", f"{reduction_pct:.1f}%", delta="Target: 45.1%")
col3.metric("ICE Fleet Reduction", f"{100 - ice_share:.1f}%")

# Tabs for the visualization charts
tab1, tab2 = st.tabs(["Emission Pathway", "Regional Benchmarking"])

with tab1:
    # Plotting the historical trend against our 2030 projection
    fig_pathway = go.Figure()
    fig_pathway.add_trace(go.Scatter(x=df_hist['Year'], y=df_hist['Territorial emissions (kt CO2e)'], name='Historical Actuals', line=dict(color='royalblue', width=4)))
    fig_pathway.add_trace(go.Scatter(x=[df_hist['Year'].max(), 2030], y=[latest_actuals['Territorial emissions (kt CO2e)'], prediction_2030], name='Ridge Projection', line=dict(color='seagreen', dash='dot', width=4)))
    fig_pathway.update_layout(title="Emission Projection Pathway", xaxis_title="Year", yaxis_title="kt CO2e")
    st.plotly_chart(fig_pathway, use_container_width=True)

with tab2:
    # Bar chart to see how we compare with other UK city frameworks
    benchmarks = {
        "Current Scenario": reduction_pct, 
        "London ULEZ": 47.0, 
        "Nottingham WPL": 36.5,
        "Manchester Bee": 42.5, 
        "Birmingham CAZ": 38.0
    }
    
    fig_bench = go.Figure(go.Bar(
        x=list(benchmarks.keys()), 
        y=list(benchmarks.values()), 
        marker_color=['#0052CC', '#1ABC9C', '#F39C12', '#F1948A', '#FF2D00'] 
    ))
    
    fig_bench.update_layout(
        title="Regional Performance Index (% Reduction vs 2005)", 
        yaxis_title="Reduction %",
        xaxis_title="Strategy Framework"
    )
    st.plotly_chart(fig_bench, use_container_width=True)