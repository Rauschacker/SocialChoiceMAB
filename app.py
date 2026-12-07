import numpy as np
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="MAB for Social Choice", layout="wide")
st.title("Social Choice Bandit Simulator")

# Sidebar für Parameter
with st.sidebar:
    st.header("Simulations-Parameter")
    n_arms = st.slider("Anzahl Kandidaten (m)", min_value=3, max_value=8, value=4)
    horizon = st.slider("Zeithorizont (T)", min_value=100, max_value=2000, value=500, step=100)
    seed = st.number_input("Random Seed", value=42, step=1)

# Reproduzierbare Beispiel-Simulation (UCB auf Präferenz-Scores)
rng = np.random.default_rng(seed)
true_means = np.sort(rng.uniform(0.2, 0.9, size=n_arms))[::-1]  # Arm 0 ist Condorcet/Borda-Gewinner

counts = np.zeros(n_arms)
values = np.zeros(n_arms)
cumulative_regret = np.zeros(horizon)
total_regret = 0.0

for t in range(1, horizon + 1):
    if t <= n_arms:
        arm = t - 1
    else:
        ucb = values + np.sqrt(2 * np.log(t) / counts)
        arm = int(np.argmax(ucb))

    reward = rng.binomial(1, true_means[arm])
    counts[arm] += 1
    values[arm] += (reward - values[arm]) / counts[arm]

    total_regret += true_means[0] - true_means[arm]
    cumulative_regret[t - 1] = total_regret

# Layout in zwei Spalten
col1, col2 = st.columns([2, 1])

with col1:
    fig = px.line(
        x=np.arange(1, horizon + 1),
        y=cumulative_regret,
        labels={"x": "Runde t", "y": "Kumulativer Regret"},
        title="Cumulative Regret (UCB1)",
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Arm-Statistiken")
    st.dataframe(
        {
            "Kandidat": [f"Arm {i}" for i in range(n_arms)],
            "Wahre Qualität": np.round(true_means, 3),
            "Geschätzt": np.round(values, 3),
            "Ziehungen": counts.astype(int),
        },
        use_container_width=True,
    )