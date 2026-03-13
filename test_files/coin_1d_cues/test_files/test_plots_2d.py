import numpy as np
import matplotlib.pyplot as plt
from coin_two_dimensional import COIN

# Beispiel: 200 Trials
T = 200

# Perturbations (mit ein paar channel trials)
pert = np.zeros(T, dtype=float)
pert[50:100] = 1.0
pert[100:150] = -1.0
pert[[10, 40, 80, 120, 160]] = np.nan  # channel trials

# 2D cues: (T,2)
cues_a = np.zeros(T, dtype=int)
cues_b = np.zeros(T, dtype=int)
cues_a[50:] = 1
cues_b[100:] = 1
cues = np.stack([cues_a, cues_b], axis=1)

model = COIN(
    perturbations=pert,
    cues=cues,
    runs=3,
    particles=50,
    max_contexts=6,
    max_cores=1,
    fig_dir="fig_test",

    # evaluation grids (für heatmaps nötig)
    state_values=np.linspace(-2, 2, 201),
    retention_values=np.linspace(0.8, 1.0, 201),
    drift_values=np.linspace(-0.2, 0.2, 201),
    bias_values=np.linspace(-1, 1, 201),
    state_feedback_values=np.linspace(-2, 2, 201),

    # plots
    plot_state_given_context=True,
    plot_predicted_probabilities=True,
    plot_responsibilities=True,
    plot_stationary_probabilities=True,
    plot_global_transition_probabilities=True,
    plot_local_transition_probabilities=True,
    plot_global_cue_probabilities=True,
    plot_local_cue_probabilities=True,
    plot_state=True,
    plot_average_state=True,
)

S = model.simulate_coin()
print("Figures saved in:", model.fig_dir)
