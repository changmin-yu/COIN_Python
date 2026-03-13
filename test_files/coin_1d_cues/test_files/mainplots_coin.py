import numpy as np
from coin import COIN

retention_values = np.linspace(0.8, 1.0, 500)
drift_values = np.linspace(-0.1, 0.1, 500)
state_values = np.linspace(-1.5, 1.5, 500)
bias_values = np.linspace(-1.5, 1.5, 500)
state_feedback_values = np.linspace(-1.5, 1.5, 500)

perturbations = np.concatenate([
    np.zeros((50,)),
    np.ones((125,)),
    -np.ones((15,)),
    np.ones((150,)) * np.nan,
])

# cues unbedingt int und mit erstem Cue=0 starten lassen
cues = np.concatenate([
    np.zeros((50,), dtype=int),
    np.zeros((125,), dtype=int),
    np.ones((15,), dtype=int),
    np.ones((150,), dtype=int),
])

coin_model = COIN(
    retention_values=retention_values,
    drift_values=drift_values,
    state_values=state_values,
    bias_values=bias_values,
    state_feedback_values=state_feedback_values,
    cues=cues,
    plot_predicted_probabilities=True,   # -> f
    plot_state_given_context=True,       # -> d (als Dichte/Heatmap)
    plot_average_state=True,             # -> e (mean state)
    plot_responsibilities=True,          # optional
    sample_crf_stirling=True,
)

coin_model.perturbations = perturbations

S = coin_model.simulate_coin()
P = S["plots"]
print("known max:", np.max(P["known_context_responsibilities"]))
print("novel max:", np.max(P["novel_context_responsibility"]))
# erzeugt PNGs in figures/ : predicted_probabilities.png, state_given_contexts.png, average_state.png, responsibilities.png