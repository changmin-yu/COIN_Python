import numpy as np
import matplotlib.pyplot as plt
from coin import COIN

def main():
    np.random.seed(1)

    # --- Model grids ---
    retention_values = np.linspace(0.8, 1, 500)
    drift_values = np.linspace(-0.1, 0.1, 500)
    state_values = np.linspace(-1.5, 1.5, 500)
    bias_values = np.linspace(-1.5, 1.5, 500)
    state_feedback_values = np.linspace(-1.5, 1.5, 500)

    store = [
        "state_feedback",
        "motor_output",
        "responsibilities",
        "predicted_probabilities",
        "C",
        "context",
        "local_cue_matrix",
    ]

    coin_model = COIN(
        retention_values=retention_values,
        drift_values=drift_values,
        state_values=state_values,
        bias_values=bias_values,
        state_feedback_values=state_feedback_values,
        store=store,
        plot_predicted_probabilities=True,
        plot_responsibilities=True,
        plot_state_given_context=True,
        #plot_global_cue_probabilities=True,
        # plot_local_cue_probabilities=True,
        #particles=1000, runs=3
    )

    # --- Segment-Längen ---
    L1, L2, L3, L4, L5, L6 = 60, 120, 60, 120, 60, 120   # Cup1, Cup2, Cup1, Cup3, Cup1, Sugar

    # --- "True" Feedback-Level ---
    cup1 = 0.0
    cup2 = 0.1
    cup3 = 0.4
    sugar = 0.4

    # --- Cup3 als Trend statt konstant ---
    # OPTION A (linear): von cup3_start nach cup3_end über L4 Trials
    cup3_start = cup3
    cup3_end   = 0.1   # Zielwert am Ende der Cup3-Phase (anpassen)
    cup3_trend_linear = np.linspace(cup3_start, cup3_end, L4, endpoint=True)

    # OPTION B (exponentiell): schneller Abfall am Anfang, dann flacher
    # cup3_start = cup3
    # cup3_end   = 0.7
    # tau        = 40.0  # Zeitkonstante: größer = langsamerer Abfall
    # tt = np.arange(L4)
    # cup3_trend_exp = cup3_end + (cup3_start - cup3_end) * np.exp(-tt / tau)

    perturbations = np.concatenate([
        np.full(L1, cup1),
        cup3_trend_linear,   # <-- aktiv: OPTION A (linear)
        # cup3_trend_exp,     # <-- aktivieren und obige Zeile auskommentieren für OPTION B (exp)
        np.full(L1, cup1)

    ])

    # cues als Integer (0/1 ist am robustesten)
    cues = np.concatenate([
        np.zeros(L1 + L2 + L3 + L4 + L5, dtype=int),  # sensory cue 1
        np.ones(L6, dtype=int),                       # sensory cue 2
    ])

    coin_model.perturbations = perturbations
    coin_model.cues = cues

    output = coin_model.simulate_coin()

    # --- Debug-Plot: P(cue=cid | context k) ---
    run0 = output["runs"][0]
    

    coin_model.plot_adaptation_and_context_colored_feedback(
        output,
        run=0,
        filename="figures/adaptation_context_colored_feedback.png",
    )

    return output

if __name__ == "__main__":
    main()