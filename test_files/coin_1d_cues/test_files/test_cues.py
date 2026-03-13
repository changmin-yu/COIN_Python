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
        plot_average_state=True, 
        plot_state_feedback=True
        #plot_global_cue_probabilities=True,
        # plot_local_cue_probabilities=True,
        # particles=1000, runs=3
    )

    # --- Segment-Längen ---
    L1, L2, L3, L4, L5, L6 = 60, 120, 60, 120, 60, 120   # Cup1, Cup2, Cup1, Cup3, Cup1, Sugar

    # --- "True" Feedback-Level ---
    cup1 = 0.0
    cup2 = 0.1
    cup3 = 1.0
    sugar = 0.1

    # --- Cup3 als Trend statt konstant ---
    # OPTION A (linear): von cup3_start nach cup3_end über L4 Trials
    cup3_start = cup3
    cup3_end   = 0.7   # Zielwert am Ende der Cup3-Phase (anpassen)
    cup3_trend_linear = np.linspace(cup3_start, cup3_end, L4, endpoint=True)

    # OPTION B (exponentiell): schneller Abfall am Anfang, dann flacher
    # cup3_start = cup3
    # cup3_end   = 0.7
    # tau        = 40.0  # Zeitkonstante: größer = langsamerer Abfall
    # tt = np.arange(L4)
    # cup3_trend_exp = cup3_end + (cup3_start - cup3_end) * np.exp(-tt / tau)

    perturbations = np.concatenate([
        np.full(L1, cup1),
        np.full(L2, cup2),
        np.full(L3, cup1),

        cup3_trend_linear,   # <-- aktiv: OPTION A (linear)
        # cup3_trend_exp,     # <-- aktivieren und obige Zeile auskommentieren für OPTION B (exp)

        np.full(L5, cup1),
        np.full(L6, sugar),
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
    LCM = np.asarray(run0["local_cue_matrix"])  # (max_ctx+1, n_cues, particles, T)

    T = LCM.shape[-1]
    t = np.arange(T)
    t0 = L1 + L2 + L3 + L4 + L5  # Sugar-Start

    print("unique cues after check:", np.unique(coin_model.cues, return_counts=True))
    cue_id = int(coin_model.cues[t0])
    print("using cue_id (Sugar cue):", cue_id)

    if "plots" in output and "mode_number_of_contexts" in output["plots"]:
        mnc = np.asarray(output.get("plots", {}).get("mode_number_of_contexts", np.full(T, 2))).astype(int)
        K = int(np.nanmax(mnc))
    else:
        K = 2

    for cid in np.unique(coin_model.cues):
        cid = int(cid)
        p_ctx_all = np.nanmean(LCM[:K, cid, :, :], axis=1)  # (K, T)

        plt.figure(figsize=(7, 3))
        for k in range(K):
            plt.plot(np.arange(T), p_ctx_all[k], label=f"context {k}")
        plt.axvline(t0, linewidth=2)
        plt.ylim(-0.05, 1.05)
        plt.xlabel("trial")
        plt.ylabel(f"P(cue={cid} | context k)")
        plt.title(f"cue id = {cid}")
        plt.legend(frameon=False)
        plt.tight_layout()
        plt.savefig(f"figures/debug_local_cue_prob_ctx_cue{cid}.png", dpi=150)
        plt.close()

    for tt in range(t0 - 3, t0 + 6):
        Kt = max(1, int(mnc[tt]))
        p = np.nanmean(LCM[:Kt, cue_id, :, tt], axis=1)
        print(f"t={tt:3d}  K={Kt}  P(cue={cue_id}|k)={np.round(p, 4)}")

    # --- Paper-like observation plot ---
    t = np.arange(len(perturbations))

    plt.figure(figsize=(7, 3.5))
    plt.plot(t, perturbations, "k", linewidth=3, label="true feedback (perturbations)")
    plt.scatter(t, run0["state_feedback"], s=10, alpha=0.6, label="observations (state_feedback)")
    plt.xlabel("Time")
    plt.ylabel("State feedback")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig("figures/observations_like_paper.png", dpi=150)

    coin_model.plot_adaptation_and_context_colored_feedback(
        output,
        run=0,
        filename="figures/adaptation_context_colored_feedback.png",
    )

    P = output["plots"]
    print("mode K around t0:", P["mode_number_of_contexts"][t0-5:t0+6])
    print("novel resp around t0:", P["novel_context_responsibility"][t0-5:t0+6])
    print("pred prob around t0:\n", P["predicted_probabilities"][t0-5:t0+6, :])

    return output

if __name__ == "__main__":
    main()