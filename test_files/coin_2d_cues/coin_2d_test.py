import numpy as np
import matplotlib.pyplot as plt
from coin_two_dimensional import COIN

def build_block_design(n1=60, n2=60, n3=80, seed=0, block3=(1,0)):
    rng = np.random.default_rng(seed)
    T = n1 + n2 + n3

    cues = np.zeros((T, 2), dtype=int)

    # Block 1: (0,0)
    cues[:n1, :] = (0, 0)

    # Block 2: (1,1)
    cues[n1:n1+n2, :] = (1, 1)

    # Block 3: konstant
    cues[n1+n2:, :] = block3  # (1,0) oder (0,1)

    pert = np.zeros(T)
    pert[:n1] = +0.3
    pert[n1:n1+n2] = -0.3
    pert[n1+n2:] = 0.0

    channel_idx = rng.choice(np.arange(T), size=max(1, T//40), replace=False)
    pert[channel_idx] = np.nan

    return pert, cues, (n1, n2, n3)


def run_coin(pert, cues, seed=0, fig_dir="figures/AB_plots/", make_plots=True):
    np.random.seed(seed)

    state_values = np.linspace(-1.5, 1.5, 401)

    store = [
        "state_feedback",
        "motor_output",
        "predicted_probabilities",
        "responsibilities",
    ]

    m = COIN(
        perturbations=pert,
        cues=cues,
        runs=1,
        max_cores=1,
        particles=80,
        max_contexts=8,
        store=store,

        plot_state_given_context=make_plots,
        plot_predicted_probabilities=make_plots,
        plot_responsibilities=make_plots,

        state_values=state_values,
        fig_dir=fig_dir,

        gamma_cue=5.0,
        alpha_cue=2.0,
    )
    return m.simulate_coin()





def concentration_over_time(pred):
    # pred shape: (C+1, P, T)
    # concentration per trial: mean over particles of max over contexts
    return np.mean(np.max(pred, axis=0), axis=0)  # (T,)

def main():
    pert, cues, (n1, n2, n3) = build_block_design(n1=60, n2=60, n3=80, seed=1)
    T = len(pert)

    # 3 cue conditions:
    cues_A = cues.copy()
    cues_A[:, 1] = 0

    cues_B = cues.copy()
    cues_B[:, 0] = 0

    cues_AB = cues.copy()

    S_A  = run_coin(pert, cues_A,  seed=0)
    S_B  = run_coin(pert, cues_B,  seed=0)
    S_AB = run_coin(pert, cues_AB, seed=0, plot_cues=True)

    pred_A  = S_A["runs"][0]["predicted_probabilities"]
    pred_B  = S_B["runs"][0]["predicted_probabilities"]
    pred_AB = S_AB["runs"][0]["predicted_probabilities"]

    concA  = concentration_over_time(pred_A)
    concB  = concentration_over_time(pred_B)
    concAB = concentration_over_time(pred_AB)

    # --- Plot 1: behaviour vs perturbation (for AB) ---
    motor = S_AB["runs"][0]["motor_output"]
    feedback = S_AB["runs"][0]["state_feedback"]

    plt.figure(figsize=(12,4))
    plt.plot(feedback, ".", label="state feedback")
    plt.plot(motor, "-", label="motor output")
    plt.axvspan(0, n1, color="green", alpha=0.15, label="Block (0,0)")
    plt.axvspan(n1, n1+n2, color="red", alpha=0.12, label="Block (1,1)")
    plt.axvspan(n1+n2, T, color="blue", alpha=0.08, label="Mixed (1,0)/(0,1)")
    plt.legend()
    plt.title("Behaviour vs perturbation (A*B)")
    plt.tight_layout()
    plt.savefig("figures/block_behaviour_AB.png")
    print("Saved: figures/block_behaviour_AB.png")

    # --- Plot 2: concentration over time (THIS is the plot you want!) ---
    plt.figure(figsize=(12,4))
    plt.plot(concA,  label="A only")
    plt.plot(concB,  label="B only")
    plt.plot(concAB, label="A*B")
    plt.axvline(n1, color="k", linewidth=1)
    plt.axvline(n1+n2, color="k", linewidth=1)
    plt.ylim(0, 1.05)
    plt.title("Context concentration over time")
    plt.ylabel("mean_p(max_context_prob)")
    plt.xlabel("trial")
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/block_concentration_over_time.png")
    print("Saved: figures/block_concentration_over_time.png")

    # --- Plot 3: your old bar-plot, but safe (no NaNs) ---
    barA  = float(np.nanmean(concA))
    barB  = float(np.nanmean(concB))
    barAB = float(np.nanmean(concAB))

    plt.figure(figsize=(6,4))
    plt.bar(["A only", "B only", "A*B"], [barA, barB, barAB])
    plt.ylim(0, 1.05)
    plt.title("Mean concentration (whole experiment)")
    plt.ylabel("mean_p(max_context_prob)")
    plt.tight_layout()
    plt.savefig("figures/block_concentration_bar.png")
    print("Saved: figures/block_concentration_bar.png")

    print("\nMean concentration:")
    print("A only:", barA)
    print("B only:", barB)
    print("A*B:  ", barAB)

if __name__ == "__main__":
    main()
