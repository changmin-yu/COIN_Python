import numpy as np
import matplotlib.pyplot as plt
from coin_two_dimensional import COIN


def run_model(pert, cues, seed=0):
    np.random.seed(seed)
    m = COIN(
        perturbations=pert,
        cues=cues,
        runs=1,
        max_cores=1,
        particles=50,
        max_contexts=5,
        store=[
            "predicted_probabilities",
            "responsibilities",
            "state_feedback",
            "motor_output",
            "cue_probabilities",   # WICHTIG für A)
        ],
    )
    return m.simulate_coin()


def main():
    # -----------------------------
    # Synthetic experiment
    # -----------------------------
    T = 80
    pert = np.zeros(T)
    pert[20:40] = 0.3
    pert[40:60] = -0.3
    pert[[10, 30, 50]] = np.nan  # channel trials

    # Cue A: 2 categories
    # Cue B: 2 categories
    cues = np.zeros((T, 2), dtype=int)
    # A und B unterschiedlich informativ
    cues[:, 0] = (np.arange(T) // 10) % 2
    cues[:, 1] = (np.arange(T) % 4) // 2


    # -----------------------------
    # A) Cue-likelihood sanity
    # -----------------------------
    print("\n=== A) Cue-likelihood sanity ===")
    S = run_model(pert, cues, seed=0)

    cue_like = S["runs"][0]["cue_probabilities"]  # (C+1, P, T)
    mean_cue_like = np.mean(cue_like, axis=1)    # mean over particles -> (C+1, T)

    print("Mean cue likelihood per context (first 10 trials):")
    print(mean_cue_like[:, :10])

    # -----------------------------
    # B) Behaviour vs perturbation
    # -----------------------------
    print("\n=== B) Behaviour vs perturbation ===")
    motor = S["runs"][0]["motor_output"]
    feedback = S["runs"][0]["state_feedback"]

    plt.figure(figsize=(10, 4))
    plt.plot(feedback, ".", label="state feedback")
    plt.plot(motor, "-", label="motor output")
    plt.axvspan(20, 40, color="green", alpha=0.2, label="+0.3 block")
    plt.axvspan(40, 60, color="red", alpha=0.2, label="-0.3 block")
    plt.legend()
    plt.title("Behaviour vs perturbation (with 2D cues)")
    plt.tight_layout()
    plt.savefig("figures/sanity_behaviour_2d.png")
    print("Saved: figures/sanity_behaviour_2d.png")

    # -----------------------------
    # C) Only A vs only B vs A*B
    # -----------------------------
    print("\n=== C) Only A vs Only B vs A*B ===")

    constA = int(np.min(cues[:, 0]))
    constB = int(np.min(cues[:, 1]))

    cues_A = np.zeros_like(cues)
    cues_A[:, 0] = cues[:, 0]      # A varies
    cues_A[:, 1] = constB          # B fixed but valid

    cues_B = np.zeros_like(cues)
    cues_B[:, 0] = constA          # A fixed but valid
    cues_B[:, 1] = cues[:, 1]      # B varies


    cues_AB = cues.copy()

    S_A = run_model(pert, cues_A, seed=0)
    S_B = run_model(pert, cues_B, seed=0)
    S_AB = run_model(pert, cues_AB, seed=0)

    pred_A = S_A["runs"][0]["predicted_probabilities"]
    pred_B = S_B["runs"][0]["predicted_probabilities"]
    pred_AB = S_AB["runs"][0]["predicted_probabilities"]

    # measure "concentration" = mean max probability over contexts
    conc_A = np.mean(np.max(pred_A, axis=0))
    conc_B = np.mean(np.max(pred_B, axis=0))
    conc_AB = np.mean(np.max(pred_AB, axis=0))

    print("Concentration (only A): ", conc_A)
    print("Concentration (only B): ", conc_B)
    print("Concentration (A*B):    ", conc_AB)

    plt.figure(figsize=(6, 4))
    plt.bar(["A only", "B only", "A*B"], [conc_A, conc_B, conc_AB])
    plt.ylabel("Mean max predicted probability")
    plt.title("Context concentration")
    plt.tight_layout()
    plt.savefig("figures/sanity_concentration_2d.png")
    print("Saved: figures/sanity_concentration_2d.png")

    print("\nDone sanity checks.")
    return S


if __name__ == "__main__":
    main()
