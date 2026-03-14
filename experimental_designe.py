import os
from typing import List, Dict, Any

import numpy as np
import matplotlib.pyplot as plt

from coin import COIN


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def build_experiment_from_segments(
    segments: List[Dict[str, Any]],
    cues_are_zero_based: bool = True,
) -> Dict[str, Any]:
    """
    Baut das Experiment aus Segmenten auf.

    Jeder Segment-Dict benötigt:
      - name
      - length
      - perturbation_type: 'constant' oder 'linear'
      - perturbation_params
      - cue
      - feedback: bool oder bool-array der Länge 'length'
    """
    true_perturbations = []
    cues_raw = []
    feedback_mask = []
    segment_info = []

    start = 0
    for i, seg in enumerate(segments):
        length = int(seg["length"])
        ptype = str(seg["perturbation_type"]).lower()

        if ptype == "constant":
            perturbation = np.full(length, float(seg["perturbation_params"]["value"]))
        elif ptype == "linear":
            perturbation = np.linspace(
                float(seg["perturbation_params"]["start"]),
                float(seg["perturbation_params"]["end"]),
                length,
                endpoint=True,
            )
        else:
            raise ValueError(
                f"Unbekannter perturbation_type in Segment {i}: {seg['perturbation_type']}"
            )

        cue = np.full(length, int(seg["cue"]), dtype=int)

        feedback = seg["feedback"]
        if isinstance(feedback, (bool, np.bool_)):
            feedback = np.full(length, bool(feedback), dtype=bool)
        else:
            feedback = np.asarray(feedback, dtype=bool)
            if feedback.shape != (length,):
                raise ValueError(
                    f"Segment {i}: feedback muss bool oder bool-Vektor der Länge {length} sein."
                )

        true_perturbations.append(perturbation)
        cues_raw.append(cue)
        feedback_mask.append(feedback)

        segment_info.append(
            {
                "name": seg["name"],
                "start_idx": start,
                "end_idx": start + length - 1,
            }
        )
        start += length

    true_perturbations = np.concatenate(true_perturbations)
    cues_raw = np.concatenate(cues_raw)
    feedback_mask = np.concatenate(feedback_mask)

    coin_perturbations = true_perturbations.astype(float).copy()
    coin_perturbations[~feedback_mask] = np.nan

    cues_coin = cues_raw.copy() if cues_are_zero_based else cues_raw + 1

    return {
        "true_perturbations": true_perturbations,
        "feedback_mask": feedback_mask,
        "coin_perturbations": coin_perturbations,
        "cues_raw": cues_raw,
        "cues_coin": cues_coin,
        "segment_info": segment_info,
    }


def plot_observations(
    exp_data: Dict[str, Any],
    run_data: Dict[str, Any],
    fig_dir: str,
    filename: str = "observations_feedback.png",
) -> None:
    """
    Zusätzlicher Plot, der nicht direkt durch COIN.generate_figures() abgedeckt ist:
    True perturbation + tatsächlich beobachtetes Feedback.
    """
    if "state_feedback" not in run_data:
        print("[Warnung] run_data['state_feedback'] nicht vorhanden.")
        return

    true_fb = np.asarray(exp_data["true_perturbations"]).reshape(-1)
    feedback_mask = np.asarray(exp_data["feedback_mask"]).reshape(-1)
    observed_fb = np.asarray(run_data["state_feedback"]).reshape(-1)

    T = true_fb.size
    t = np.arange(T)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, true_fb, color="k", linewidth=2, label="True perturbation")

    valid_obs = feedback_mask & np.isfinite(observed_fb)
    if np.any(valid_obs):
        ax.scatter(t[valid_obs], observed_fb[valid_obs], s=12, label="Observed feedback")

    no_feedback = ~feedback_mask
    if np.any(no_feedback):
        ax.scatter(
            t[no_feedback],
            true_fb[no_feedback],
            s=18,
            marker="x",
            label="No feedback",
        )

    for seg in exp_data["segment_info"][1:]:
        ax.axvline(seg["start_idx"], color="k", linestyle="--", linewidth=1.0)

    ax.set_xlabel("Time")
    ax.set_ylabel("State feedback")
    ax.set_title("Observations / feedback")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, filename), dpi=150)
    plt.close(fig)

#################################################
# 1)
#################################################
def main() -> None:
    np.random.seed(1)
    fig_dir = "figures"
    ensure_dir(fig_dir)

    segments = [
        {
            "name": "baseline_1",
            "length": 60,
            "perturbation_type": "constant",
            "perturbation_params": {"value": 0.0},
            "cue": 0,
            "feedback": True,
        },
        {
            "name": "cup2",
            "length": 120,
            "perturbation_type": "constant",
            "perturbation_params": {"value": 0.1},
            "cue": 0,
            "feedback": True,
        },
        {
            "name": "washout_1",
            "length": 60,
            "perturbation_type": "constant",
            "perturbation_params": {"value": 0.0},
            "cue": 0,
            "feedback": True,
        },
        {
            "name": "cup3_trend",
            "length": 120,
            "perturbation_type": "linear",
            "perturbation_params": {"start": 1.0, "end": 0.7},
            "cue": 0,
            "feedback": True,
        },
        {
            "name": "washout_2",
            "length": 60,
            "perturbation_type": "constant",
            "perturbation_params": {"value": 0.0},
            "cue": 0,
            "feedback": True,
        },
        {
            "name": "sugar",
            "length": 120,
            "perturbation_type": "constant",
            "perturbation_params": {"value": 0.1},
            "cue": 1,
            "feedback": False,
        },
    ]

    exp_data = build_experiment_from_segments(
        segments,
        cues_are_zero_based=False,
    )

#################################################
# 2)
#################################################

    coin_model = COIN(
        sigma_process_noise=0.0089,
        sigma_sensory_noise=0.03,
        sigma_motor_noise=0.0382,
        prior_mean_retention=0.9425,
        prior_precision_retention=837.1**2,
        prior_precision_drift=1.2227e3**2,
        gamma_context=0.1,
        alpha_context=8.955,
        rho_context=0.2501,
        gamma_cue=0.1,
        alpha_cue=25,
        infer_bias=False,
        perturbations=exp_data["coin_perturbations"],
        cues=exp_data["cues_coin"],
        runs=5,
        particles=200,
        fig_dir=fig_dir,
        retention_values=np.linspace(0.8, 1.0, 500),
        drift_values=np.linspace(-0.1, 0.1, 500),
        state_values=np.linspace(-1.5, 1.5, 500),
        bias_values=np.linspace(-1.5, 1.5, 500),
        state_feedback_values=np.linspace(-1.5, 1.5, 500),
        store=[
            "state_feedback",
            "motor_output",
        ],
        plot_predicted_probabilities=True,
        plot_state_given_context=True,
        plot_average_state=False,
        plot_responsibilities=True,
        plot_state_feedback=True,
        plot_state=True
    )

    output = coin_model.simulate_coin()

    # Zusätzlicher Plot außerhalb der Standard-COIN-Plots
    plot_observations(exp_data, output["runs"][0], fig_dir)


if __name__ == "__main__":
    main()