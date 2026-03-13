import os
import numpy as np
import matplotlib.pyplot as plt
from coin import COIN


def set_model_parameters(model, param):
    """
    Setzt Modellparameter analog zum MATLAB-Helper.
    Nur Attribute setzen, wenn sie im Python-Objekt existieren.
    """
    names = [
        "sigma_process_noise",
        "prior_mean_retention",
        "prior_precision_retention",
        "prior_precision_drift",
        "sigma_motor_noise",
        "alpha_context",
        "rho_context",
        "alpha_cue",
    ]

    for name, value in zip(names, param):
        if hasattr(model, name):
            setattr(model, name, value)
        else:
            print(f"[Hinweis] Attribut '{name}' existiert im Python-COIN-Modell nicht und wurde übersprungen.")


def build_experiment_from_segments(segments, cues_are_zero_based=True):
    """
    Baut das Experiment analog zur MATLAB-Funktion.

    Jeder Segment-Dict braucht:
      - name
      - length
      - perturbation_type: 'constant' oder 'linear'
      - perturbation_params: {'value': ...} oder {'start': ..., 'end': ...}
      - cue
      - feedback: bool oder bool-array der Länge 'length'
    """
    true_perturbations = []
    cues_raw = []
    feedback_mask = []
    segment_info = []

    current_idx = 0  # Python: 0-basiert

    for i, seg in enumerate(segments):
        L = int(seg["length"])

        # Perturbation erzeugen
        ptype = seg["perturbation_type"].lower()
        if ptype == "constant":
            p = np.full(L, float(seg["perturbation_params"]["value"]))
        elif ptype == "linear":
            p = np.linspace(
                float(seg["perturbation_params"]["start"]),
                float(seg["perturbation_params"]["end"]),
                L,
                endpoint=True,
            )
        else:
            raise ValueError(f"Unbekannter perturbation_type in Segment {i}: {seg['perturbation_type']}")

        # Cue erzeugen
        c = np.full(L, int(seg["cue"]), dtype=int)

        # Feedback-Maske erzeugen
        fb = seg["feedback"]
        if isinstance(fb, (bool, np.bool_)):
            fb = np.full(L, bool(fb), dtype=bool)
        else:
            fb = np.asarray(fb, dtype=bool)
            if fb.shape != (L,):
                raise ValueError(
                    f"Segment {i}: feedback muss bool oder bool-Vektor der Länge {L} sein."
                )

        true_perturbations.append(p)
        cues_raw.append(c)
        feedback_mask.append(fb)

        segment_info.append(
            {
                "name": seg["name"],
                "start_idx": current_idx,
                "end_idx": current_idx + L - 1,
            }
        )

        current_idx += L

    true_perturbations = np.concatenate(true_perturbations)
    cues_raw = np.concatenate(cues_raw)
    feedback_mask = np.concatenate(feedback_mask)

    # Für COIN: kein Feedback = NaN
    coin_perturbations = true_perturbations.copy().astype(float)
    coin_perturbations[~feedback_mask] = np.nan

    # Achtung:
    # Dein bisheriger Python-Code nutzt 0/1-Cues. Deshalb standardmäßig so belassen.
    # Falls deine Python-COIN-Implementierung 1/2/3/... erwartet, hier +1 setzen.
    if cues_are_zero_based:
        cues_coin = cues_raw.copy()
    else:
        cues_coin = cues_raw + 1

    return {
        "true_perturbations": true_perturbations,
        "feedback_mask": feedback_mask,
        "coin_perturbations": coin_perturbations,
        "cues_raw": cues_raw,
        "cues_coin": cues_coin,
        "segment_info": segment_info,
    }


def add_segment_lines(ax, segment_info):
    for seg in segment_info[1:]:
        ax.axvline(seg["start_idx"], color="k", linestyle="--", linewidth=1.0)


def ensure_figures_dir(path="figures"):
    os.makedirs(path, exist_ok=True)

def squeeze_leading_run_dim(x):
    """
    Entfernt eine führende Run-Dimension der Länge 1:
      (1, T)    -> (T,)
      (1, T, K) -> (T, K)
    """
    x = np.asarray(x)
    if x.ndim >= 1 and x.shape[0] == 1:
        x = np.squeeze(x, axis=0)
    return x


def ensure_trial_by_context(x, T, name="array"):
    """
    Bringt Arrays robust auf Form (T, K).
    Erlaubt z.B.:
      (T, K)
      (K, T)  -> wird transponiert
      (1, T, K) -> (T, K)
    """
    x = squeeze_leading_run_dim(x)
    x = np.asarray(x)

    if x.ndim != 2:
        raise ValueError(f"{name} hat unerwartete Form: {x.shape}")

    if x.shape[0] == T:
        return x
    if x.shape[1] == T:
        return x.T

    raise ValueError(f"{name} kann nicht auf (T, K) gebracht werden: {x.shape}, T={T}")


def ensure_trial_vector(x, T, name="array"):
    """
    Bringt Arrays robust auf Form (T,).
    Erlaubt z.B.:
      (T,)
      (1, T) -> (T,)
      (T, 1) -> (T,)
    """
    x = squeeze_leading_run_dim(x)
    x = np.asarray(x)

    if x.ndim == 1:
        if x.shape[0] != T:
            raise ValueError(f"{name} hat Länge {x.shape[0]}, erwartet {T}")
        return x

    if x.ndim == 2 and 1 in x.shape:
        x = x.reshape(-1)
        if x.shape[0] != T:
            raise ValueError(f"{name} hat Länge {x.shape[0]}, erwartet {T}")
        return x

    raise ValueError(f"{name} hat unerwartete Form: {x.shape}")

def main():
    ensure_figures_dir("figures")
    np.random.seed(1)

    # ============================================================
    # 1) MODELL- UND PLOT-EINSTELLUNGEN
    # ============================================================
    cfg = {
        "retention_values": np.linspace(0.8, 1.0, 500),
        "drift_values": np.linspace(-0.1, 0.1, 500),
        "state_values": np.linspace(-1.5, 1.5, 500),
        "bias_values": np.linspace(-1.5, 1.5, 500),
        "state_feedback_values": np.linspace(-1.5, 1.5, 500),
        "runs": 5,
        "particles": 200,
        "plot_predicted_probabilities": True,
        "plot_state_given_context": True,
        "plot_average_state": True,
        "plot_responsibilities": True,
        "plot_state_feedback": True,
        "store": [
            "state_feedback",
            "motor_output",
            "responsibilities",
            "predicted_probabilities",
            "C",
            "context",
            "local_cue_matrix",
        ],
        "param": [
            0.0089,         # sigma_process_noise
            0.9425,         # prior_mean_retention
            837.1**2,       # prior_precision_retention
            1.2227e3**2,    # prior_precision_drift
            0.0182,         # sigma_motor_noise
            8.955,          # alpha_context
            0.2501,         # rho_context
            25,             # alpha_cue
        ],
        # Standard: Python-Code wie bisher mit 0/1-Cues
        "cues_are_zero_based": False,
    }

    # ============================================================
    # 2) EXPERIMENT ALS SEGMENTE DEFINIEREN
    # ============================================================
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
            "feedback": False,  # kompletter Block ohne Feedback
        },
    ]

    # Beispiel für partielles Feedback im letzten Segment:
    # segments[-1]["feedback"] = np.r_[np.ones(40, dtype=bool),
    #                                  np.zeros(40, dtype=bool),
    #                                  np.ones(40, dtype=bool)]

    # ============================================================
    # 3) EXPERIMENT BAUEN
    # ============================================================
    exp_data = build_experiment_from_segments(
        segments,
        cues_are_zero_based=cfg["cues_are_zero_based"],
    )

    # ============================================================
    # 4) COIN-OBJEKT ERZEUGEN UND KONFIGURIEREN
    # ============================================================
    coin_model = COIN(
        retention_values=cfg["retention_values"],
        drift_values=cfg["drift_values"],
        state_values=cfg["state_values"],
        bias_values=cfg["bias_values"],
        state_feedback_values=cfg["state_feedback_values"],
        store=cfg["store"],
        plot_predicted_probabilities=cfg["plot_predicted_probabilities"],
        plot_responsibilities=cfg["plot_responsibilities"],
        plot_state_given_context=cfg["plot_state_given_context"],
        plot_average_state=cfg["plot_average_state"],
        plot_state_feedback=cfg["plot_state_feedback"],
        runs=cfg["runs"],
    )

    set_model_parameters(coin_model, cfg["param"])

    coin_model.perturbations = exp_data["coin_perturbations"]  # NaN = kein Feedback
    coin_model.cues = exp_data["cues_coin"]

    # ============================================================
    # 5) SIMULATION
    # ============================================================
    output = coin_model.simulate_coin()

    # ============================================================
    # 6) STRUKTUR INSPEKTION
    # ============================================================
    print("Felder in output:")
    print(list(output.keys()))

    run0 = output["runs"][0]
    print("\nFelder in output['runs'][0]:")
    print(list(run0.keys()))

    if "plots" in output:
        print("\nFelder in output['plots']:")
        print(list(output["plots"].keys()))

    # ============================================================
    # 7) BASISZEITACHSE UND MARKER
    # ============================================================
    T = len(exp_data["coin_perturbations"])
    t = np.arange(T)
    last_segment_start = exp_data["segment_info"][-1]["start_idx"]

    # ============================================================
    # 8) PLOTS
    # ============================================================
    if "state_feedback" in run0:
        obs = np.asarray(run0["state_feedback"]).reshape(-1)
        true_fb = exp_data["true_perturbations"].reshape(-1)
        fb_mask = exp_data["feedback_mask"].reshape(-1)

        print("\nsize(run0['state_feedback']):", obs.shape)
        print("size(exp_data['feedback_mask']):", fb_mask.shape)
        print("Anzahl beobachteter Feedback-Trials laut Maske:", fb_mask.sum())
        print("Anzahl nicht-NaN in run0['state_feedback']:", np.sum(~np.isnan(obs)))
        print("Erste 10 state_feedback-Werte:", obs[:10])

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(t, true_fb, "k", linewidth=2, label="True perturbation")

        valid_obs = fb_mask & ~np.isnan(obs)
        ax.scatter(t[valid_obs], obs[valid_obs], s=12, label="Observed feedback")

        nofb = ~fb_mask
        if np.any(nofb):
            ax.scatter(t[nofb], true_fb[nofb], s=18, marker="x", label="No feedback")

        ax.axvline(last_segment_start, color="k", linestyle="--", linewidth=1.5)
        ax.set_xlabel("Time")
        ax.set_ylabel("State feedback")
        ax.set_title("Observations / feedback")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig("figures/observations_feedback.png", dpi=150)
        plt.close(fig)
    else:
        print("[Warnung] run0['state_feedback'] wurde nicht gefunden.")

    # 8.2 Predicted probabilities
    if "plots" in output and "predicted_probabilities" in output["plots"]:
        try:
            PP = ensure_trial_by_context(
                output["plots"]["predicted_probabilities"],
                T,
                name="predicted_probabilities",
            )

            fig, ax = plt.subplots(figsize=(8, 4))
            for k in range(PP.shape[1]):
                ax.plot(t, PP[:, k], linewidth=2, label=f"context {k}")

            add_segment_lines(ax, exp_data["segment_info"])
            ax.set_ylim(0, 1)
            ax.set_xlabel("Time")
            ax.set_ylabel("Predicted probability")
            ax.set_title("Predicted probabilities")
            ax.legend(frameon=False)
            fig.tight_layout()
            fig.savefig("figures/predicted_probabilities.png", dpi=150)
            plt.close(fig)
        except Exception as e:
            print(f"[Warnung] predicted_probabilities konnte nicht geplottet werden: {e}")
    else:
        print("[Warnung] output['plots']['predicted_probabilities'] wurde nicht gefunden.")

    # 8.3 State | context
    if "plots" in output and "state_given_context" in output["plots"]:
        SGC = np.asarray(output["plots"]["state_given_context"])
        print("\nSize of output['plots']['state_given_context']:", SGC.shape)

        if SGC.ndim == 2:
            if SGC.shape[0] != T and SGC.shape[1] == T:
                SGC = SGC.T

            fig, ax = plt.subplots(figsize=(8, 4))
            for k in range(SGC.shape[1]):
                ax.plot(t, SGC[:, k], linewidth=2, label=f"context {k}")

            add_segment_lines(ax, exp_data["segment_info"])
            ax.set_xlabel("Time")
            ax.set_ylabel("State | context")
            ax.set_title("State inference")
            ax.legend(frameon=False)
            fig.tight_layout()
            fig.savefig("figures/state_given_context.png", dpi=150)
            plt.close(fig)
        else:
            print("[Warnung] state_given_context ist nicht 2D; vermutlich Verteilung statt einfacher Linienplot.")
    else:
        print("[Warnung] output['plots']['state_given_context'] wurde nicht gefunden.")

    # 8.4 Novel context responsibility
    if "plots" in output and "novel_context_responsibility" in output["plots"]:
        try:
            NCR = ensure_trial_vector(
                output["plots"]["novel_context_responsibility"],
                T,
                name="novel_context_responsibility",
            )

            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(t, NCR, linewidth=2)
            add_segment_lines(ax, exp_data["segment_info"])
            ax.set_ylim(0, 1)
            ax.set_xlabel("Time")
            ax.set_ylabel("Novel context responsibility")
            ax.set_title("Memory creation")
            fig.tight_layout()
            fig.savefig("figures/novel_context_responsibility.png", dpi=150)
            plt.close(fig)
        except Exception as e:
            print(f"[Warnung] novel_context_responsibility konnte nicht geplottet werden: {e}")
    else:
        print("[Warnung] output['plots']['novel_context_responsibility'] wurde nicht gefunden.")

    # 8.5 Known context responsibilities
    if "plots" in output and "known_context_responsibilities" in output["plots"]:
        try:
            R = ensure_trial_by_context(
                output["plots"]["known_context_responsibilities"],
                T,
                name="known_context_responsibilities",
            )

            fig, ax = plt.subplots(figsize=(8, 4))
            for k in range(R.shape[1]):
                ax.plot(t, R[:, k], linewidth=2, label=f"context {k}")

            add_segment_lines(ax, exp_data["segment_info"])
            ax.set_ylim(0, 1)
            ax.set_xlabel("Time")
            ax.set_ylabel("Known context responsibility")
            ax.set_title("Memory updating")
            ax.legend(frameon=False)
            fig.tight_layout()
            fig.savefig("figures/known_context_responsibilities.png", dpi=150)
            plt.close(fig)
        except Exception as e:
            print(f"[Warnung] known_context_responsibilities konnte nicht geplottet werden: {e}")

    elif "responsibilities" in run0:
        try:
            R = np.asarray(run0["responsibilities"])

            # typischer Fallback aus run0: (K, particles, T)
            if R.ndim == 3 and R.shape[2] == T:
                R = np.nanmean(R, axis=1).T  # -> (T, K)
            else:
                R = ensure_trial_by_context(R, T, name="run0['responsibilities']")

            fig, ax = plt.subplots(figsize=(8, 4))
            for k in range(R.shape[1]):
                ax.plot(t, R[:, k], linewidth=2, label=f"context {k}")

            add_segment_lines(ax, exp_data["segment_info"])
            ax.set_ylim(0, 1)
            ax.set_xlabel("Time")
            ax.set_ylabel("Responsibilities")
            ax.set_title("Context responsibilities")
            ax.legend(frameon=False)
            fig.tight_layout()
            fig.savefig("figures/context_responsibilities.png", dpi=150)
            plt.close(fig)
        except Exception as e:
            print(f"[Warnung] run0['responsibilities'] konnte nicht geplottet werden: {e}")
    else:
        print("[Warnung] Keine bekannten context responsibilities gefunden.")

    # 8.6 Adaptation / mean state
    if "plots" in output and "average_state" in output["plots"]:
        try:
            mean_state = ensure_trial_vector(
                output["plots"]["average_state"],
                T,
                name="average_state",
            )

            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(t, mean_state, linewidth=2)
            add_segment_lines(ax, exp_data["segment_info"])
            ax.set_xlabel("Time")
            ax.set_ylabel("Average state")
            ax.set_title("Adaptation = mean state")
            fig.tight_layout()
            fig.savefig("figures/average_state.png", dpi=150)
            plt.close(fig)
        except Exception as e:
            print(f"[Warnung] average_state konnte nicht geplottet werden: {e}")

    elif "motor_output" in run0:
        mo = np.asarray(run0["motor_output"]).reshape(-1)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(t, mo, linewidth=2)
        add_segment_lines(ax, exp_data["segment_info"])
        ax.set_xlabel("Time")
        ax.set_ylabel("Motor output")
        ax.set_title("Adaptation via motor output")
        fig.tight_layout()
        fig.savefig("figures/motor_output.png", dpi=150)
        plt.close(fig)
    else:
        print("[Warnung] Weder output['plots']['average_state'] noch run0['motor_output'] gefunden.")

    

    # ============================================================
    # 9) OPTIONAL: NUMERISCHE INSPEKTION
    # ============================================================
    idx0 = np.arange(max(0, last_segment_start - 5), min(T, last_segment_start + 6))

    P = output.get("plots", {})

    if "mode_number_of_contexts" in P:
        try:
            mnc = ensure_trial_vector(P["mode_number_of_contexts"], T, name="mode_number_of_contexts")
            print("\nmode_number_of_contexts around last_segment_start:")
            print(mnc[idx0])
        except Exception as e:
            print(f"[Warnung] mode_number_of_contexts konnte nicht gelesen werden: {e}")

    if "novel_context_responsibility" in P:
        try:
            ncr = ensure_trial_vector(P["novel_context_responsibility"], T, name="novel_context_responsibility")
            print("\nnovel_context_responsibility around last_segment_start:")
            print(ncr[idx0])
        except Exception as e:
            print(f"[Warnung] novel_context_responsibility konnte nicht gelesen werden: {e}")

    if "predicted_probabilities" in P:
        try:
            pp = ensure_trial_by_context(P["predicted_probabilities"], T, name="predicted_probabilities")
            print("\npredicted_probabilities around last_segment_start:")
            print(pp[idx0, :])
        except Exception as e:
            print(f"[Warnung] predicted_probabilities konnte nicht gelesen werden: {e}")

    if "known_context_responsibilities" in P:
        try:
            kcr = ensure_trial_by_context(
                P["known_context_responsibilities"],
                T,
                name="known_context_responsibilities",
            )
            print("\nknown_context_responsibilities around last_segment_start:")
            print(kcr[idx0, :])
        except Exception as e:
            print(f"[Warnung] known_context_responsibilities konnte nicht gelesen werden: {e}")


if __name__ == "__main__":
    main()