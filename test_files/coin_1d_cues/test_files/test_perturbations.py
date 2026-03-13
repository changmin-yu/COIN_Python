import numpy as np
import matplotlib.pyplot as plt

from coin import COIN


def assert_probs_sum_to_one(arr, name="probs", atol=1e-6):
    """
    Robuster Check:
    Sucht eine Achse, entlang der Wahrscheinlichkeiten zu 1 summieren.
    (Nützlich, wenn die genaue Array-Form noch unklar ist.)
    """
    a = np.asarray(arr)

    if a.ndim < 2:
        raise AssertionError(f"{name}: erwartet >=2D, shape={a.shape}")

    found = False
    for ax in range(a.ndim):
        s = np.sum(a, axis=ax)
        if np.all(np.isfinite(s)) and np.allclose(s, 1.0, atol=atol):
            found = True
            break

    if not found:
        raise AssertionError(
            f"{name}: keine Achse gefunden, entlang der sich Werte auf ~1 summieren (shape={a.shape})"
        )


def main():
    np.random.seed(1)  # Reproduzierbarkeit

    retention_values = np.linspace(0.8, 1, 500, endpoint=True)
    drift_values = np.linspace(-0.1, 0.1, 500, endpoint=True)
    state_values = np.linspace(-1.5, 1.5, 500, endpoint=True)
    bias_values = np.linspace(-1.5, 1.5, 500, endpoint=True)
    state_feedback_values = np.linspace(-1.5, 1.5, 500, endpoint=True)

    # Dein store + zusätzliche Felder für Debug/Checks
    store = [
        "state_feedback",
        "motor_output",
        "responsibilities",
        "predicted_probabilities",  # zusätzlich für Normierungscheck
        "C",                        # zusätzlich für Kontextanzahl-Check
    ]

    coin_model = COIN(
        retention_values=retention_values,
        drift_values=drift_values,
        state_values=state_values,
        bias_values=bias_values,
        state_feedback_values=state_feedback_values,
        store=store,
        sample_crf_stirling=True,
        plot_state_given_context=True,
        plot_predicted_probabilities=True,
        plot_responsibilities=True,
        plot_state_feedback=True,
        plot_state_given_cstar1=True
    )

    coin_model.perturbations = np.concatenate([
        np.zeros((50,)),
        np.ones((70,)) * 0.1,
        np.zeros((50,)),
        np.ones((70,)),
        np.zeros((20,)),
        np.ones((150,)) * np.nan,   # Channel-Trials
    ])

    output = coin_model.simulate_coin()
    run0 = output["runs"][0]

    coin_model.plot_adaptation_and_context_colored_feedback(
        output,
        run=0,
        filename="figures/adaptation_context_colored_feedback_simple.png",)

    # -------------------------
    # Checks (analog zu deinem Flow)
    # -------------------------
    perturb = np.asarray(coin_model.perturbations)
    channel_mask = np.isnan(perturb)  # True bei Channel-Trials
    non_channel_mask = ~channel_mask

    # 1) motor_output: keine NaN/Inf außerhalb Channel-Trials
    motor_output = np.asarray(run0["motor_output"])
    if motor_output.shape[0] != perturb.shape[0]:
        raise AssertionError(
            f"motor_output Länge passt nicht zu perturbations: "
            f"{motor_output.shape[0]} vs {perturb.shape[0]}"
        )
    if not np.all(np.isfinite(motor_output[non_channel_mask])):
        bad_idx = np.where(~np.isfinite(motor_output) & non_channel_mask)[0][:10]
        raise AssertionError(f"motor_output enthält NaN/Inf außerhalb Channel-Trials, z.B. an {bad_idx}")

    # 2) state_feedback: oft ebenfalls nur außerhalb Channel-Trials sinnvoll zu prüfen
    state_feedback = np.asarray(run0["state_feedback"])
    if state_feedback.shape[0] == perturb.shape[0]:
        if not np.all(np.isfinite(state_feedback[non_channel_mask])):
            bad_idx = np.where(~np.isfinite(state_feedback) & non_channel_mask)[0][:10]
            raise AssertionError(f"state_feedback enthält NaN/Inf außerhalb Channel-Trials, z.B. an {bad_idx}")

    # 3) responsibilities normiert?
    if "responsibilities" in run0:
        assert_probs_sum_to_one(run0["responsibilities"], name="responsibilities")

    # 4) predicted_probabilities normiert?
    if "predicted_probabilities" in run0:
        assert_probs_sum_to_one(run0["predicted_probabilities"], name="predicted_probabilities")

    # 5) C bleibt <= max_contexts?
    if "C" in run0:
        C = np.asarray(run0["C"])
        cmax = np.nanmax(C)
        if hasattr(coin_model, "max_contexts") and cmax > coin_model.max_contexts:
            raise AssertionError(
                f"C überschreitet max_contexts: max(C)={cmax}, max_contexts={coin_model.max_contexts}"
            )

    print("Checks OK")
    print("motor_output shape:", motor_output.shape)
    if "responsibilities" in run0:
        print("responsibilities shape:", np.asarray(run0["responsibilities"]).shape)
    if "predicted_probabilities" in run0:
        print("predicted_probabilities shape:", np.asarray(run0["predicted_probabilities"]).shape)
    if "C" in run0:
        print("C shape:", np.asarray(run0["C"]).shape, " | C max:", np.nanmax(np.asarray(run0["C"])))

    # -------------------------
    # Plot (wie bei dir)
    # -------------------------
    plt.figure(figsize=(8, 5))
    plt.plot(run0["state_feedback"], "b.", label="state feedback")
    plt.plot(run0["motor_output"], "r", label="motor output")
    plt.legend()
    plt.savefig("figures/temp_test.png")

    return output


if __name__ == "__main__":
    output = main()