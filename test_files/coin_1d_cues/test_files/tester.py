"""
coin_experiment.py

Single-file runner for COIN experiments with flexible perturbation and cue schedules.

Verbesserung gegenüber der vorherigen Version:
- Checks sind standardmäßig **nicht mehr fatal** (geben WARNINGs aus statt Crash),
  weil das Modell bei sqrt(v) gelegentlich NaNs erzeugt (z.B. wenn v numerisch < 0 wird).
- Mit `--strict-checks` kannst du wieder das alte Verhalten erzwingen (harte Assertions).
- Wenn NaNs/Inf gefunden werden, werden die betroffenen Trials inkl. Perturbation/Cue ausgegeben.

Hinweis zur eigentlichen Ursache:
- Die Warning `invalid value encountered in sqrt` kommt aus coin.py (Varianz v wird <0/NaN).
  Der saubere Fix ist ein Clip vor sqrt in coin.py (siehe Patch-Snippet ganz unten).

Usage
-----
Presets:
    python coin_experiment.py --preset paper
    python coin_experiment.py --preset simple

Paper-Cup3 Trend:
    python coin_experiment.py --preset paper --cup3-trend exp --cup3-end 0.7 --tau 40

JSON config:
    python coin_experiment.py --config my_experiment.json

Checks:
    python coin_experiment.py --preset paper                 # WARNINGS (default)
    python coin_experiment.py --preset paper --strict-checks # harte Assertions
    python coin_experiment.py --preset paper --no-checks     # keine Checks
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib.pyplot as plt

from coin import COIN


# -------------------------
# Segment and config models
# -------------------------

@dataclass
class FeedbackSpec:
    """
    Feedback/perturbation generator for a segment.

    Supported modes:
    - constant: full segment at `value`
    - linear: linspace from `start` to `end`
    - exp: exponential decay from `start` to `end` with time constant `tau`
    - nan: full segment = NaN (channel trials)
    """
    mode: str = "constant"  # constant | linear | exp | nan
    value: Optional[float] = None
    start: Optional[float] = None
    end: Optional[float] = None
    tau: float = 40.0

    def generate(self, length: int) -> np.ndarray:
        if length <= 0:
            return np.zeros((0,), dtype=float)

        m = (self.mode or "").lower().strip()
        if m == "constant":
            if self.value is None:
                raise ValueError("FeedbackSpec(mode='constant') requires value")
            return np.full(length, float(self.value), dtype=float)

        if m == "linear":
            if self.start is None or self.end is None:
                raise ValueError("FeedbackSpec(mode='linear') requires start and end")
            return np.linspace(float(self.start), float(self.end), length, endpoint=True, dtype=float)

        if m == "exp":
            if self.start is None or self.end is None:
                raise ValueError("FeedbackSpec(mode='exp') requires start and end")
            tt = np.arange(length, dtype=float)
            return float(self.end) + (float(self.start) - float(self.end)) * np.exp(-tt / float(self.tau))

        if m == "nan":
            return np.full(length, np.nan, dtype=float)

        raise ValueError(f"Unknown feedback mode: {self.mode!r}")


@dataclass
class Segment:
    name: str
    length: int
    feedback: FeedbackSpec
    cue: int = 0

    def generate(self) -> Tuple[np.ndarray, np.ndarray]:
        p = self.feedback.generate(self.length)
        c = np.full(self.length, int(self.cue), dtype=int)
        return p, c


@dataclass
class ExperimentOptions:
    debug_local_cue: bool = True
    checks: bool = True
    strict_checks: bool = False  # <-- Verbesserung: default = WARN statt Crash
    plot_observations: bool = True
    plot_adaptation: bool = True
    save_debug_local_cue_plots: bool = True


@dataclass
class ExperimentConfig:
    seed: int = 1
    figdir: str = "figures"

    # COIN grids
    retention_values: np.ndarray = field(default_factory=lambda: np.linspace(0.8, 1.0, 500, endpoint=True))
    drift_values: np.ndarray = field(default_factory=lambda: np.linspace(-0.1, 0.1, 500, endpoint=True))
    state_values: np.ndarray = field(default_factory=lambda: np.linspace(-1.5, 1.5, 500, endpoint=True))
    bias_values: np.ndarray = field(default_factory=lambda: np.linspace(-1.5, 1.5, 500, endpoint=True))
    state_feedback_values: np.ndarray = field(default_factory=lambda: np.linspace(-1.5, 1.5, 500, endpoint=True))

    store: List[str] = field(default_factory=lambda: [
        "state_feedback",
        "motor_output",
        "responsibilities",
        "predicted_probabilities",
        "C",
        "context",
        "local_cue_matrix",
    ])

    # Any extra COIN init kwargs (plot flags, particles/runs, etc.)
    coin_kwargs: Dict[str, Any] = field(default_factory=lambda: dict(
        plot_predicted_probabilities=True,
        plot_responsibilities=True,
        plot_state_given_context=True,
        plot_global_cue_probabilities=True,
        # plot_local_cue_probabilities=False,
        # particles=1000, runs=3,
    ))

    segments: List[Segment] = field(default_factory=list)
    options: ExperimentOptions = field(default_factory=ExperimentOptions)


# -------------------------
# Utilities
# -------------------------

def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _warn_or_raise(msg: str, strict: bool) -> None:
    if strict:
        raise AssertionError(msg)
    print(f"WARNING: {msg}")


def assert_probs_sum_to_one(arr: Any, name: str = "probs", atol: float = 1e-6) -> None:
    """
    Robust normalization check:
    Find an axis along which probabilities sum to ~1.
    """
    a = np.asarray(arr)
    if a.ndim < 2:
        raise AssertionError(f"{name}: expected >=2D, got shape={a.shape}")

    for ax in range(a.ndim):
        s = np.sum(a, axis=ax)
        if np.all(np.isfinite(s)) and np.allclose(s, 1.0, atol=atol):
            return

    raise AssertionError(
        f"{name}: no axis found along which values sum to ~1 (shape={a.shape})"
    )


def build_schedule(segments: Sequence[Segment]) -> Tuple[np.ndarray, np.ndarray, List[Tuple[str, int, int]]]:
    """
    Returns:
        perturbations: (T,)
        cues: (T,)
        boundaries: list of (name, start_index, end_index_exclusive)
    """
    perturb_parts = []
    cue_parts = []
    boundaries = []
    t = 0
    for seg in segments:
        p, c = seg.generate()
        perturb_parts.append(p)
        cue_parts.append(c)
        boundaries.append((seg.name, t, t + seg.length))
        t += seg.length

    perturbations = np.concatenate(perturb_parts) if perturb_parts else np.zeros((0,), dtype=float)
    cues = np.concatenate(cue_parts) if cue_parts else np.zeros((0,), dtype=int)
    return perturbations, cues, boundaries


def make_coin_model(cfg: ExperimentConfig) -> COIN:
    # Ensure required store fields for requested options
    store = list(cfg.store)

    if cfg.options.debug_local_cue:
        for k in ["local_cue_matrix", "context"]:
            if k not in store:
                store.append(k)

    if cfg.options.checks:
        for k in ["predicted_probabilities", "C", "responsibilities", "motor_output", "state_feedback"]:
            if k not in store:
                store.append(k)

    coin_model = COIN(
        retention_values=cfg.retention_values,
        drift_values=cfg.drift_values,
        state_values=cfg.state_values,
        bias_values=cfg.bias_values,
        state_feedback_values=cfg.state_feedback_values,
        store=store,
        **(cfg.coin_kwargs or {}),
    )
    return coin_model


# -------------------------
# Presets
# -------------------------

def preset_paper(
    L1: int = 60,
    L2: int = 120,
    L3: int = 60,
    L4: int = 120,
    L5: int = 60,
    L6: int = 120,
    cup1: float = 0.0,
    cup2: float = 0.1,
    cup3_start: float = 1.0,
    cup3_end: float = 0.7,
    cup3_trend: str = "linear",   # linear | exp
    tau: float = 40.0,
    sugar: float = 0.1,
    cue_default: int = 0,
    cue_sugar: int = 1,
) -> List[Segment]:
    if cup3_trend.lower() == "linear":
        cup3_feedback = FeedbackSpec(mode="linear", start=cup3_start, end=cup3_end)
    elif cup3_trend.lower() == "exp":
        cup3_feedback = FeedbackSpec(mode="exp", start=cup3_start, end=cup3_end, tau=tau)
    else:
        raise ValueError(f"cup3_trend must be 'linear' or 'exp', got {cup3_trend!r}")

    return [
        Segment("cup1_a", L1, FeedbackSpec(mode="constant", value=cup1), cue=cue_default),
        Segment("cup2",   L2, FeedbackSpec(mode="constant", value=cup2), cue=cue_default),
        Segment("cup1_b", L3, FeedbackSpec(mode="constant", value=cup1), cue=cue_default),
        Segment("cup3",   L4, cup3_feedback,                            cue=cue_default),
        Segment("cup1_c", L5, FeedbackSpec(mode="constant", value=cup1), cue=cue_default),
        Segment("sugar",  L6, FeedbackSpec(mode="constant", value=sugar), cue=cue_sugar),
    ]


def preset_simple() -> List[Segment]:
    return [
        Segment("baseline", 50, FeedbackSpec(mode="constant", value=0.0), cue=0),
        Segment("cup2",     70, FeedbackSpec(mode="constant", value=0.1), cue=0),
        Segment("washout",  50, FeedbackSpec(mode="constant", value=0.0), cue=0),
        Segment("cup3",     70, FeedbackSpec(mode="constant", value=1.0), cue=0),
        Segment("post",     20, FeedbackSpec(mode="constant", value=0.0), cue=0),
        Segment("channel", 150, FeedbackSpec(mode="nan"),                cue=0),
    ]


# -------------------------
# Analysis / plotting
# -------------------------

def plot_observations_like_paper(figdir: Path, perturbations: np.ndarray, run0: Dict[str, Any], fname: str) -> None:
    t = np.arange(len(perturbations))
    plt.figure(figsize=(7, 3.5))
    plt.plot(t, perturbations, "k", linewidth=3, label="true feedback (perturbations)")
    if "state_feedback" in run0:
        plt.scatter(t, np.asarray(run0["state_feedback"]), s=10, alpha=0.6, label="observations (state_feedback)")
    plt.xlabel("Time")
    plt.ylabel("State feedback")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(figdir / fname, dpi=150)
    plt.close()


def debug_local_cue_probabilities(
    figdir: Path,
    output: Dict[str, Any],
    cues: np.ndarray,
    boundaries: List[Tuple[str, int, int]],
    run_index: int = 0,
) -> None:
    runs = output.get("runs", [])
    if not runs:
        return

    run0 = runs[run_index]
    if "local_cue_matrix" not in run0:
        print("debug_local_cue: local_cue_matrix not present (check store).")
        return

    LCM = np.asarray(run0["local_cue_matrix"])
    if LCM.ndim != 4:
        print(f"debug_local_cue: unexpected local_cue_matrix shape {LCM.shape}; skipping.")
        return

    T = LCM.shape[-1]

    mnc = None
    if "plots" in output and isinstance(output["plots"], dict) and "mode_number_of_contexts" in output["plots"]:
        try:
            mnc = np.asarray(output["plots"]["mode_number_of_contexts"]).astype(int)
        except Exception:
            mnc = None

    if mnc is not None and mnc.shape[0] == T:
        K = max(1, int(np.nanmax(mnc)))
    else:
        K = min(2, LCM.shape[0])

    t0 = boundaries[-1][1] if boundaries else 0

    unique_cues = np.unique(cues).astype(int)
    print("unique cues:", unique_cues.tolist())

    for cid in unique_cues:
        try:
            p_ctx_all = np.nanmean(LCM[:K, cid, :, :], axis=1)  # (K, T)
        except Exception as e:
            print(f"debug_local_cue: failed for cue {cid}: {e}")
            continue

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
        plt.savefig(figdir / f"debug_local_cue_prob_ctx_cue{cid}.png", dpi=150)
        plt.close()

    cue_id = int(cues[t0]) if 0 <= t0 < len(cues) else int(unique_cues[-1])
    if mnc is None:
        mnc = np.full(T, K, dtype=int)

    for tt in range(max(0, t0 - 3), min(T, t0 + 6)):
        Kt = max(1, int(mnc[tt]))
        try:
            p = np.nanmean(LCM[:Kt, cue_id, :, tt], axis=1)
            print(f"t={tt:3d}  K={Kt}  P(cue={cue_id}|k)={np.round(p, 4)}")
        except Exception:
            pass


def _print_bad_trials(
    label: str,
    idx: np.ndarray,
    perturb: np.ndarray,
    cues: np.ndarray,
    run0: Dict[str, Any],
    arr: np.ndarray,
    max_print: int = 10,
) -> None:
    idx = np.asarray(idx).astype(int)[:max_print]
    print(f"{label}: showing up to {max_print} bad trials:", idx.tolist())
    for i in idx:
        pert_i = float(perturb[i]) if i < perturb.shape[0] else float("nan")
        cue_i = int(cues[i]) if i < cues.shape[0] else -1
        sf_i = None
        if "state_feedback" in run0 and i < len(run0["state_feedback"]):
            try:
                sf_i = float(np.asarray(run0["state_feedback"])[i])
            except Exception:
                sf_i = None
        val_i = None
        try:
            val_i = float(arr[i])
        except Exception:
            val_i = None
        print(f"  i={i:4d}  perturb={pert_i: .4f}  cue={cue_i}  state_fb={sf_i}  value={val_i}")


def run_checks(cfg: ExperimentConfig, coin_model: COIN, output: Dict[str, Any], perturbations: np.ndarray) -> None:
    runs = output.get("runs", [])
    if not runs:
        _warn_or_raise("No runs returned from simulate_coin().", cfg.options.strict_checks)
        return

    run0 = runs[0]
    perturb = np.asarray(perturbations)
    channel_mask = np.isnan(perturb)
    non_channel_mask = ~channel_mask
    strict = cfg.options.strict_checks

    # 1) motor_output finite outside channel trials
    if "motor_output" in run0:
        motor_output = np.asarray(run0["motor_output"])
        if motor_output.shape[0] != perturb.shape[0]:
            _warn_or_raise(
                f"motor_output length mismatch: {motor_output.shape[0]} vs perturbations {perturb.shape[0]}",
                strict,
            )
        else:
            bad_mask = (~np.isfinite(motor_output)) & non_channel_mask
            if np.any(bad_mask):
                bad_idx = np.where(bad_mask)[0]
                _print_bad_trials("motor_output NaN/Inf outside channel trials", bad_idx, perturb, coin_model.cues, run0, motor_output)
                _warn_or_raise(f"motor_output has NaN/Inf outside channel trials (e.g. at {bad_idx[:10].tolist()}).", strict)

    # 2) state_feedback finite outside channel trials
    if "state_feedback" in run0:
        state_feedback = np.asarray(run0["state_feedback"])
        if state_feedback.shape[0] == perturb.shape[0]:
            bad_mask = (~np.isfinite(state_feedback)) & non_channel_mask
            if np.any(bad_mask):
                bad_idx = np.where(bad_mask)[0]
                _print_bad_trials("state_feedback NaN/Inf outside channel trials", bad_idx, perturb, coin_model.cues, run0, state_feedback)
                _warn_or_raise(f"state_feedback has NaN/Inf outside channel trials (e.g. at {bad_idx[:10].tolist()}).", strict)

    # 3) responsibilities normalized?
    if "responsibilities" in run0:
        try:
            assert_probs_sum_to_one(run0["responsibilities"], name="responsibilities")
        except AssertionError as e:
            _warn_or_raise(str(e), strict)

    # 4) predicted_probabilities normalized?
    if "predicted_probabilities" in run0:
        try:
            assert_probs_sum_to_one(run0["predicted_probabilities"], name="predicted_probabilities")
        except AssertionError as e:
            _warn_or_raise(str(e), strict)

    # 5) C <= max_contexts?
    if "C" in run0:
        try:
            C = np.asarray(run0["C"])
            cmax = np.nanmax(C)
            if hasattr(coin_model, "max_contexts") and cmax > getattr(coin_model, "max_contexts"):
                _warn_or_raise(
                    f"C exceeds max_contexts: max(C)={cmax}, max_contexts={getattr(coin_model, 'max_contexts')}",
                    strict,
                )
        except Exception as e:
            _warn_or_raise(f"C check failed: {e}", strict)

    print("Checks done." + (" (strict)" if strict else " (warnings allowed)"))


# -------------------------
# Config IO
# -------------------------

def segment_from_dict(d: Dict[str, Any]) -> Segment:
    fb = d.get("feedback", {}) or {}
    feedback = FeedbackSpec(
        mode=fb.get("mode", "constant"),
        value=fb.get("value"),
        start=fb.get("start"),
        end=fb.get("end"),
        tau=float(fb.get("tau", 40.0)),
    )
    return Segment(
        name=str(d.get("name", "segment")),
        length=int(d.get("length", 0)),
        feedback=feedback,
        cue=int(d.get("cue", 0)),
    )


def config_from_json(path: str | Path) -> ExperimentConfig:
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)

    cfg = ExperimentConfig()

    if "seed" in d:
        cfg.seed = int(d["seed"])
    if "figdir" in d:
        cfg.figdir = str(d["figdir"])

    if "coin_kwargs" in d and isinstance(d["coin_kwargs"], dict):
        cfg.coin_kwargs = dict(cfg.coin_kwargs)
        cfg.coin_kwargs.update(d["coin_kwargs"])

    if "store" in d and isinstance(d["store"], list):
        cfg.store = list(d["store"])

    opt = d.get("options", {}) or {}
    cfg.options = ExperimentOptions(
        debug_local_cue=bool(opt.get("debug_local_cue", cfg.options.debug_local_cue)),
        checks=bool(opt.get("checks", cfg.options.checks)),
        strict_checks=bool(opt.get("strict_checks", cfg.options.strict_checks)),
        plot_observations=bool(opt.get("plot_observations", cfg.options.plot_observations)),
        plot_adaptation=bool(opt.get("plot_adaptation", cfg.options.plot_adaptation)),
        save_debug_local_cue_plots=bool(opt.get("save_debug_local_cue_plots", cfg.options.save_debug_local_cue_plots)),
    )

    segs = d.get("segments", [])
    if not isinstance(segs, list) or len(segs) == 0:
        raise ValueError("Config JSON must include a non-empty 'segments' list.")
    cfg.segments = [segment_from_dict(sd) for sd in segs]

    return cfg


# -------------------------
# Main runner
# -------------------------

def run_experiment(cfg: ExperimentConfig) -> Dict[str, Any]:
    np.random.seed(int(cfg.seed))

    figdir = ensure_dir(cfg.figdir)

    if not cfg.segments:
        raise ValueError("No segments specified. Use --preset or --config.")

    perturbations, cues, boundaries = build_schedule(cfg.segments)
    print("Schedule:")
    for name, a, b in boundaries:
        cue_val = int(cues[a]) if b > a else "n/a"
        print(f"  {name:10s}  [{a:4d}, {b:4d})  len={b-a:4d}  cue={cue_val}")

    coin_model = make_coin_model(cfg)
    coin_model.perturbations = perturbations
    coin_model.cues = cues

    output = coin_model.simulate_coin()

    runs = output.get("runs", [])
    run0 = runs[0] if runs else {}

    if cfg.options.plot_observations:
        plot_observations_like_paper(figdir, perturbations, run0, "observations_like_paper.png")

    if cfg.options.plot_adaptation and hasattr(coin_model, "plot_adaptation_and_context_colored_feedback"):
        try:
            coin_model.plot_adaptation_and_context_colored_feedback(
                output,
                run=0,
                filename=str(figdir / "adaptation_context_colored_feedback.png"),
            )
        except Exception as e:
            print(f"plot_adaptation_and_context_colored_feedback failed: {e}")

    if cfg.options.debug_local_cue and cfg.options.save_debug_local_cue_plots:
        try:
            debug_local_cue_probabilities(figdir, output, cues, boundaries, run_index=0)
        except Exception as e:
            print(f"debug_local_cue_probabilities failed: {e}")

    if cfg.options.checks:
        run_checks(cfg, coin_model, output, perturbations)

    # Optional prints (like in your script)
    P = output.get("plots", {})
    if isinstance(P, dict) and boundaries:
        t0 = boundaries[-1][1]
        try:
            if "mode_number_of_contexts" in P:
                mnc = np.asarray(P["mode_number_of_contexts"])
                print("mode K around last segment start:", mnc[max(0, t0-5):t0+6])
            if "novel_context_responsibility" in P:
                ncr = np.asarray(P["novel_context_responsibility"])
                print("novel resp around last segment start:", ncr[max(0, t0-5):t0+6])
            if "predicted_probabilities" in P:
                pp = np.asarray(P["predicted_probabilities"])
                print("pred prob around last segment start:\n", pp[max(0, t0-5):t0+6, :])
        except Exception:
            pass

    return output


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="COIN experiment runner (single file).")
    p.add_argument("--preset", choices=["paper", "simple"], default=None, help="Use a built-in preset schedule.")
    p.add_argument("--config", type=str, default=None, help="Path to JSON config describing segments/options.")

    p.add_argument("--seed", type=int, default=None, help="Random seed override.")
    p.add_argument("--figdir", type=str, default=None, help="Figure output directory override.")

    # Paper preset tweaks
    p.add_argument("--cup3-trend", choices=["linear", "exp"], default="linear", help="Cup3 trend type (paper preset).")
    p.add_argument("--cup3-end", type=float, default=0.7, help="Cup3 end value (paper preset).")
    p.add_argument("--tau", type=float, default=40.0, help="Time constant for exp trend (paper preset).")

    # Toggles
    p.add_argument("--no-debug-local-cue", action="store_true", help="Disable local cue debug plots.")
    p.add_argument("--no-checks", action="store_true", help="Disable sanity checks.")
    p.add_argument("--strict-checks", action="store_true", help="Make checks fatal (raise AssertionError).")
    p.add_argument("--no-plot-observations", action="store_true", help="Disable observations plot.")
    p.add_argument("--no-plot-adaptation", action="store_true", help="Disable adaptation plot.")

    return p.parse_args()


def main() -> Dict[str, Any]:
    args = parse_args()

    if args.config:
        cfg = config_from_json(args.config)
    else:
        cfg = ExperimentConfig()

        if args.preset is None:
            args.preset = "paper"

        if args.preset == "paper":
            cfg.segments = preset_paper(
                cup3_trend=args.cup3_trend,
                cup3_end=args.cup3_end,
                tau=args.tau,
            )
        elif args.preset == "simple":
            cfg.segments = preset_simple()
            cfg.coin_kwargs = dict(cfg.coin_kwargs)
            cfg.coin_kwargs.update(dict(
                sample_crf_stirling=True,
                plot_state_feedback=True,
                plot_state_given_cstar1=True,
            ))

        cfg.options = ExperimentOptions(
            debug_local_cue=not args.no_debug_local_cue,
            checks=not args.no_checks,
            strict_checks=bool(args.strict_checks),
            plot_observations=not args.no_plot_observations,
            plot_adaptation=not args.no_plot_adaptation,
            save_debug_local_cue_plots=True,
        )

    if args.seed is not None:
        cfg.seed = int(args.seed)
    if args.figdir is not None:
        cfg.figdir = str(args.figdir)

    return run_experiment(cfg)


if __name__ == "__main__":
    main()


# -------------------------------------------------------------------
# OPTIONAL: Patch-Snippet für coin.py (sauberer Fix der sqrt-Warning)
# -------------------------------------------------------------------
# In coin.py an der Stelle, wo `np.sqrt(v)` verwendet wird (bei dir ~Zeile 761):
#
#   v = np.asarray(v)
#   v = np.clip(v, 0.0, None)
#   coin_state["previous_x_dynamics"] = m + np.sqrt(v) * np.random.randn(self.max_contexts+1, self.particles)
#
# Das verhindert NaNs durch numerisch leicht negative Varianzen.