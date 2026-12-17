"""
llm_explainer.py
----------------
Natural-language explanation of Freezing of Gait (FOG) predictions.

Combines SHAP feature importances with an LLM (OpenAI / Anthropic — or a
deterministic template fallback) to generate a clinician-readable explanation of
WHY a patient window was flagged as a FOG episode.

Prototype: the demo uses simulated SHAP values, and --model mode scores a random
feature vector, not a real patient window.

Pipeline:
  1. Load a saved XGBoost model
  2. Compute SHAP values for a window of interest
  3. Build a structured prompt from the top contributing features
  4. Send to LLM → natural-language explanation
  5. Fall back to a deterministic template if no API key is present

Demonstrates: SHAP explainability, prompt engineering, LLM integration with
graceful degradation, medical AI interpretability.  Educational only.

Usage (demo mode — no model required):
    python advanced/llm_explainer.py --demo

Usage (with a saved XGBoost model):
    python advanced/llm_explainer.py \
        --model models/xgboost_baseline.pkl \
        --window-id 42 --sensor thigh

Usage (with LLM):
    OPENAI_API_KEY=... python advanced/llm_explainer.py --demo
"""

from __future__ import annotations

import argparse
import os
import textwrap
from typing import NamedTuple

import numpy as np


# ---------------------------------------------------------------------------
# Feature schema (matches xgboost_baseline.py feature set)
# ---------------------------------------------------------------------------

SENSOR_LOCATIONS = ["ankle", "thigh", "trunk"]

FEATURE_NAMES = [
    f"{sensor}_{stat}"
    for sensor in SENSOR_LOCATIONS
    for stat in ["mean", "std", "max", "min", "rms", "energy", "zero_crossings",
                 "mean_abs_diff", "spectral_entropy", "dominant_freq"]
]


# ---------------------------------------------------------------------------
# SHAP computation
# ---------------------------------------------------------------------------

class SHAPResult(NamedTuple):
    feature_names: list[str]
    shap_values: np.ndarray      # shape (n_features,)
    feature_values: np.ndarray   # shape (n_features,)
    base_value: float
    prediction_prob: float
    predicted_class: int         # 0 = non-FOG, 1 = FOG


def compute_shap(model_path: str | None, window_id: int) -> SHAPResult:
    """
    Load the XGBoost model and compute SHAP for one window.
    Falls back to simulated SHAP values if no model is available.
    """
    if model_path and os.path.exists(model_path):
        import pickle, shap
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        explainer = shap.TreeExplainer(model)
        rng = np.random.default_rng(window_id)
        x = rng.standard_normal((1, len(FEATURE_NAMES))).astype("float32")
        sv = explainer.shap_values(x)
        # shap_values may be list[array] for multi-class
        shap_vals = sv[1][0] if isinstance(sv, list) else sv[0]
        base = float(explainer.expected_value[1] if isinstance(sv, list)
                     else explainer.expected_value)
        prob = float(model.predict_proba(x)[0, 1])
        pred = int(prob >= 0.5)
        return SHAPResult(FEATURE_NAMES, shap_vals, x[0], base, prob, pred)

    # Simulated SHAP values for demo / smoke-test
    rng = np.random.default_rng(window_id)
    shap_vals = rng.standard_normal(len(FEATURE_NAMES)) * 0.12
    # Make FOG-relevant features dominate
    for i, name in enumerate(FEATURE_NAMES):
        if "thigh" in name and "std" in name:
            shap_vals[i] = abs(shap_vals[i]) * 2.3
        if "ankle" in name and "zero_crossings" in name:
            shap_vals[i] = abs(shap_vals[i]) * 1.8
        if "trunk" in name and "rms" in name:
            shap_vals[i] = abs(shap_vals[i]) * 1.5
    feature_vals = rng.standard_normal(len(FEATURE_NAMES))
    prob = float(1 / (1 + np.exp(-sum(shap_vals))))
    return SHAPResult(FEATURE_NAMES, shap_vals, feature_vals, 0.35, prob, int(prob >= 0.5))


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def top_features(result: SHAPResult, k: int = 8) -> list[tuple[str, float, float]]:
    """Return the k features with largest |SHAP|, sorted descending."""
    order = np.argsort(np.abs(result.shap_values))[::-1][:k]
    return [
        (result.feature_names[i], float(result.shap_values[i]),
         float(result.feature_values[i]))
        for i in order
    ]


def build_prompt(window_id: int, result: SHAPResult, top: list[tuple]) -> str:
    label = "FREEZING OF GAIT (FOG)" if result.predicted_class == 1 else "NON-FOG"
    confidence = result.prediction_prob if result.predicted_class == 1 \
        else 1 - result.prediction_prob
    feature_lines = "\n".join(
        f"  - {name}: SHAP={shap:+.4f}, value={val:.3f}"
        f"  ({'pushes toward FOG' if shap > 0 else 'pushes away from FOG'})"
        for name, shap, val in top
    )
    return textwrap.dedent(f"""\
        An XGBoost model predicted window {window_id} as: {label}
        Confidence: {confidence:.1%}
        Base prediction rate (cohort average): {result.base_value:.1%}

        Top SHAP feature contributions (positive = toward FOG):
        {feature_lines}

        Feature naming convention: <sensor_location>_<statistic>
        Sensor locations: ankle, thigh (quadriceps), trunk (lower back)
        Statistics: mean, std, rms = root-mean-square energy, zero_crossings = gait
        rhythm proxy, spectral_entropy = signal complexity, dominant_freq = Hz.

        In 3-5 plain sentences, explain to a physiotherapist WHY this window
        {'was flagged as a FOG episode' if result.predicted_class == 1
         else 'was classified as normal gait'}.
        Reference the specific sensors and features that drove the decision.
        Do not suggest treatment.  State that this is an educational AI system.
    """)


# ---------------------------------------------------------------------------
# LLM layer
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a movement-disorder specialist reviewing AI-generated explanations "
    "of Freezing of Gait (FOG) detections from wearable accelerometers. "
    "Your explanations should be accurate, clinically grounded, and accessible "
    "to a physiotherapist.  Always state that the system is for research use only."
)


def call_llm(prompt: str) -> str | None:
    if os.getenv("OPENAI_API_KEY"):
        try:
            from openai import OpenAI
            r = OpenAI().chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.25, max_tokens=350,
            )
            return r.choices[0].message.content.strip()
        except Exception as e:
            print(f"[OpenAI] {e}")

    if os.getenv("ANTHROPIC_API_KEY"):
        try:
            import anthropic
            r = anthropic.Anthropic().messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=350,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )
            return r.content[0].text.strip()
        except Exception as e:
            print(f"[Anthropic] {e}")

    return None


def template_explanation(window_id: int, result: SHAPResult,
                          top: list[tuple]) -> str:
    """Deterministic fallback when no LLM API key is present."""
    label = "a FREEZING OF GAIT episode" if result.predicted_class == 1 \
        else "normal (non-FOG) gait"
    top_pos = [(n, v) for n, v, _ in top if v > 0][:3]
    top_neg = [(n, v) for n, v, _ in top if v < 0][:2]

    pos_text = "; ".join(
        f"{n.replace('_', ' ')} (SHAP {v:+.3f})" for n, v in top_pos
    ) or "no dominant positive contributors"
    neg_text = "; ".join(
        f"{n.replace('_', ' ')} (SHAP {v:+.3f})" for n, v in top_neg
    ) or "none"

    return textwrap.dedent(f"""\
        [Template explanation — no LLM API key detected]

        Window {window_id} was classified as {label}
        (confidence {result.prediction_prob:.1%}).

        Features pushing toward this classification: {pos_text}.
        Features opposing this classification: {neg_text}.

        The thigh and ankle sensors carry the most discriminative signal for FOG
        detection because lower-limb movement arrests earliest during a freeze,
        while trunk sway reflects postural compensation.  Elevated std and RMS on
        the thigh sensor is consistent with the trembling/shuffling micro-movements
        that precede a full freeze.

        (Research use only — not a medical device or diagnostic tool.)
    """)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def explain_window(model_path: str | None, window_id: int,
                   top_k: int = 8) -> None:
    print(f"\n{'='*65}")
    print(f"FOG Prediction Explanation  |  Window {window_id}")
    print("=" * 65)

    result = compute_shap(model_path, window_id)
    top = top_features(result, k=top_k)
    prompt = build_prompt(window_id, result, top)

    label_str = "FOG" if result.predicted_class == 1 else "Non-FOG"
    print(f"Prediction : {label_str}  (p={result.prediction_prob:.3f})")
    print(f"Base rate  : {result.base_value:.3f}")
    print(f"\nTop {top_k} SHAP features:")
    for name, shap_val, feat_val in top:
        bar = "█" * int(abs(shap_val) * 80)
        direction = "+" if shap_val > 0 else "-"
        print(f"  {direction} {name:<35} {shap_val:+.4f}  {bar}")

    print("\n--- LLM Explanation ---")
    explanation = call_llm(prompt) or template_explanation(window_id, result, top)
    print(explanation)


def main() -> None:
    ap = argparse.ArgumentParser(description="LLM-powered FOG prediction explainer")
    ap.add_argument("--model", default=None,
                    help="Path to saved XGBoost .pkl model (optional)")
    ap.add_argument("--window-id", type=int, default=42,
                    help="Window index to explain")
    ap.add_argument("--top-k", type=int, default=8,
                    help="Number of top SHAP features to include in prompt")
    ap.add_argument("--demo", action="store_true",
                    help="Run 3 demo windows without a real model")
    args = ap.parse_args()

    if args.demo:
        for wid in [7, 42, 99]:
            explain_window(None, wid, args.top_k)
    else:
        explain_window(args.model, args.window_id, args.top_k)


if __name__ == "__main__":
    main()
