"""
generate_scenario.py
---------------------
Generates synthetic multi-victim disaster scenarios for Module 4 (Triage).

Each victim has the same three quantities the dashboard uses for its
priority score:

    - occlusion          : 0-1, estimated fraction of the body hidden
    - audio_confidence   : 0-1, from the audio classifier (tap/voice signal)
    - visual_confidence  : 0-1, detection confidence from the vision model
    - final_confidence   : fused score (0.7 visual + 0.3 audio, as in fusion.py)

ground_truth_priority is generated for evaluation only, using the same
weights as the dashboard priority score P = 0.40*O + 0.35*A + 0.25*C.
"""

import numpy as np

VISUAL_WEIGHT = 0.7
AUDIO_WEIGHT = 0.3


def generate_scenario(n_victims=5, seed=None):
    rng = np.random.default_rng(seed)

    victims = []
    for i in range(n_victims):
        visual_confidence = round(float(rng.uniform(0.2, 0.98)), 2)
        audio_confidence = round(float(rng.uniform(0.0, 0.95)), 2)
        occlusion = round(float(rng.uniform(0.05, 0.95)), 2)
        final_confidence = round(
            VISUAL_WEIGHT * visual_confidence + AUDIO_WEIGHT * audio_confidence, 3
        )
        victims.append({
            "victim_id": f"V{i + 1:02d}",
            "occlusion": occlusion,
            "audio_confidence": audio_confidence,
            "visual_confidence": visual_confidence,
            "final_confidence": final_confidence,
        })

    for v in victims:
        v["_priority_score"] = (
            0.40 * v["occlusion"]
            + 0.35 * v["audio_confidence"]
            + 0.25 * v["visual_confidence"]
        )

    victims_sorted = sorted(victims, key=lambda v: v["_priority_score"], reverse=True)
    for rank, v in enumerate(victims_sorted, start=1):
        v["ground_truth_priority"] = rank
        del v["_priority_score"]

    return victims


if __name__ == "__main__":
    scenario = generate_scenario(n_victims=5, seed=42)
    for v in sorted(scenario, key=lambda x: x["ground_truth_priority"]):
        print(
            f"{v['victim_id']}  priority={v['ground_truth_priority']}  "
            f"occlusion={v['occlusion']}  audio={v['audio_confidence']}  "
            f"visual={v['visual_confidence']}"
        )