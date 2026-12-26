"""
rule_based_triage.py
---------------------
Simple rule-based triage baseline (inspired by the START protocol) for
Module 4. No machine learning; serves as the baseline for pairwise_ranker.py.

Rules:
    1. Confidence gate: victims with very low final_confidence are treated
       as likely false detections and pushed to the bottom.
    2. Remaining victims are ranked by the weighted combination of
       occlusion, audio confidence and detection confidence, with the same
       weights as the dashboard priority score and the ground truth in
       generate_scenario.py.
"""

CONFIDENCE_GATE = 0.4  # below this, treat as likely false positive

OCCLUSION_WEIGHT = 0.40
AUDIO_WEIGHT = 0.35
CONFIDENCE_WEIGHT = 0.25


def compute_rule_based_score(victim):
    if victim["final_confidence"] < CONFIDENCE_GATE:
        return 0.0  # likely false detection - lowest priority

    score = (
        OCCLUSION_WEIGHT * victim["occlusion"]
        + AUDIO_WEIGHT * victim["audio_confidence"]
        + CONFIDENCE_WEIGHT * victim["visual_confidence"]
    )
    return round(score, 3)


def rank_victims(victims):
    for v in victims:
        v["rule_based_score"] = compute_rule_based_score(v)

    ranked = sorted(victims, key=lambda v: v["rule_based_score"], reverse=True)

    for rank, v in enumerate(ranked, start=1):
        v["rule_based_rank"] = rank

    return ranked


if __name__ == "__main__":
    import sys
    import os

    sys.path.append(os.path.join(os.path.dirname(__file__), "..", "scenario_generator"))
    from generate_scenario import generate_scenario  # noqa: E402

    victims = generate_scenario(n_victims=5, seed=42)
    for v in rank_victims(victims):
        print(
            f"{v['victim_id']}  rule_rank={v['rule_based_rank']}  "
            f"rule_score={v['rule_based_score']}  "
            f"ground_truth_rank={v['ground_truth_priority']}"
        )