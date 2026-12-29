import json
import numpy as np 
LAYERS = [2,3,14,15,30,31]

def target_probability(data, stage):
    values = [
        np.exp(
            -result["counterfact_metrics"][stage]["target_new_nll"]
        )
        for result in data["results"]
        if result["counterfact_metrics"][stage]["target_new_nll"] is not None
    ]

    return float(np.mean(values)), len(values)

for layer in LAYERS:
    path_before = f"ftm_uniedit_{layer}_merged.json"
    path_after = f"ftm_uniedit_{layer}_cpt_merged.json"

    with open(path_before, encoding="utf-8") as f:
        data_before = json.load(f)

    with open(path_after, encoding="utf-8") as f:
        data_after = json.load(f)


    # Сопоставляем примеры по case_id
    before = {
        r["case_id"]: r
        for r in data_before["results"]
    }

    after = {
        r["case_id"]: r
        for r in data_after["results"]
    }

    cpt_outcome = {
        "errors_corrected": 0,
        "correct_answers_preserved": 0,
        "correct_answers_lost": 0,
        "errors_not_corrected": 0
    }

    for case_id in before:

        # Правильность ответа базовой модели до CPT
        correct_before_cpt = before[case_id]["edit_outcome"]["correct_before"]

        # Правильность ответа после CPT, но ДО FT-M
        correct_after_cpt = after[case_id]["edit_outcome"]["correct_before"]

        if not correct_before_cpt and correct_after_cpt:
            cpt_outcome["errors_corrected"] += 1

        elif correct_before_cpt and correct_after_cpt:
            cpt_outcome["correct_answers_preserved"] += 1

        elif correct_before_cpt and not correct_after_cpt:
            cpt_outcome["correct_answers_lost"] += 1

        else:
            cpt_outcome["errors_not_corrected"] += 1

    print(f"\n========== LAYER {layer} ==========")

    print("Всего примеров:", len(before))

    print("\nCPT:")
    for key, value in cpt_outcome.items():
        print(f"  {key}: {value}")

    print("\nFT-M без CPT:")
    for key, value in data_before["edit_outcome_summary"].items():
        print(f"  {key}: {value}")

    print("\nFT-M после CPT:")
    for key, value in data_after["edit_outcome_summary"].items():
        print(f"  {key}: {value}")

    target_pre, n_pre = target_probability(data_before, "pre")
    target_post, n_post = target_probability(data_before, "post")
    target_pre_cpt, n_pre_cpt = target_probability(data_after, "pre")
    target_post_cpt, n_post_cpt = target_probability(data_after, "post")

    print("\nTarget probability")
    print(f"target_pre: {target_pre:.4f} ({n_pre}/400)")
    print(f"target_post: {target_post:.4f} ({n_post}/400)")
    print(f"target_pre_cpt: {target_pre_cpt:.4f} ({n_pre_cpt}/400)")
    print(f"target_post_cpt: {target_post_cpt:.4f} ({n_post_cpt}/400)")

 
