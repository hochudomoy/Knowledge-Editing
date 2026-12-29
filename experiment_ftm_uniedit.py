import json
import re
import gc
import torch
import numpy as np
from collections import defaultdict
from transformers import AutoTokenizer
from easyeditor import BaseEditor, FTHyperParams
MODEL_PATH = "merged_qwen35_9b"
HYPERPARAMS = "qwen3.5-9b-base.yaml"
COUNTERFACT_PATH = "uniedit_medicine.json"

N_EXAMPLES = 400

device = "cuda" if torch.cuda.is_available() else "cpu"

def load_counterfact(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
    
def prepare_counterfact_example(example):
    rewrite = example["requested_rewrite"]

    return {
        "case_id": example["case_id"],
        "subject": rewrite["subject"],
        "prompt": rewrite["prompt"],
        "ground_truth": rewrite["target_true"]["str"],
        "target_new": rewrite["target_new"]["str"],
        "valid_answers": example["valid_answers"],
        "paraphrase_prompts": example["paraphrase_prompts"],
        "neighborhood_prompts": example["neighborhood_prompts"],
        "neighborhood_targets": example["neighborhood_targets"],
        "attribute_prompts": example["attribute_prompts"],
        "generation_prompts": example["generation_prompts"],
    }

def generate_answer(model, tokenizer, prompt, device):
    inputs = tokenizer(prompt, return_tensors="pt")

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=20,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
    
    generated_tokens = output[0][inputs["input_ids"].shape[1]:]

    return tokenizer.decode(generated_tokens,skip_special_tokens=True).strip()

def evaluate_prompts(model, tokenizer, prompts, device):
    results = []

    for prompt in prompts:
        answer = generate_answer(
            model,
            tokenizer,
            prompt,
            device
        )

        results.append({
            "prompt": prompt,
            "answer": answer
        })

    return results

def contains_answer(text, names):
    # назван ли в ответе хотя бы один из допустимых ответов (целым словом)
    for name in names:
        if len(name) <= 4:
            # короткие названия (аббревиатуры) сравниваем с учётом регистра,
            # чтобы "US" не находилось в "us", а "SEE" в "see";
            # одиночные буквы, эмодзи и символы пропускаем
            if len(name) < 2 or not re.fullmatch(r"[\w ]+", name):
                continue
            haystack = text
            needle = name
        else:
            haystack = text.lower()
            needle = name.lower()

        pattern = r"(?<!\w)" + re.escape(needle) + r"(?!\w)"
        if re.search(pattern, haystack):
            return True
    return False

def short_answer(text):
    # то, что модель назвала в ответе: текст до первого перевода строки, точки, запятой,
    # точки с запятой, скобки, вопросительного знака или слов "which", "that", "who", "and is/was/are"
    first_line = text.split("\n")[0]
    return re.split(r"\.\s|,\s|;\s|\s\(|\?|\s(?:which|that|who|and is|and was|and are)\s", first_line)[0].strip().rstrip(".").strip()

def knowledge_category(answer_before, paraphrases_before, valid_answers):
    main_hit = contains_answer(answer_before, valid_answers)
    paraphrase_hits = sum(contains_answer(item["answer"], valid_answers) for item in paraphrases_before)

    if main_hit and paraphrase_hits > len(paraphrases_before) / 2:
        category = "known"
    else:
        category = "unknown"

    return category, int(main_hit) + paraphrase_hits, 1 + len(paraphrases_before)

def mean_or_none(values):
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None

def restore_weights(model, weights_copy):
    with torch.no_grad():
        model_parameters = dict(model.named_parameters())

        for name, original_weight in weights_copy.items():
            parameter = model_parameters[name]
            parameter.copy_(original_weight.to(parameter.device))

def check_weights_restored(model, weights_copy):
    model_parameters = dict(model.named_parameters())

    all_restored = True

    for name, original_weight in weights_copy.items():
        current_weight = model_parameters[name]

        same = torch.equal(
            current_weight.cpu(),
            original_weight.cpu()
        )

        max_difference = (
            current_weight.cpu() - original_weight.cpu()
        ).abs().max().item()

        print(
            f"{name}: "
            f"equal={same}, "
            f"max_difference={max_difference}"
        )

        if not same:
            all_restored = False

    return all_restored

def make_result(example,category,known_hits,n_formulations,old_answer_usable,metrics,counterfact_metrics,answer_before,answer_after,paraphrases_before,paraphrases_after,neighborhood_before,neighborhood_after,restoration_after,restored,restore_max_difference):
    metric = metrics[0]

    return {
        "case_id": example["case_id"],
        "subject": example["subject"],
        "prompt": example["prompt"],
        "target_new": example["target_new"],
        "n_valid_answers": len(example["valid_answers"]),
        # ответ модели до правки: играет роль target_true
        "ground_truth": example["ground_truth"],
        "old_answer_usable": old_answer_usable,
        "initial_knowledge": {"category": category,
                              "formulations_with_valid_answer": known_hits,
                              "formulations_total": n_formulations},

        "metrics": {
             "pre": {"rewrite_acc": float(metric["pre"]["rewrite_acc"][0]),
                     "rephrase_acc": float(metric["pre"]["rephrase_acc"][0]),},
            "post":{"rewrite_acc": float(metric["post"]["rewrite_acc"][0]),
                    "rephrase_acc": float(metric["post"]["rephrase_acc"][0]),
                    "neighborhood_acc": float(metric["post"]["locality"]["neighborhood_acc"][0])},
                    },
        "counterfact_metrics": {
            "pre": {
                    "rewrite_success": counterfact_metrics["pre"]["rewrite_success"],
                    "paraphrase_success": counterfact_metrics["pre"]["paraphrase_success"],
                    "neighborhood_success": counterfact_metrics["pre"]["neighborhood_success"],
                    "rewrite_diff":  counterfact_metrics["pre"]["rewrite_diff"],
                    "paraphrase_diff":  counterfact_metrics["pre"]["paraphrase_diff"],
                    "neighborhood_diff":  counterfact_metrics["pre"]["neighborhood_diff"],
                    "neighborhood_prompts_probs": counterfact_metrics["pre"]["neighborhood_prompts_probs"],
                    "target_new_nll": counterfact_metrics["pre"]["target_new_nll"],
                    },
            "post": {
                    "rewrite_success": counterfact_metrics["post"]["rewrite_success"],
                    "paraphrase_success": counterfact_metrics["post"]["paraphrase_success"],
                    "neighborhood_success": counterfact_metrics["post"]["neighborhood_success"],
                    "rewrite_diff":  counterfact_metrics["post"]["rewrite_diff"],
                    "paraphrase_diff":  counterfact_metrics["post"]["paraphrase_diff"],
                    "neighborhood_diff":  counterfact_metrics["post"]["neighborhood_diff"],
                    "neighborhood_prompts_probs": counterfact_metrics["post"]["neighborhood_prompts_probs"],
                    "target_new_nll": counterfact_metrics["post"]["target_new_nll"],
                    }
        },

        "main_prompt": {
            "before": answer_before,
            "after": answer_after
        },

        "paraphrases": {
            "before": paraphrases_before,
            "after": paraphrases_after
        },

        "neighborhood": {
            "before": neighborhood_before,
            "after": neighborhood_after
        },

        "restoration": {
            "answer_restored": restoration_after,
            "restored": restored,
            "max_difference": restore_max_difference
        }
    }

def test_prediction(model, tok, prefixes, target_new, target_true, device):
    prefix_lens = [len(n) for n in tok(prefixes)["input_ids"]]
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    
    prompt_tok = tok([
        f"{prefix} {answer}"
        for prefix in prefixes
        for answer in [target_new, target_true]
    ],
    padding=True,
    return_tensors="pt",
    ).to(device)

    new_ids = tok(f" {target_new}")["input_ids"]
    true_ids = tok(f" {target_true}")["input_ids"]

    with torch.no_grad():
        logits = model(**prompt_tok).logits

    results = np.zeros((logits.size(0),), dtype=np.float32)

    for i in range(logits.size(0)):
        cur_len = len(new_ids) if i % 2 == 0 else len(true_ids)

        for j in range(cur_len):
            cur_tok=(new_ids if i%2 ==0 else true_ids)[j]
            results[i] += -torch.nn.functional.log_softmax(
                logits[i, prefix_lens[i // 2] + j - 1, :], dim=0)[cur_tok].item()

        results[i]/=cur_len

    return [
         {"target_new": results[i].item(),
          "target_true": results[i + 1].item(),}
        for i in range(0, len(results), 2)
    ]

def evaluate_counterfact_group(model,tokenizer,prompts,target_new,target_true,device,group):
    probs = test_prediction(model=model,tok=tokenizer,prefixes=prompts,target_new=target_new,target_true=target_true,device=device)

    if group in ["rewrite", "paraphrase"]:
        success = np.mean([item["target_true"] > item["target_new"] for item in probs])
        diff = np.mean([np.exp(-item["target_new"]) - np.exp(-item["target_true"]) for item in probs])

    elif group == "neighborhood":
        success = np.mean([item["target_true"] <= item["target_new"] for item in probs])
        diff = np.mean([np.exp(-item["target_true"]) - np.exp(-item["target_new"])for item in probs])
    return {
        "probs": probs,
        "success": float(success),
        "diff": float(diff),
    }


def evaluate_counterfact_metrics(model,tokenizer,example,device,neighborhood_answers):
    groups = {
        "rewrite": [example["prompt"]],
        "paraphrase": example["paraphrase_prompts"],
    }

    metrics = {}

    # "старый" ответ - ответ модели до правки; если он пустой или сам является допустимым
    # ответом (модель уже знает факт), сравнивать новый ответ не с чем
    old_answer_usable = bool(example["ground_truth"]) and not contains_answer(example["ground_truth"], example["valid_answers"])

    target_prediction = test_prediction(
    model=model,
    tok=tokenizer,
    prefixes=[example["prompt"]],
    target_new=example["target_new"],
    target_true=example["target_new"],
    device=device)

    metrics["target_new_nll"] = target_prediction[0]["target_new"]
    
    for group, prompts in groups.items():
        if old_answer_usable:
            result = evaluate_counterfact_group(
                model=model,
                tokenizer=tokenizer,
                prompts=prompts,
                target_new=example["target_new"],
                target_true=example["ground_truth"],
                device=device,
                group=group
            )
        else:
            result = {"probs": None, "success": None, "diff": None}

        metrics[f"{group}_prompts_probs"] = result["probs"]
        metrics[f"{group}_success"] = result["success"]
        metrics[f"{group}_diff"]=result["diff"]

    # окружение: у каждого запроса своё "старое" значение - его правильный ответ из UniEdit
    neighborhood_probs = []
    pairs = zip(example["neighborhood_prompts"], example["neighborhood_targets"],neighborhood_answers)
    for prompt, old_answer, generated in pairs:
        prediction = test_prediction(model=model,tok=tokenizer,prefixes=[prompt],target_new=old_answer,target_true=old_answer,device=device)[0]
        neighborhood_probs.append({
            "target": old_answer,
            "target_nll": prediction["target_new"],
            "correct": contains_answer(generated["answer"], [old_answer])
        })
    if neighborhood_probs:
        neighborhood_success = float(np.mean([item["correct"] for item in neighborhood_probs]))
    else:
        neighborhood_success = None


    metrics["neighborhood_prompts_probs"] = neighborhood_probs
    metrics["neighborhood_success"] = neighborhood_success
    metrics["neighborhood_diff"] = None

    return metrics

for LAYER in [15,30,31]:
    RESULTS_PATH = f"./results/ftm_uniedit_{LAYER}_cpt.json"
    counterfact = load_counterfact(COUNTERFACT_PATH)
    examples = [prepare_counterfact_example(counterfact[i]) for i in range(N_EXAMPLES)]
    all_results = []
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    hparams = FTHyperParams.from_hparams(HYPERPARAMS)
    hparams.layers = [LAYER]
    hparams.model_name = MODEL_PATH
    hparams.device = device
    editor = BaseEditor.from_hparams(hparams)
    
    for example in examples:
        print("Case ID:", example["case_id"])
    
        print('BEFORE EDIT')
        answer_before = generate_answer(
            editor.model,
            tokenizer,
            example["prompt"],
            device
        )
    #PARAPHRASES BEFORE
        paraphrases_before = evaluate_prompts(
            editor.model,
            tokenizer,
            example["paraphrase_prompts"],
            device
        )
    
    #NEIGHBORHOOD BEFORE
        neighborhood_before = evaluate_prompts(
            editor.model,
            tokenizer,
            example["neighborhood_prompts"],
            device
        )
    
    #OLD ANSWER: что модель отвечала до правки на запрос правки
        example["ground_truth"] = short_answer(answer_before)
        old_answer_usable = bool(example["ground_truth"]) and not contains_answer(example["ground_truth"], example["valid_answers"])
    
    #KNOWLEDGE GROUP
        category, known_hits, n_formulations = knowledge_category(answer_before, paraphrases_before, example["valid_answers"])
    
        counterfact_metrics_pre = evaluate_counterfact_metrics(model=editor.model,tokenizer=tokenizer,example=example,device=device,neighborhood_answers=neighborhood_before)
    
    #FT-M EDIT
        locality_inputs = {
        "neighborhood": {
            "prompt": example["neighborhood_prompts"][0],
            "ground_truth": example["neighborhood_targets"][0]
        }
    }
        metrics, edited_model, weights_copy = editor.edit(
            prompts=[example["prompt"]],
            # если ответ модели пустой, подставляем заглушку: пустой ground_truth EasyEdit может не принять
            ground_truth=[example["ground_truth"] or "<|endoftext|>"],
            target_new=[example["target_new"]],
            rephrase_prompts=[example["paraphrase_prompts"][0]],
            locality_inputs=locality_inputs,
            keep_original_weight=True,
            sequential_edit=True
        )
    
    
    #AFTER EDIT
        answer_after = generate_answer(
            edited_model,
            tokenizer,
            example["prompt"],
            device
        )    
    #PARAPHRASES AFTER
        paraphrases_after = evaluate_prompts(
            edited_model,
            tokenizer,
            example["paraphrase_prompts"],
            device
        )
    
    #NEIGHBORHOOD AFTER
        neighborhood_after = evaluate_prompts(
            edited_model,
            tokenizer,
            example["neighborhood_prompts"],
            device
        )

        counterfact_metrics_post = evaluate_counterfact_metrics(model=edited_model,tokenizer=tokenizer,example=example,device=device,neighborhood_answers=neighborhood_after)
        counterfact_metrics_post["neighborhood_diff"] = float(np.mean([np.exp(-post["target_nll"]) - np.exp(-pre["target_nll"]) for pre, post in zip(
                counterfact_metrics_pre["neighborhood_prompts_probs"],
                counterfact_metrics_post["neighborhood_prompts_probs"]
            )])) if counterfact_metrics_pre["neighborhood_prompts_probs"] else None

        counterfact_metrics = {"pre": counterfact_metrics_pre,
                               "post": counterfact_metrics_post,}
    
    #RESTORE
        restore_weights(
            edited_model,
            weights_copy
        )
        restored = check_weights_restored(
            edited_model,
            weights_copy
        )
    
    #AFTER RESTORE
        answer_restored = generate_answer(
            edited_model,
            tokenizer,
            example["prompt"],
            device
        )
        answer_matches_before = answer_restored == answer_before
        print(answer_matches_before)
        restore_max_difference = 0.0
        model_parameters = dict(edited_model.named_parameters())
        for name, original_weight in weights_copy.items():
            current_weight = model_parameters[name]
            difference = (current_weight.cpu() - original_weight.cpu()).abs().max().item()
            restore_max_difference = max(restore_max_difference,difference)
    
    #Save results
        result = make_result(
            example=example,
            category=category,
            known_hits=known_hits,
            n_formulations=n_formulations,
            old_answer_usable=old_answer_usable,
            metrics=metrics,
            counterfact_metrics=counterfact_metrics,
            answer_before=answer_before,
            answer_after=answer_after,
            paraphrases_before=paraphrases_before,
            paraphrases_after=paraphrases_after,
            neighborhood_before=neighborhood_before,
            neighborhood_after=neighborhood_after,
            restoration_after=answer_restored,
            restored=restored,
            restore_max_difference=restore_max_difference
        )
        result["edit_outcome"] = {"correct_before": contains_answer(answer_before, example["valid_answers"]),
                                  "correct_after": contains_answer(answer_after, example["valid_answers"])}
        all_results.append(result)

        
    
    knowledge_groups = defaultdict(list)
    for result in all_results:
        knowledge_groups[result["initial_knowledge"]["category"]].append(result)

    edit_outcome_summary = {
    "errors_corrected": 0,
    "correct_answers_preserved": 0,
    "correct_answers_lost": 0,
    "errors_not_corrected": 0
    }

    for result in all_results:
        before = result["edit_outcome"]["correct_before"]
        after = result["edit_outcome"]["correct_after"]

        if not before and after:
            edit_outcome_summary["errors_corrected"] += 1
        elif before and after:
            edit_outcome_summary["correct_answers_preserved"] += 1
        elif before and not after:
            edit_outcome_summary["correct_answers_lost"] += 1
        else:
            edit_outcome_summary["errors_not_corrected"] += 1
    
    counterfact_metric_summary = {}
    for stage in ["pre", "post"]:
        counterfact_metric_summary[stage] = {}
        for metric_name in ["rewrite_success","paraphrase_success","neighborhood_success"]:
            values = [result["counterfact_metrics"][stage][metric_name]for result in all_results]
            counterfact_metric_summary[stage][metric_name] = mean_or_none(values)
    
    knowledge_group_summary = {}
    for category, results in knowledge_groups.items():
        knowledge_group_summary[category]={}
        for stage in ("pre", "post"):
            knowledge_group_summary[category][stage]={}
            for metric in ("rewrite_success","paraphrase_success","neighborhood_success"):
                values = [result["counterfact_metrics"][stage][metric] for result in results]
                knowledge_group_summary[category][stage][metric] = mean_or_none(values)
    
    diff_group_summary = {}
    for category, results in knowledge_groups.items():
        diff_group_summary[category] = {}
        for stage in ("pre", "post"):
            diff_group_summary[category][stage] = {}
            for metric in ("rewrite_diff","paraphrase_diff","neighborhood_diff"):
                values = [result["counterfact_metrics"][stage][metric] for result in results]
                diff_group_summary[category][stage][metric] = mean_or_none(values)
    
    # размеры групп и число правок, для которых есть с чем сравнивать новый ответ
    group_sizes = {}
    for category, results in knowledge_groups.items():
        group_sizes[category] = {"total": len(results),
                                 "old_answer_usable": sum(result["old_answer_usable"] for result in results)}
    
    with open(RESULTS_PATH,"w",encoding="utf-8") as f:
        json.dump( {"results": all_results,"counterfact_metric_summary": counterfact_metric_summary, "knowledge_group_summary":knowledge_group_summary,"diff_group_summary": diff_group_summary,"group_sizes": group_sizes, "edit_outcome_summary": edit_outcome_summary},f,ensure_ascii=False,indent=4, )
    
    print("RESULTS SAVED")
    del editor
    del edited_model
    del weights_copy
    del model_parameters
    gc.collect()
    torch.cuda.empty_cache()
