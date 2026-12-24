import csv
import json
import random
import time
from pathlib import Path
import requests


INPUT_PATH = Path(r"C:\Users\User\Downloads\2\medicine.json")
OUT_DIR = Path(r"C:\Users\User\Downloads\2\uniedit_selected")

TOKENIZER_NAME = "Qwen/Qwen3.5-9B-Base"

N_SELECT = 400
MAX_PER_RELATION = 50
MAX_PROMPT_TOKENS = 40   # запрос правки не длиннее этого числа токенов
MIN_ARTICLE_BYTES = 3000 # у понятия должна быть статья английской Википедии не короче
MAX_ALIASES = 5          # сколько вариантов названия понятия брать в перефразировки
MAX_NEIGHBORHOOD = 10     # сколько запросов окружения оставлять
SEED = 42

OUTPUT_JSON = OUT_DIR / "uniedit_medicine_counterfact.json"
OUTPUT_CSV = OUT_DIR / "concepts_medicine.csv"

WIKIDATA_API = "https://www.wikidata.org/w/api.php"
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"

HEADERS = {"User-Agent": "uniedit-dataset/1.0 (student research; email)"}
BATCH = 50      
PAUSE = 0.3     

# Отношения и шаблоны перефразировок ({s} заменяется на название или алиас понятия).
TEMPLATES = {
    "P1995": "The health specialty for {s} is",
    "P2176": "A drug or therapy used for treatment of {s} is",
    "P2175": "{s} is used to treat",
    "P924": "A possible treatment for {s} is",
    "P780": "A symptom or sign of {s} is",
    "P828": "{s} is caused by",
    "P923": "A medical examination used for {s} is",
    "P927": "The anatomical location of {s} is",
    "P769": "A drug that interacts significantly with {s} is",
    "P1909": "A side effect of {s} is",
    "P2293": "A gene genetically associated with {s} is",
    "P1924": "{s} is a vaccine for",
    "P1605": "The natural reservoir of {s} is",
    "P5132": "{s} suggests the existence of",
    "P5131": "A possible medical finding in {s} is",
    "P3354": "{s} is a positive therapeutic predictor for",
    "P3355": "{s} is a negative therapeutic predictor for",
    "P3356": "{s} is a positive diagnostic predictor for",
    "P3359": "{s} is a negative prognostic predictor for",
    "P1057": "{s} is located on",
    "P279": "{s} is a subclass of",
    "P361": "{s} is a part of",
    "P527": "A part of {s} is",
    "P1269": "{s} is a facet of",
    "P171": "The parent taxon of {s} is",
    "P703": "{s} is found in",
    "P366": "{s} is used for",
    "P136": "The genre of {s} is",
    "P50": "The author of {s} is",
    "P123": "{s} was published by",
    "P17": "The country of {s} is",
    "P131": "{s} is located in",
    "P495": "The country of origin of {s} is",
    "P159": "The headquarters of {s} are located in",
    "P463": "{s} is a member of",
    "P749": "The parent organization of {s} is",
    "P452": "The industry of {s} is",
    "P137": "{s} is operated by",
}


# Запросы к Wikidata (допустимые ответы)

def wikidata_entities(ids, props, extra=None):
    result = {}
    ids = sorted(ids)
    for start in range(0, len(ids), BATCH):
        batch = ids[start:start + BATCH]
        params = {"action": "wbgetentities", "ids": "|".join(batch), "props": props,
                  "languages": "en", "format": "json"}
        if extra:
            params.update(extra)
        response = requests.get(WIKIDATA_API, params=params, headers=HEADERS, timeout=60)
        response.raise_for_status()
        entities = response.json().get("entities", {})
        for entity_id in entities:
            if "missing" not in entities[entity_id]:
                result[entity_id] = entities[entity_id]
        print("Wikidata", props, ":", min(start + BATCH, len(ids)), "/", len(ids))
        time.sleep(PAUSE)
    return result


def wikipedia_articles(head_ids):
    import requests

    entities = wikidata_entities(head_ids, "sitelinks", {"sitefilter": "enwiki"})
    titles = {}
    for head_id, entity in entities.items():
        title = entity.get("sitelinks", {}).get("enwiki", {}).get("title")
        if title:
            titles[head_id] = title

    by_title = {}
    title_list = sorted(set(titles.values()))
    for start in range(0, len(title_list), BATCH):
        batch = title_list[start:start + BATCH]
        params = {"action": "query", "format": "json", "prop": "info|pageprops", "ppprop": "disambiguation",
                  "redirects": 1, "titles": "|".join(batch)}
        response = requests.get(WIKIPEDIA_API, params=params, headers=HEADERS, timeout=60)
        response.raise_for_status()
        query = response.json().get("query", {})
        moved = {}
        for key in ("normalized", "redirects"):
            for change in query.get(key, []):
                moved[change["from"]] = change["to"]
        pages = {page.get("title"): page for page in query.get("pages", {}).values()}

        for title in batch:
            final = title
            for _ in range(5):
                if final in moved:
                    final = moved[final]
                else:
                    break
            page = pages.get(final)
            if page and "missing" not in page and "disambiguation" not in page.get("pageprops", {}):
                by_title[title] = {"title": page["title"], "length": page.get("length", 0)}
        print("Википедия:", min(start + BATCH, len(title_list)), "/", len(title_list))
        time.sleep(PAUSE)

    return {head_id: by_title[title] for head_id, title in titles.items() if title in by_title}


def claim_value_ids(entity, property_id):
    ids = []
    for claim in entity.get("claims", {}).get(property_id, []):
        if claim.get("rank") == "deprecated":
            continue
        snak = claim.get("mainsnak", {})
        if snak.get("snaktype") != "value":
            continue
        value = snak.get("datavalue", {}).get("value")
        if isinstance(value, dict) and value.get("id"):
            ids.append(value["id"])
    return ids


def entity_names(entity):
    # название и английские варианты названия сущности
    names = []
    label = entity.get("labels", {}).get("en", {}).get("value")
    if label:
        names.append(label)
    for alias in entity.get("aliases", {}).get("en", []):
        names.append(alias["value"])
    return names


def add_valid_answers(converted, heads, objects):
    # допустимые ответы: ответ из UniEdit и все значения отношения из Wikidata
    stats = {"no_claims": 0, "multi": 0, "max_objects": 0}

    for item in converted:
        property_id = item["requested_rewrite"]["relation_id"]
        own_id = item["target_new_id"]

        object_ids = [own_id]
        if item["head_id"] in heads:
            for object_id in claim_value_ids(heads[item["head_id"]], property_id):
                if object_id not in object_ids:
                    object_ids.append(object_id)
        else:
            stats["no_claims"] += 1

        valid_answers = [item["requested_rewrite"]["target_new"]["str"]]
        valid_answers += item["target_new_aliases"]
        for object_id in object_ids:
            if object_id in objects:
                valid_answers += entity_names(objects[object_id])

        unique = []
        seen = set()
        for name in valid_answers:
            if name.lower() not in seen:
                seen.add(name.lower())
                unique.append(name)

        item["valid_answers"] = unique
        item["valid_object_ids"] = object_ids

        if len(object_ids) > 1:
            stats["multi"] += 1
        stats["max_objects"] = max(stats["max_objects"], len(object_ids))

    return stats



# Отбор данных и сборка файла
def build(records, count_tokens, fetch_entities, get_articles):
    candidates = []
    rejected = {}
    seen_heads = set()

    def reject(reason):
        rejected[reason] = rejected.get(reason, 0) + 1

    for key, record in records:
        edit = record.get("edit", {})
        head = edit.get("head_entity", {})
        prop = edit.get("property", {})
        tail = edit.get("tail_entity", {})
        tail_value = tail.get("value", {})
        if not isinstance(tail_value, dict):
            tail_value = {}

        subject = edit.get("subject", "") or head.get("label", "")
        prompt = edit.get("prompt", "")
        target_new = tail_value.get("label", "")

        if prop.get("id") not in TEMPLATES:
            reject("отношение не из списка")
            continue
        if tail.get("datatype") != "wikibase-item":
            reject("объект не сущность Wikidata")
            continue
        if "Q5" in head.get("P31", []):
            reject("понятие - человек")
            continue
        if not subject or not prompt or not target_new or not head.get("id"):
            reject("нет subject, prompt, ответа или id")
            continue
        if head["id"] in seen_heads:
            reject("повтор понятия")
            continue
        if prompt.count(subject) != 1:
            reject("название в запросе встречается не один раз")
            continue

        # новый ответ не должен быть назван в тексте правки
        prompt_low = prompt.lower()
        leaked = False
        for name in [target_new] + tail_value.get("aliases", []):
            if len(name) >= 4 and name.lower() in prompt_low:
                leaked = True
        if leaked:
            reject("ответ назван в тексте правки")
            continue

        prompt_tokens = count_tokens(prompt)
        if prompt_tokens > MAX_PROMPT_TOKENS:
            reject("запрос длиннее " + str(MAX_PROMPT_TOKENS) + " токенов")
            continue

        # окружение: запросы UniEdit вместе со своими ответами
        neighborhood = []
        for l_key in record.get("locality", {}):
            item = record["locality"][l_key]
            if item.get("prompt") and item.get("target"):
                neighborhood.append({
                    "prompt": item["prompt"],
                    "target": item["target"].split(" (")[0].strip(),  
                })
        if not neighborhood:
            reject("нет запросов окружения")
            continue

        generality = []
        for g_key in record.get("generality", {}):
            item = record["generality"][g_key]
            if item.get("prompt") and item.get("target"):
                generality.append({"prompt": item["prompt"], "target": item["target"]})

        seen_heads.add(head["id"])
        candidates.append({
            "source_id": str(key),
            "head": head,
            "prop": prop,
            "tail_value": tail_value,
            "subject": subject,
            "prompt": prompt,
            "prompt_tokens": prompt_tokens,
            "target_new": target_new,
            "neighborhood": neighborhood[:MAX_NEIGHBORHOOD],
            "generality": generality,
        })

    print("Кандидатов до проверки статей:", len(candidates))
    articles = get_articles(set(cand["head"]["id"] for cand in candidates))
    kept = []
    for cand in candidates:
        article = articles.get(cand["head"]["id"])
        if not article or article["length"] < MIN_ARTICLE_BYTES:
            reject("нет статьи в Википедии (или она короче " + str(MIN_ARTICLE_BYTES) + " байт)")
            continue
        cand["article"] = article
        kept.append(cand)
    candidates = kept

    print("Подходящих кандидатов:", len(candidates))
    for reason in rejected:
        print("  ", reason, ":", rejected[reason])

    # отбор: по кругу по отношениям, не больше MAX_PER_RELATION на каждое
    rng = random.Random(SEED)
    by_relation = {}
    for cand in candidates:
        by_relation.setdefault(cand["prop"]["id"], []).append(cand)

    for rel in by_relation:
        rng.shuffle(by_relation[rel])
        by_relation[rel] = by_relation[rel][:MAX_PER_RELATION]

    print("\nДоступно по отношениям:")
    for rel in sorted(by_relation):
        print("  ", rel, by_relation[rel][0]["prop"].get("label", ""), ":", len(by_relation[rel]))

    selected = []
    relations = sorted(by_relation)
    position = 0
    while len(selected) < N_SELECT:
        added = False
        for rel in relations:
            if position < len(by_relation[rel]) and len(selected) < N_SELECT:
                selected.append(by_relation[rel][position])
                added = True
        if not added:
            break
        position += 1

    print("\nОтобрано:", len(selected))
    if len(selected) < N_SELECT:
        print("ВНИМАНИЕ: подходящих записей меньше, чем", N_SELECT)

    # сборка записей в формате CounterFact
    converted = []
    for i, cand in enumerate(selected):
        case_id = "med_" + str(i)
        head = cand["head"]
        prop = cand["prop"]
        rel = prop["id"]

        # перефразировки: шаблон с названием и вариантами названия понятия
        names = [head.get("label", cand["subject"])]
        for alias in head.get("aliases", []):
            if alias.lower() not in [n.lower() for n in names]:
                names.append(alias)
        names = names[:1 + MAX_ALIASES]
        paraphrases = [TEMPLATES[rel].replace("{s}", n) for n in names]

        converted.append({
            "case_id": case_id,
            "source_id": cand["source_id"],    
            "head_id": head.get("id", ""),
            "wikipedia_title": cand["article"]["title"],
            "requested_rewrite": {
                "prompt": cand["prompt"].replace("{", "{{").replace("}", "}}"),
                "relation_id": rel,
                "subject": cand["subject"],
                "target_true": {"str": ""},
                "target_new": {"str": cand["target_new"]},
            },
            "target_new_id": cand["tail_value"].get("id", ""),
            "target_new_aliases": cand["tail_value"].get("aliases", []),
            "paraphrase_prompts": paraphrases,
            "neighborhood_prompts": [n["prompt"] for n in cand["neighborhood"]],
            "neighborhood_targets": [n["target"] for n in cand["neighborhood"]],
            "attribute_prompts": [],
            "generation_prompts": [],
            "uniedit_generality": cand["generality"],
        })

    head_ids = set(item["head_id"] for item in converted)
    heads = fetch_entities(head_ids, "claims")

    object_ids = set()
    for item in converted:
        object_ids.add(item["target_new_id"])
        if item["head_id"] in heads:
            for object_id in claim_value_ids(heads[item["head_id"]], item["requested_rewrite"]["relation_id"]):
                object_ids.add(object_id)
    objects = fetch_entities(object_ids, "labels|aliases")

    stats = add_valid_answers(converted, heads, objects)

    # таблица понятий
    concept_rows = []
    for item, cand in zip(converted, selected):
        head = cand["head"]
        concept_rows.append({
            "case_id": item["case_id"],
            "source_id": item["source_id"],
            "head_id": item["head_id"],
            "wikipedia_title": cand["article"]["title"],
            "wikipedia_bytes": cand["article"]["length"],
            "head_label": head.get("label", ""),
            "head_aliases": " | ".join(head.get("aliases", [])),
            "head_description": head.get("description", ""),
            "head_type_P31": " | ".join(head.get("P31", [])),
            "property_id": cand["prop"]["id"],
            "property_label": cand["prop"].get("label", ""),
            "single_value": cand["prop"].get("single_value", ""),
            "edit_prompt": cand["prompt"],
            "prompt_tokens": cand["prompt_tokens"],
            "target_new": cand["target_new"],
            "target_new_id": item["target_new_id"],
            "target_new_aliases": " | ".join(item["target_new_aliases"]),
            "n_valid_objects": len(item["valid_object_ids"]),
            "n_neighborhood": len(item["neighborhood_prompts"]),
            "n_generality": len(cand["generality"]),
        })

    return converted, concept_rows, stats

if __name__ == "__main__":
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

    def count_tokens(text):
        return len(tokenizer(text)["input_ids"])

    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        source_data = json.load(file)

    if isinstance(source_data, dict):
        records = list(source_data.items())
    else:
        records = list(enumerate(source_data))
    print("Всего записей в файле:", len(records))

    converted, concept_rows, stats = build(records, count_tokens, wikidata_entities, wikipedia_articles)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
        json.dump(converted, file, ensure_ascii=False, indent=2)

    with open(OUTPUT_CSV, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(concept_rows[0].keys()))
        writer.writeheader()
        writer.writerows(concept_rows)

    print("\nРаспределение отобранных по отношениям:")
    counts = {}
    for row in concept_rows:
        name = row["property_id"] + " " + row["property_label"]
        counts[name] = counts.get(name, 0) + 1
    for name in sorted(counts):
        print("  ", name, ":", counts[name])

    print("\nПонятий без данных в Wikidata:", stats["no_claims"])
    print("Правок с несколькими верными объектами:", stats["multi"], "из", len(converted))
    print("Максимум объектов у одной правки:", stats["max_objects"])

    tokens = [row["prompt_tokens"] for row in concept_rows]
    print("Токенов в запросе правки: среднее", round(sum(tokens) / len(tokens), 1), "| максимум", max(tokens))

    print("\nJSON:", OUTPUT_JSON)
    print("Таблица понятий:", OUTPUT_CSV)
