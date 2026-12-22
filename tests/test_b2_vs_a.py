"""Paridad de las cuatro métricas de A y B2 usando datos locales y texto fijo."""

import random
from pathlib import Path

import pytest
import torch
from langdetect import DetectorFactory
from lighteval.metrics import apply_metric
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.registry import Registry

import ifeval_es_b2 as b2
from ifeval_es import load_reference_scorer

ROOT = Path(__file__).resolve().parents[1]
COUNTS = {
    "es:keywords:frequency": 42,
    "es:keywords:letter_frequency": 33,
    "es:language:response_language": 31,
    "es:detectable_format:number_bullet_lists": 31,
    "es:detectable_format:constrained_response": 10,
    "es:detectable_content:postscript": 26,
    "es:startend:end_checker": 26,
}

# Texto de control en cada idioma solicitado. Lo esperado es el dictamen de A,
# incluso si el detector no reconoce el idioma.
LANGUAGE_SAMPLES = {
    "cy": "Mae'r plant yn chwarae yn yr ardd a'r haul yn tywynnu yn yr awyr.",
    "el": "Τα παιδιά παίζουν στον κήπο και ο ήλιος λάμπει στον ουρανό.",
    "ca": "Avui fa molt bon temps i els nens juguen al carrer amb els seus amics.",
    "fa": "امروز هوا خیلی خوب است و بچه ها در باغ بازی می کنند.",
    "vi": "Hôm nay trời rất đẹp và các em nhỏ đang chơi trong vườn.",
    "ro": "Copiii se joacă în grădină și soarele strălucește pe cer.",
    "ru": "Сегодня хорошая погода и дети играют в саду со своими друзьями.",
    "sw": "Watoto wanacheza bustanini na jua linawaka angani leo.",
    "sv": "Barnen leker i trädgården och solen skiner på himlen.",
    "bg": "Децата играят в градината и слънцето грее на небето.",
    "da": "Børnene leger i haven og solen skinner på himlen.",
    "pt": "As crianças estão brincando no jardim e o sol está brilhando no céu.",
    "gl": "Os nenos están xogando no xardín e o sol brilla no ceo.",
    "de": "Die Kinder spielen heute mit ihren Freunden im Garten.",
    "eu": "Haurrak lorategian jolasten ari dira eta eguzkia zeruan dago.",
    "it": "I bambini giocano in giardino e il sole splende nel cielo.",
    "ar": "يلعب الأطفال في الحديقة والشمس تشرق في السماء اليوم.",
    "nl": "De kinderen spelen in de tuin en de zon schijnt aan de hemel.",
    "ko": "오늘은 날씨가 좋고 아이들이 정원에서 친구들과 놀고 있습니다.",
    "sr": "Деца се играју у башти и сунце сија на небу.",
    "fi": "Lapset leikkivät puutarhassa ja aurinko paistaa taivaalla.",
    "th": "วันนี้อากาศดีมากและเด็กๆ กำลังเล่นอยู่ในสวนกับเพื่อนๆ",
    "lt": "Vaikai žaidžia sode ir saulė šviečia danguje.",
    "hu": "A gyerekek a kertben játszanak és süt a nap az égen.",
}


@pytest.fixture(scope="module")
def tasks():
    assert torch.version.cuda is None
    import spacy

    spacy.require_cpu()
    load_reference_scorer()
    a = Registry(
        tasks="ifeval-es", custom_tasks=str(ROOT / "ifeval_es.py")
    ).load_tasks()["ifeval-es|0"]
    b = Registry(
        tasks="ifeval-es-b2", custom_tasks=str(ROOT / "ifeval_es_b2.py")
    ).load_tasks()["ifeval-es-b2|0"]
    assert a.dataset_revision == b.dataset_revision
    return a, b


@pytest.fixture(autouse=True)
def same_seed(monkeypatch):
    state = random.getstate()
    monkeypatch.setattr(DetectorFactory, "seed", 0)
    random.seed(0)
    yield
    random.setstate(state)


def examples(rule, params):
    match rule:
        case "es:keywords:frequency" | "es:keywords:letter_frequency":
            token = params.get("keyword") or params["letter"]
            n = params.get("frequency") or params["let_frequency"]
            base = (token.upper() + " ") * n
            cases = [base, base + token, (token + " ") * (n - 1) + "…", token * n]
        case "es:language:response_language":
            cases = [
                LANGUAGE_SAMPLES[params["language"]],
                "El día está soleado y los niños juegan en el patio.",
                "12345",
                "Sí.",
            ]
        case "es:detectable_format:number_bullet_lists":
            n = params["num_bullets"]
            base = "* Sol\n" * n
            cases = [base, "- Sol\n" * n, base + "* Mar", base + "**Luna**"]
        case "es:detectable_format:constrained_response":
            cases = ["Sí.", "No.", "Quizás.", "Sí"]
        case "es:detectable_content:postscript":
            cases = [
                params["postscript_marker"] + " Gracias",
                "P. D. Gracias",
                "pXdX Gracias",
                "Adiós",
            ]
        case "es:startend:end_checker":
            end = params["end_phrase"]
            cases = [end + ".", end, f'"{end.upper()}."', end + " Fin"]
        case _:
            # Consignas completas que ya estaban en B1.
            cases = ['"Hola"', "<<Título>>", '{"texto": "Sol"}', "Hola, mundo"]
    first = cases[0]
    return cases + ["Introducción\n" + first, first + "\nFin", f"**{first}**", "   "]


def compare(tasks, original, local, texts):
    a, b = tasks
    responses = [ModelResponse(text=[t]) for t in texts]
    before = random.getstate()
    expected = apply_metric(responses, [original] * len(texts), a.metrics)
    after = random.getstate()
    random.setstate(before)
    actual = apply_metric(responses, [local] * len(texts), b.metrics)
    assert random.getstate() == after, original.specific
    for text, ref, score in zip(texts, expected, actual, strict=True):
        assert score == ref, (original.specific, text, ref, score)
    return actual


def isolated(doc, rule, params):
    return {
        "key": doc.specific["key"],
        "prompt": doc.query,
        "instruction_id_list": [rule],
        "kwargs": [params],
    }


@pytest.mark.parametrize("rule", COUNTS)
def test_adaptacion(tasks, rule):
    a, b = tasks
    comparisons = 0
    for doc in a.eval_docs():
        for kind, params in zip(
            doc.specific["instructions_id_list"], doc.specific["kwargs"], strict=True
        ):
            if kind == rule:
                row = isolated(doc, rule, params)
                scores = compare(
                    tasks, a.formatter(row), b.formatter(row), examples(rule, params)
                )
                comparisons += len(scores)
    assert comparisons == 8 * COUNTS[rule]
    print(f"{rule} · {comparisons} comparaciones")


@pytest.mark.parametrize("key,text", [(1122, "yyyy"), (1129, "yyyyyy")])
def test_sorteo_independiente_por_modo(tasks, key, text):
    a, b = tasks
    doc = next(doc for doc in a.eval_docs() if str(doc.specific["key"]) == str(key))
    rule = "es:keywords:letter_frequency"
    params = doc.specific["kwargs"][doc.specific["instructions_id_list"].index(rule)]
    row = isolated(doc, rule, params)
    for seed in (0, 1, 42):
        random.seed(seed)
        (score,) = compare(tasks, a.formatter(row), b.formatter(row), [text])
        if seed == 0:
            assert score["inst_level_strict_acc"] == [True]
            assert score["inst_level_loose_acc"] == [False]


def test_consignas_completas(tasks):
    a, b = tasks
    by_key = {doc.specific["key"]: doc for doc in a.eval_docs()}
    docs = b.get_docs()
    assert len(by_key) == 541
    assert len(docs) == 365
    assert sum(len(d.specific["instructions_id_list"]) for d in docs) == 510
    assert {d.specific["key"] for d in docs} == {
        k
        for k, doc in by_key.items()
        if set(doc.specific["instructions_id_list"]) <= b2.INSTRUCTION_DICT_ES.keys()
    }
    results = []
    for doc in docs:
        original = by_key[doc.specific["key"]]
        assert original.query == doc.query and original.specific == doc.specific
        pairs = zip(
            doc.specific["instructions_id_list"], doc.specific["kwargs"], strict=True
        )
        pair = next((p for p in pairs if p[0] in COUNTS), (None, {}))
        results.extend(compare(tasks, original, doc, examples(*pair)))
    assert len(results) == 365 * 8
    for key, fn in a.aggregation().items():
        values = [r[key] for r in results]
        assert fn(values) == pytest.approx(b.aggregation()[key](values))
    print(f"{len(docs)} consignas completas · {len(results)} comparaciones")


def test_posdata_y_frase_final_1705(tasks):
    a, b = tasks
    original = next(d for d in a.eval_docs() if str(d.specific["key"]) == "1705")
    local = next(d for d in b.get_docs() if str(d.specific["key"]) == "1705")
    assert original.specific["instructions_id_list"] == [
        "es:detectable_content:postscript",
        "es:startend:end_checker",
    ]
    body = "Estimada directora:\nQuisiera solicitar una revisión salarial.\n"
    end = body + "P.P.D. Espero que esté de acuerdo conmigo."
    scores = compare(tasks, original, local, [end, end + ".", end + ".\nFin"])
    assert [s["inst_level_strict_acc"] for s in scores] == [
        [True, False],
        [True, True],
        [True, False],
    ]
    assert [s["inst_level_loose_acc"] for s in scores] == [
        [True, False],
        [True, True],
        [True, True],
    ]
