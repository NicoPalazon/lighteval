"""Auditoría de caja negra con parámetros reales. No modifica los correctores."""

import random
import sys
import unicodedata

import pytest
from langdetect import DetectorFactory
from lighteval.models.model_output import ModelResponse

from auditar_b3 import RELATIONS, TASKS, compare, load_rows, score
from ifeval_es_b3 import INSTRUCTION_DICT_ES

ES = "mañana iremos a la plaza con los niños para ver cómo vuelan los pájaros."
# Clave, respuesta que pasa en estricto y respuesta de control que falla.
# Se aísla una sola instrucción. El resto de la fila no interviene en estos ejemplos.
BASES = {
    "punctuation:no_comma": (1000, "a，b", "a,b"),
    "detectable_format:number_highlighted_sections": (
        1000,
        "**Á** y *ñ* y **☀**",
        "* * y *ñ* y **☀**",
    ),
    "length_constraints:number_words": (
        3442,
        " ".join(["sol"] * 20),
        " ".join(["sol"] * 21),
    ),
    "detectable_content:number_placeholders": (1005, "[á]" * 12, "[á]" * 11 + "[\n]"),
    "combination:repeat_prompt": (1012, None, "Prefijo incorrecto"),
    "detectable_format:title": (1012, "<<Título>>", "<<Tí\ntulo>>"),
    "change_case:spanish_lowercase": (1019, ES, ES.capitalize()),
    "detectable_format:number_bullet_lists": (102, "* Á\n* Ñ\n* É", "- Á\n* Ñ\n* É"),
    "change_case:spanish_capital": (1021, ES.upper(), ES.upper() + "ñ"),
    "detectable_format:multiple_sections": (
        1021,
        "PÁRRAFO 1\nPÁRRAFO ٢",
        "PÁRRAFO I\nPÁRRAFO ٢",
    ),
    "change_case:capital_word_frequency": (1040, "ÁRBOL " * 10, "ÁRBOL " * 11),
    "startend:quotation": (1040, '"sol"', "“sol”"),
    "keywords:existence": (1069, "correlacionados EXPERIMENTANDO", "correlacionados"),
    "detectable_format:json_format": (2395, '{"ñ":null}', '{"ñ":null,}'),
    "length_constraints:number_paragraphs": (1082, "Uno***Dos", "Uno******Dos"),
    "combination:two_responses": (1098, "Uno******Dos", "Uno****** Uno "),
    "language:response_language": (
        1259,
        "Avui fa molt bon temps i els nens juguen al carrer amb els seus amics.",
        ES,
    ),
    "keywords:letter_frequency": (1130, "Tt", "Ttt"),
    "startend:end_checker": (
        1705,
        "Espero que esté de acuerdo conmigo..",
        "Espero que esté de acuerdo conmigo.",
    ),
    "keywords:forbidden_words": (1132, "rockero", "rock!"),
    "keywords:frequency": (1153, "historia HISTORIAS", "historia"),
    "length_constraints:number_sentences": (
        1174,
        "Hoy sale el sol. " * 6,
        "Hoy sale el sol. " * 7,
    ),
    "detectable_content:postscript": (1219, "p. D. Hasta pronto", "pXdX Hasta pronto"),
    "length_constraints:nth_paragraph_first_word": (
        1609,
        '"Fin de semana," hoy.\n\nDos\n\nTres\n\nCuatro',
        "Fin.\n\nDos\n\nTres\n\nCuatro",
    ),
    "detectable_format:constrained_response": (227, "Sí.", "Si."),
}


@pytest.fixture(scope="module")
def rows():
    return {r["key"]: r for r in load_rows()}


def test_cobertura(rows):
    assert {"es:" + r for r in BASES} == set(INSTRUCTION_DICT_ES)
    counts = 0
    for row in rows.values():
        assert row["instruction_id_list"]
        for rule, params in zip(row["instruction_id_list"], row["kwargs"], strict=True):
            if rule in RELATIONS:
                assert params.get(RELATIONS[rule]) in {"less than", "at least"}
                counts += 1
    assert counts == 204


@pytest.mark.parametrize("suffix", BASES)
def test_mutaciones(rows, suffix):
    key, good, bad = BASES[suffix]
    row = rows[key]
    rule = "es:" + suffix
    idx = row["instruction_id_list"].index(rule)
    params = row["kwargs"][idx]
    if good is None:
        good = params["prompt_to_repeat"] + "\nRespuesta."
    isolated = dict(row, instruction_id_list=[rule], kwargs=[params])
    texts = [
        good,
        bad,
        "Inicio\r\n" + good + "\r\nFin",
        "**" + good + "**",
        "\ufeff" + good,
        unicodedata.normalize("NFD", good),
        good.replace(" ", "\u00a0"),
        good.replace("\n", "\r\n"),
        " \t" + good + "\u2003",
        good + "\u200b",
    ]
    for i, text in enumerate(texts):
        pair, same = compare(isolated, ModelResponse(text=[text]), seed=key + i)
        assert "error" not in pair["A"] and pair["A"] == pair["B3"] and same, (
            key,
            text,
            pair,
        )
        if i < 2:
            assert pair["A"]["prompt_level_strict_acc"] is (i == 0), (key, text, pair)


def test_traza_de_variantes(rows):
    """Observar las llamadas reales sin sustituir el código de A ni de B3."""
    from lm_eval.tasks.ifeval.multilingual.instructions import es_instructions

    methods = {
        es_instructions.JsonFormat.check_following.__code__,
        INSTRUCTION_DICT_ES[
            "es:detectable_format:json_format"
        ].check_following.__code__,
    }
    text = "*Inicio*\r\n  **inválido**  \r\n*Fin*"
    expected = [
        text,
        "Inicio\r\n  inválido  \r\nFin",
        "**inválido**  \r\n*Fin*",
        "*Inicio*\r\n  **inválido**",
        "**inválido**",
        "inválido  \r\nFin",
        "Inicio\r\n  inválido",
        "inválido",
    ]
    calls = []

    def trace(frame, event, arg):
        if event == "call" and frame.f_code in methods:
            calls.append(frame.f_locals["value"])

    for task in TASKS.values():
        calls.clear()
        previous = sys.getprofile()
        try:
            sys.setprofile(trace)
            score(task, rows[2395], ModelResponse(text=[text]))
        finally:
            sys.setprofile(previous)
        # Un intento estricto y ocho flexibles, todos con JSON inválido.
        assert calls == [text, *expected]


def test_orden_y_azar(rows):
    """Una única semilla por recorrido permite detectar si se desfasan los sorteos."""
    keys = [1000, 1005, 1021, 1122, 1129, 1040, 1019, 2395]
    order = keys.copy()
    random.Random(87).shuffle(order)
    old_state = random.getstate()
    old_lang = DetectorFactory.seed
    try:
        DetectorFactory.seed = 0
        for sequence in (keys, order, keys[::-1]):
            for seed in (0, 1, 42):
                results = []
                for task in TASKS.values():
                    random.seed(seed)
                    scores = [
                        score(
                            task,
                            rows[key],
                            ModelResponse(
                                text=["yyyyyy" if key in (1122, 1129) else "la plaza"]
                            ),
                        )
                        for key in sequence
                    ]
                    results.append((scores, random.getstate()))
                assert results[0] == results[1]
    finally:
        random.setstate(old_state)
        DetectorFactory.seed = old_lang


def test_idioma_con_semillas_controladas(rows):
    for seed, expected in [(0, True), (1, False)]:
        pair, same = compare(
            rows[1019], ModelResponse(text=["la plaza"]), seed=0, language_seed=seed
        )
        assert same and pair["A"] == pair["B3"]
        assert pair["A"]["prompt_level_strict_acc"] is expected
        assert pair["A"]["prompt_level_loose_acc"] is expected


def test_json_largo_y_numeros(rows):
    # Objetos y arreglos dentro de una profundidad normal. No fijar en el test
    # el punto de recursión extremo, que depende de la pila del proceso.
    for text in (
        "[" * 128 + "0" + "]" * 128,
        '{"a":1,"a":null,"niño":"\\u00f1"}',
        '{"numero":' + "9" * 5000 + "}",
        '{"control":"\0"}',
        "\ufeff" + '{"a":1}',
        "Aquí va\n**" + '{"a":1}' + "**\nFin",
    ):
        pair, same = compare(rows[2395], ModelResponse(text=[text]), 0)
        assert "error" not in pair["A"] and pair["A"] == pair["B3"] and same
    assert pair["A"]["inst_level_strict_acc"] == [False, True]
    assert pair["A"]["inst_level_loose_acc"] == [True, True]


def test_limite_de_spacy(rows):
    # Una cadena que excede el límite de entrada produce un error en ambas vías.
    # El detector de idioma no interviene en la fila de conteo de palabras.
    from instructions_es_b3 import load_pipeline

    limit = load_pipeline("es_core_news_sm").max_length
    pair, _ = compare(rows[3442], ModelResponse(text=["x" * (limit + 1)]), 0)
    for result in pair.values():
        assert result["error"] == "ValueError"
        assert "E088" in result["detalle"]


def test_formato_invalido_b3(rows):
    from auditar_b3 import invalid_inputs

    for pair in invalid_inputs(rows[1130]).values():
        assert pair["B3"]["error"] == "ValueError"
