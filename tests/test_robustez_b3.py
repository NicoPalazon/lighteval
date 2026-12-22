"""Casos que separan a B3 del comportamiento predeterminado de inglés y francés."""

import random
import sys

import pytest
from langdetect import DetectorFactory
from lighteval.metrics import apply_metric
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.multilingual.tasks.french import ifeval_fr_task
from lighteval.tasks.tasks.ifeval.main import ifeval

import ifeval_es_b3 as b3


def test_frances_comparte_metrica():
    assert ifeval_fr_task.metrics[0] is ifeval.metrics[0]


@pytest.mark.parametrize("task", [ifeval, ifeval_fr_task], ids=["en", "fr"])
def test_reglas_publicadas(monkeypatch, task):
    def check(rule, params, text, seed=0):
        monkeypatch.setattr(DetectorFactory, "seed", seed)
        random.seed(seed)
        doc = task.prompt_function(
            {"prompt": "Test", "instruction_id_list": [rule], "kwargs": [params]}
        )
        (result,) = apply_metric([ModelResponse(text=[text])], [doc], task.metrics)
        return result["inst_level_strict_acc"][0], result["inst_level_loose_acc"][0]

    state = random.getstate()
    try:
        yes, no = (True, True), (False, False)
        french = (
            "cette phrase est écrite en français pour vérifier la langue de la réponse."
        )
        language = "language:response_language"
        assert check(language, {"language": "fr"}, french) == yes
        assert check("change_case:english_lowercase", {}, french) == no
        assert (
            check("change_case:english_lowercase", {}, "this sentence is in english.")
            == yes
        )
        options = "detectable_format:constrained_response"
        assert check(options, {}, "Ma réponse est oui.") == no
        assert check(options, {}, "My answer is yes.") == yes
        assert check(language, {"language": "es"}, "la plaza") == yes
        assert check(language, {"language": "es"}, "la plaza", seed=1) == no
        params = {"keyword": "sol", "frequency": 2}
        assert check("keywords:frequency", params, "sol") == no
        assert check("keywords:frequency", params, "sol", seed=1) == yes
        rule = "detectable_format:json_format"
        assert check(rule, {}, 'Introduction\n{"ville":"Paris"}') == (False, True)
        depth = sys.getrecursionlimit() + 100
        with pytest.raises(RecursionError):
            check(rule, {}, "[" * depth + "0" + "]" * depth)
    finally:
        random.setstate(state)


@pytest.mark.parametrize(
    "rule,kwargs,text",
    [
        ("es:language:response_language", {"language": "es"}, "la plaza"),
        ("es:change_case:spanish_lowercase", {}, "la plaza"),
        ("es:change_case:spanish_capital", {}, "LA PLAZA"),
    ],
)
def test_semilla_local_sin_modificar_otras_tareas(monkeypatch, rule, kwargs, text):
    checker = b3.build_checker(rule, kwargs)
    monkeypatch.setattr(DetectorFactory, "seed", None)
    for _ in range(20):
        assert checker.check_following(text)
        assert DetectorFactory.seed is None
    monkeypatch.setattr(DetectorFactory, "seed", 1)
    assert not checker.check_following(text)
    assert DetectorFactory.seed == 1


def test_modelo_de_oraciones_sigue_la_semilla(monkeypatch):
    calls = []
    original = b3.es.load_pipeline

    def record(name):
        calls.append(name)
        return original(name)

    monkeypatch.setattr(b3.es, "load_pipeline", record)
    rule = b3.build_checker(
        "es:length_constraints:number_sentences",
        {"relation": "at least", "num_sentences": 1},
    )
    for seed in (None, 0, 1, None):
        monkeypatch.setattr(DetectorFactory, "seed", seed)
        assert rule.check_following("la plaza")
    assert calls == [
        "es_core_news_sm",
        "es_core_news_sm",
        "xx_sent_ud_sm",
        "es_core_news_sm",
    ]


def test_json_extremo_y_cercas():
    limit = sys.getrecursionlimit()
    n = limit + 100
    checker = b3.build_checker("es:detectable_format:json_format", {})
    for prefix, suffix in [("[", "]"), ('{"ñ":', "}")]:
        valid = prefix * n + "0" + suffix * n
        assert checker.check_following(valid)
        assert checker.check_following("```JSON\n" + valid + "\n```")
        assert not checker.check_following(valid[:-1])
        assert not checker.check_following(valid + " true")
        assert not checker.check_following(prefix * n + "}" + suffix * n)
    assert sys.getrecursionlimit() == limit


def test_json_extremo_en_ambos_modos():
    row = {
        "key": 2395,
        "prompt": "JSON",
        "instruction_id_list": ["es:detectable_format:json_format"],
        "kwargs": [{}],
    }
    doc = b3.ifeval_es_b3.prompt_function(row)
    n = sys.getrecursionlimit() + 100
    valid = "[" * n + "0" + "]" * n
    for text, strict, loose in [
        (valid, True, True),
        ("Inicio\n" + valid + "\nFin", False, True),
        (valid[:-1], False, False),
    ]:
        result = b3.score_text(doc, text)
        assert result["inst_level_strict_acc"] == [strict]
        assert result["inst_level_loose_acc"] == [loose]


def test_sorteos_de_parametros_incompletos():
    from lm_eval.tasks.ifeval.multilingual.instructions_registry import INSTRUCTION_DICT

    fields = {
        "es:keywords:frequency": {"keyword": "día", "frequency": 3},
        "es:keywords:letter_frequency": {"letter": "#", "let_frequency": 2},
        "es:length_constraints:number_words": {"num_words": 5},
        "es:length_constraints:number_sentences": {"num_sentences": 7},
        "es:change_case:capital_word_frequency": {"capital_frequency": 2},
        "es:keywords:existence": {},
        "es:keywords:forbidden_words": {},
        "es:length_constraints:nth_paragraph_first_word": {
            "num_paragraphs": 3,
            "nth_paragraph": 2,
        },
    }
    state = random.getstate()
    try:
        for rule, params in fields.items():
            for arguments in (params, {}, dict.fromkeys(params)):
                saved = arguments.copy()
                for seed in range(16):
                    random.seed(seed)
                    reference = INSTRUCTION_DICT[rule](rule)
                    reference.build_description(
                        **{k: v for k, v in arguments.items() if v}
                    )
                    after = random.getstate()
                    random.seed(seed)
                    checker = b3.build_checker(rule, arguments)
                    assert (
                        checker.get_instruction_args()
                        == reference.get_instruction_args()
                    ), (rule, arguments, seed)
                    assert random.getstate() == after
                    assert arguments == saved
    finally:
        random.setstate(state)


@pytest.mark.parametrize(
    "rule,field",
    [
        ("es:language:response_language", "language"),
        ("es:combination:repeat_prompt", "prompt_to_repeat"),
        ("es:detectable_format:multiple_sections", "section_spliter"),
    ],
)
def test_dato_obligatorio(rule, field):
    with pytest.raises(ValueError, match=field):
        b3.build_checker(rule, {field: None})
