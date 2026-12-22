"""Ejemplos con resultados fijos para cada adaptación, sin importar EleutherAI."""

import pytest

import instructions_es as es


@pytest.mark.parametrize(
    "relation,expected",
    [
        ("at least", [False, True, True]),
        ("less than", [True, True, False]),
    ],
)
def test_limites_de_frecuencia(relation, expected):
    word = es.KeywordFrequencyChecker("es:keywords:frequency")
    word.build_description(keyword="sol", frequency=2, relation=relation)
    assert [
        word.check_following(t) for t in ("Sol", "sol SOLES", "Sol SOL sol")
    ] == expected
    letter = es.LetterFrequencyChecker("es:keywords:letter_frequency")
    letter.build_description(letter="t", let_frequency=2, let_relation=relation)
    assert [letter.check_following(t) for t in ("T", "tT", "TTt")] == expected


def test_idioma(monkeypatch):
    from langdetect import DetectorFactory

    monkeypatch.setattr(DetectorFactory, "seed", 0)
    checker = es.ResponseLanguageChecker("es:language:response_language")
    checker.build_description(language="ca")
    assert checker.check_following(
        "Avui fa molt bon temps i els nens juguen al carrer amb els seus amics."
    )
    assert not checker.check_following(
        "The children are playing in the street with their friends this afternoon."
    )
    # A aprueba cuando langdetect no puede identificar ningún idioma.
    assert checker.check_following("12345")


def test_vinetas():
    checker = es.BulletListChecker("es:detectable_format:number_bullet_lists")
    checker.build_description(num_bullets=2)
    assert checker.check_following("* Sol\n  * Mar\n- Río\n**Título**")
    assert not checker.check_following("- Sol\n- Mar")


def test_respuesta_restringida():
    checker = es.ConstrainedResponseChecker("es:detectable_format:constrained_response")
    checker.build_description()
    for text in ("Sí.", "No.", "Quizás.", "Respondo que Sí. Gracias."):
        assert checker.check_following(text)
    for text in ("sí.", "Si.", "Sí", "Yes.", "Tal vez."):
        assert not checker.check_following(text)


def test_posdata():
    checker = es.PostscriptChecker("es:detectable_content:postscript")
    checker.build_description(postscript_marker="P.D.")
    assert checker.check_following("Gracias.\np. D. Hasta pronto")
    assert checker.check_following("P.D. Hasta pronto")
    assert not checker.check_following("PXDX Hasta pronto")
    checker.build_description(postscript_marker="Nota")
    assert checker.check_following("Gracias.\nNOTA final")


def test_frase_final():
    checker = es.EndChecker("es:startend:end_checker")
    checker.build_description(end_phrase="Un saludo")
    assert checker.check_following('  "UN SALUDO."  ')
    assert not checker.check_following("Un saludo..")
    # Caso real de la fila 1705.
    phrase = "Espero que esté de acuerdo conmigo."
    checker.build_description(end_phrase=phrase)
    assert not checker.check_following(phrase)
    assert checker.check_following(phrase + ".")


def test_registro_sin_reemplazar_b1():
    from lighteval.tasks.tasks.ifeval.instructions_registry import INSTRUCTION_DICT

    import ifeval_es_b1 as b1
    import ifeval_es_b2 as b2

    assert len(b1.INSTRUCTION_DICT_ES) == 12
    assert len(b2.ADAPTED_RULES) == 7
    assert len(b2.INSTRUCTION_DICT_ES) == 19
    for rule, checker in b1.INSTRUCTION_DICT_ES.items():
        assert b2.INSTRUCTION_DICT_ES[rule] is checker
    for rule, checker in b2.ADAPTED_RULES.items():
        base = INSTRUCTION_DICT[rule.removeprefix("es:")]
        assert checker is not base and issubclass(checker, base)


def test_rechaza_consignas_incompletas():
    import ifeval_es_b2 as b2

    row = {
        "key": 0,
        "prompt": "Prueba",
        "instruction_id_list": [
            "es:detectable_format:constrained_response",
            "es:change_case:spanish_lowercase",
        ],
        "kwargs": [{}, {}],
    }
    assert not b2.supports_row(row)
    with pytest.raises(ValueError, match="es:change_case:spanish_lowercase"):
        b2.check_rules(b2.ifeval_es_b2.prompt_function(row), ["Sí."])


def test_cada_regla_puede_usar_una_variante_distinta():
    from lighteval.metrics import apply_metric
    from lighteval.models.model_output import ModelResponse

    import ifeval_es_b2 as b2

    row = {
        "key": 0,
        "prompt": "Usá una viñeta y evitá la palabra Sol.",
        "instruction_id_list": [
            "es:detectable_format:number_bullet_lists",
            "es:keywords:forbidden_words",
        ],
        "kwargs": [{"num_bullets": 1}, {"forbidden_words": ["Sol"]}],
    }
    task = b2.ifeval_es_b2
    response = ModelResponse(text=["* Sol\nMar"])
    (score,) = apply_metric([response], [task.prompt_function(row)], task.metrics)
    assert score == {
        "inst_level_strict_acc": [True, False],
        "prompt_level_strict_acc": False,
        "inst_level_loose_acc": [True, True],
        "prompt_level_loose_acc": True,
    }
