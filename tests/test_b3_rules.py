"""Controles de B3 independientes del paquete de EleutherAI."""

import sys

import pytest
from langdetect import DetectorFactory

import ifeval_es_b2 as b2
import ifeval_es_b3 as b3
import instructions_es_b3 as es


@pytest.fixture(autouse=True)
def deterministic_language(monkeypatch):
    monkeypatch.setattr(DetectorFactory, "seed", 0)


def test_registro_completo():
    assert len(b3.INSTRUCTION_DICT_ES) == 25
    assert not b3.NEW_RULES.keys() & b2.INSTRUCTION_DICT_ES.keys()
    for rule, checker in b2.INSTRUCTION_DICT_ES.items():
        if rule in {"es:language:response_language", "es:detectable_format:json_format"}:
            assert issubclass(b3.INSTRUCTION_DICT_ES[rule], checker)
            assert b3.INSTRUCTION_DICT_ES[rule] is not checker
        else:
            assert b3.INSTRUCTION_DICT_ES[rule] is checker
    with pytest.raises(ValueError, match="es:desconocida"):
        b3.build_checker("es:desconocida", {})


def test_tres_reglas_sin_spacy(monkeypatch):
    monkeypatch.setitem(sys.modules, "spacy", None)

    def forbidden(name):
        pytest.fail(f"No corresponde cargar {name}")

    monkeypatch.setattr(es, "load_pipeline", forbidden)
    lower = b3.build_checker("es:change_case:spanish_lowercase", {})
    upper = b3.build_checker("es:change_case:spanish_capital", {})
    text = "mañana iremos a la plaza con los niños para ver cómo vuelan los pájaros."
    assert lower.check_following(text)
    assert not lower.check_following(text.capitalize())
    assert upper.check_following(text.upper())
    assert not upper.check_following(text.upper() + "a")
    assert not upper.check_following(
        "THE CHILDREN ARE PLAYING IN THE PARK WITH THEIR FRIENDS."
    )
    # Sin letras islower falla. En mayúsculas A acepta si langdetect lanza su excepción.
    assert not lower.check_following("12345")
    assert upper.check_following("12345")
    paragraph = b3.build_checker(
        "es:length_constraints:nth_paragraph_first_word",
        {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "fin de semana"},
    )
    assert paragraph.check_following('Primer párrafo.\n\n"FIN de semana," por fin.')
    assert not paragraph.check_following("Primer párrafo.\n\nFin de mes.")
    assert not paragraph.check_following("Primer párrafo.\n\n\n\nFin de semana.")


def test_palabras_y_espacios():
    assert list(es.spanish_words("¡Hola,   mundo! 2026")) == [
        "Hola",
        "  ",
        "mundo",
        "2026",
    ]
    rule = b3.build_checker(
        "es:length_constraints:number_words", {"num_words": 3, "relation": "less than"}
    )
    assert rule.check_following("1. ¡Hola!\n- niño\n* 2026")
    assert not rule.check_following("1. ¡Hola!\n- niño\n* 2026 hoy")


def test_mayusculas_con_tildes():
    rule = b3.build_checker(
        "es:change_case:capital_word_frequency",
        {"capital_frequency": 2, "capital_relation": "at least"},
    )
    assert rule.check_following("¡ÁRBOL! ¿NIÑOS? 123")
    assert not rule.check_following("¡ÁRBOL! ¿Niños? 123")


def test_seleccion_del_modelo_de_oraciones(monkeypatch):
    names = []
    load = es.load_pipeline

    def record(name):
        names.append(name)
        return load(name)

    monkeypatch.setattr(es, "load_pipeline", record)
    rule = b3.build_checker(
        "es:length_constraints:number_sentences",
        {"num_sentences": 2, "relation": "less than"},
    )
    assert rule.check_following("1. Hoy llueve.\n- Mañana sale el sol.")
    assert not rule.check_following(
        "We went to the beach. It was a beautiful day. Then we came home."
    )
    assert rule.check_following("12345")
    assert names == ["es_core_news_sm", "xx_sent_ud_sm", "es_core_news_sm"]


def test_error_de_instalacion(monkeypatch):
    import spacy

    def missing(name):
        raise OSError("Falta el modelo")

    monkeypatch.setattr(spacy, "load", missing)
    es.load_pipeline.cache_clear()
    with pytest.raises(RuntimeError, match="es_core_news_sm"):
        es.spanish_words("Prueba")
