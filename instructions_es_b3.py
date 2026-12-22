# Copyright 2024 The Google Research Authors.
# SPDX-License-Identifier: Apache-2.0
# Adaptado de EleutherAI/lm-evaluation-harness 65a25f43,
# lm_eval/tasks/ifeval/multilingual/{instructions/es_instructions.py,
# instruction_utils/es_instructions_util.py}. Se reutilizan clases de Lighteval
# y se difiere la carga de los modelos de spaCy.

"""Reglas de español para el conjunto completo de IFEval."""

import re
import string
import unicodedata
from functools import lru_cache

import langdetect
from lighteval.tasks.tasks.ifeval import instructions as common

from instructions_es import meets_frequency


def is_spanish(text: str) -> bool:
    try:
        return langdetect.detect(text) == "es"
    except langdetect.LangDetectException:
        # La referencia da por válida la comprobación de idioma si falla la detección.
        return True


class _SpanishCaseChecker(common.Instruction):
    def get_instruction_args(self):
        return None

    def get_instruction_args_keys(self):
        return []


class LowercaseLettersSpanishChecker(_SpanishCaseChecker):
    def build_description(self) -> str:
        return "Respondé en español y en minúsculas."

    def check_following(self, value: str) -> bool:
        return value.islower() and is_spanish(value)


class CapitalLettersSpanishChecker(_SpanishCaseChecker):
    def build_description(self) -> str:
        return "Respondé en español y en mayúsculas."

    def check_following(self, value: str) -> bool:
        normalized = unicodedata.normalize("NFKD", value)
        uppercase = all(
            c.isupper()
            for c in normalized
            if c.isalpha() and not unicodedata.combining(c)
        )
        # Solo se normaliza para revisar las letras. A detecta sobre el original.
        return uppercase and is_spanish(value.lower())


_DELETE_PUNCTUATION = str.maketrans("", "", string.punctuation)


class ParagraphFirstWordCheck(common.ParagraphFirstWordCheck):
    def check_following(self, value: str) -> bool:
        paragraphs = value.split("\n\n")
        count = sum(bool(p.strip()) for p in paragraphs)
        if count != self._num_paragraphs or self._nth_paragraph > count:
            return False
        # A descuenta bloques vacíos al contar, pero conserva sus índices.
        paragraph = paragraphs[self._nth_paragraph - 1].strip()
        if not paragraph:
            return False
        expected = self._first_word.split()
        prefix = paragraph.split()[: len(expected)]
        return [
            word.translate(_DELETE_PUNCTUATION).lower() for word in prefix
        ] == expected


@lru_cache(maxsize=2)
def load_pipeline(name: str):
    """Solo cargar el modelo que requiere la regla. Un fallo de instalación es un error."""
    try:
        import spacy

        return spacy.load(name)
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            f"No se pudo cargar spaCy con {name}. Revisá el entorno de CPU y "
            "las versiones de los modelos en README.md."
        ) from exc


def remove_list_markers(text: str) -> str:
    return re.sub(r"^\s*(?:\d+\.|[-*])\s*", "", text, flags=re.MULTILINE)


def spanish_words(text: str):
    # Igual que A, solo se descarta la puntuación. Los números y los tokens
    # que contienen espacios adicionales también pueden sumar al recuento.
    doc = load_pipeline("es_core_news_sm")(text)
    return (token.text for token in doc if not token.is_punct)


class NumberOfWords(common.NumberOfWords):
    def check_following(self, value: str) -> bool:
        text = remove_list_markers(value).replace("\n", " ")
        count = sum(1 for _ in spanish_words(text))
        return meets_frequency(count, self._comparison_relation, self._num_words)


class CapitalWordFrequencyChecker(common.CapitalWordFrequencyChecker):
    def check_following(self, value: str) -> bool:
        # A tokeniza el texto original, sin la limpieza de NumberOfWords.
        count = sum(word.isupper() for word in spanish_words(value))
        return meets_frequency(count, self._comparison_relation, self._frequency)


class NumberOfSentences(common.NumberOfSentences):
    def check_following(self, value: str) -> bool:
        # Ante un fallo de detección, A usa el modelo español.
        name = "es_core_news_sm" if is_spanish(value.lower()) else "xx_sent_ud_sm"
        doc = load_pipeline(name)(remove_list_markers(value))
        count = sum(1 for _ in doc.sents)
        return meets_frequency(
            count, self._comparison_relation, self._num_sentences_threshold
        )
