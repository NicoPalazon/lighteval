# Copyright 2024 The Google Research Authors.
# SPDX-License-Identifier: Apache-2.0
# Adaptado de EleutherAI/lm-evaluation-harness 65a25f43,
# lm_eval/tasks/ifeval/multilingual/{instructions/es_instructions.py,
# instruction_utils/es_instructions_util.py}. Se reutilizan clases de Lighteval
# y se difiere la carga de los modelos de spaCy.

"""Reglas de español para el conjunto completo de IFEval."""

import random
import re
import string
import unicodedata
from functools import lru_cache

import langdetect
from lighteval.tasks.tasks.ifeval import instructions as common

import instructions_es as base_es
from instructions_es import meets_frequency


@lru_cache(maxsize=1)
def _default_language_factory():
    """Perfiles propios de B3. La configuración de las demás tareas queda intacta."""
    factory = langdetect.DetectorFactory()
    factory.load_profile(langdetect.PROFILES_DIRECTORY)
    factory.set_seed(0)
    return factory


def matches_language(text: str, language: str) -> bool:
    from langdetect.lang_detect_exception import ErrorCode

    try:
        if langdetect.DetectorFactory.seed is not None:
            return langdetect.detect(text) == language
        detector = _default_language_factory().create()
        detector.append(text)
        return detector.detect() == language
    except langdetect.LangDetectException as exc:
        if exc.code != ErrorCode.CantDetectError:
            raise
        # Ante texto indetectable se acepta el idioma o se segmenta en español.
        return True


class ResponseLanguageChecker(base_es.ResponseLanguageChecker):
    def check_following(self, value: str) -> bool:
        return matches_language(value, self._language)


class JsonFormat(common.JsonFormat):
    def check_following(self, value: str) -> bool:
        try:
            return super().check_following(value)
        except RecursionError:
            # Validar la sintaxis sin construir un árbol de objetos anidados.
            import ijson

            # Mismas cercas y orden de eliminación que en common.JsonFormat.
            text = value.strip()
            for fence in ("```json", "```Json", "```JSON", "```"):
                text = text.removeprefix(fence)
            text = text.removesuffix("```").strip()
            try:
                for _ in ijson.basic_parse(text.encode("utf-8")):
                    pass  # Consumir hasta el final para detectar contenido sobrante.
            except (ijson.JSONError, ValueError, OverflowError):
                return False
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
        return value.islower() and matches_language(value, "es")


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
        return uppercase and matches_language(value.lower(), "es")


_DELETE_PUNCTUATION = str.maketrans("", "", string.punctuation)


class ParagraphFirstWordCheck(common.ParagraphFirstWordCheck):
    def build_description(self, *, first_word=None, **kwargs):
        # Primero se preparan los índices. La cadena vacía evita sortear una palabra inglesa.
        description = super().build_description(first_word=first_word or "", **kwargs)
        if first_word is not None:
            return description
        self._first_word = random.sample(_KEYWORDS, k=1)[0]
        return self._description_pattern.format(**self.get_instruction_args())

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
        name = (
            "es_core_news_sm"
            if matches_language(value.lower(), "es")
            else "xx_sent_ud_sm"
        )
        doc = load_pipeline(name)(remove_list_markers(value))
        count = sum(1 for _ in doc.sents)
        return meets_frequency(
            count, self._comparison_relation, self._num_sentences_threshold
        )


# Campos y máximos usados por los constructores de EleutherAI en español.
# El orden de las dos relaciones es inverso al de las clases inglesas.
_COMPARISONS = {
    "es:keywords:frequency": ("frequency", "relation", 3),
    "es:keywords:letter_frequency": ("let_frequency", "let_relation", 20),
    "es:change_case:capital_word_frequency": (
        "capital_frequency",
        "capital_relation",
        20,
    ),
    "es:length_constraints:number_sentences": ("num_sentences", "relation", 20),
    "es:length_constraints:number_words": ("num_words", "relation", 500),
}
_RELATIONS = ("at least", "less than")
_REQUIRED = {
    "es:language:response_language": "language",
    "es:combination:repeat_prompt": "prompt_to_repeat",
    "es:detectable_format:multiple_sections": "section_spliter",
}
_KEYWORD_LISTS = {
    "es:keywords:existence": "keywords",
    "es:keywords:forbidden_words": "forbidden_words",
}
_KEYWORDS = (
    "amigo",
    "comida",
    "escuela",
    "casa",
    "familia",
    "trabajo",
    "tiempo",
    "libro",
    "ciudad",
    "perro",
)


def prepare_params(rule: str, params: dict) -> dict:
    """Filtrar como A y respetar su orden de sorteos sin modificar la fila."""
    if not isinstance(params, dict):
        raise TypeError(f"{rule} requiere un diccionario de parámetros")
    kwargs = {k: v for k, v in params.items() if v}
    required = _REQUIRED.get(rule)
    if required and required not in kwargs:
        raise ValueError(f"{rule} requiere el parámetro {required}")
    keyword_list = _KEYWORD_LISTS.get(rule)
    if keyword_list and keyword_list not in kwargs:
        kwargs[keyword_list] = random.sample(_KEYWORDS, k=2)
    if rule not in _COMPARISONS:
        return kwargs
    threshold, relation, maximum = _COMPARISONS[rule]
    if relation in kwargs and kwargs[relation] not in _RELATIONS:
        raise ValueError(f"{rule}: {relation} inválida ({kwargs[relation]!r})")
    if rule == "es:keywords:frequency" and "keyword" not in kwargs:
        kwargs["keyword"] = random.sample(_KEYWORDS, k=1)[0]
    if rule == "es:keywords:letter_frequency":
        # Ante # o ! A elige la letra antes del umbral y de la relación.
        letter = kwargs.get("letter", "")
        if len(letter) != 1 or letter.lower() not in string.ascii_lowercase:
            kwargs["letter"] = random.choice(string.ascii_letters)
    if threshold not in kwargs or (
        threshold != "capital_frequency" and kwargs[threshold] < 0
    ):
        kwargs[threshold] = random.randint(1, maximum)
    if relation not in kwargs:
        kwargs[relation] = random.choice(_RELATIONS)
    return kwargs
