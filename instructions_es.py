# Adaptado de lm_eval/tasks/ifeval/multilingual/instructions/es_instructions.py
# EleutherAI/lm-evaluation-harness, revisión 65a25f43. Cambios para reutilizar
# las clases de Lighteval y conservar la corrección del dataset español.
# Copyright 2024 The Google Research Authors.
# SPDX-License-Identifier: Apache-2.0

"""Reglas de IFEval que necesitan un comportamiento específico en español."""

import random
import re

from iso639 import Lang
from lighteval.tasks.tasks.ifeval import instructions as common


def meets_frequency(count: int, relation: str, threshold: int) -> bool:
    """En la referencia española 'less than' incluye la igualdad."""
    if relation == "less than":
        return count <= threshold
    if relation == "at least":
        return count >= threshold
    raise ValueError(f"Relación desconocida: {relation}")


class KeywordFrequencyChecker(common.KeywordFrequencyChecker):
    def check_following(self, value: str) -> bool:
        # La referencia busca el patrón también dentro de otras palabras.
        count = len(re.findall(self._keyword, value, flags=re.IGNORECASE))
        return meets_frequency(count, self._comparison_relation, self._frequency)


class LetterFrequencyChecker(common.LetterFrequencyChecker):
    def check_following(self, value: str) -> bool:
        # build_description heredado conserva la elección aleatoria para # y !.
        count = value.lower().count(self._letter)
        return meets_frequency(count, self._comparison_relation, self._frequency)


class ResponseLanguageChecker(common.ResponseLanguageChecker):
    def build_description(self, *, language: str) -> str:
        # Usar ISO 639 permite preparar también idiomas ausentes en common._LANGUAGES.
        self._language = language
        return f"Respondé únicamente en {Lang(language.lower()).name}."


class BulletListChecker(common.BulletListChecker):
    def check_following(self, value: str) -> bool:
        bullets = re.findall(r"^\s*\*[^*].*$", value, flags=re.MULTILINE)
        return len(bullets) == self._num_bullets


class ConstrainedResponseChecker(common.ConstrainedResponseChecker):
    def build_description(self) -> str:
        self._constrained_responses = ("Sí.", "No.", "Quizás.")
        return f"Elegí una de estas respuestas: {self._constrained_responses}"


class PostscriptChecker(common.PostscriptChecker):
    def build_description(self, *, postscript_marker: str | None = None) -> str:
        if postscript_marker is None:
            postscript_marker = random.choice(("P.D.", "Nota"))
        return super().build_description(postscript_marker=postscript_marker)

    def check_following(self, value: str) -> bool:
        if self._postscript_marker == "P.D.":
            return bool(
                re.search(r"\s*p\.\s?d\..*$", value.lower(), flags=re.MULTILINE)
            )
        # Para Nota, PD, P.P.D. y P. P. D. coincide el patrón general de Lighteval.
        return super().check_following(value)


class EndChecker(common.EndChecker):
    def build_description(self, *, end_phrase: str | None = None) -> str:
        if end_phrase is None:
            end_phrase = random.choice(
                (
                    "Un saludo",
                    "¿Necesitas algo más?",
                    "Quedo pendiente de la siguiente consulta",
                )
            )
        return super().build_description(end_phrase=end_phrase)

    def check_following(self, value: str) -> bool:
        # A elimina un solo punto de la respuesta, incluso si la frase lo incluye.
        ending = value.strip().strip('"').lower().removesuffix(".")
        return ending.endswith(self._end_phrase.lower())
