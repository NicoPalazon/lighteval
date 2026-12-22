"""Comparación diferencial A/B3 con respuestas fijas. No genera texto con un modelo."""

import argparse
import json
import logging
import random
import sys
import unicodedata
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import spacy
import torch
from datasets import load_dataset
from langdetect import DetectorFactory
from lighteval.metrics import apply_metric
from lighteval.models.model_output import ModelResponse

from ifeval_es import DATASET_REVISION, ifeval_es, load_reference_scorer
from ifeval_es_b3 import INSTRUCTION_DICT_ES, ifeval_es_b3

TASKS = {"A": ifeval_es, "B3": ifeval_es_b3}
CORPUS = {
    "blancos": " \r\n\t\u00a0\u2003\n",
    "unicode": "¡ÁRBOL, pingüino! ¿NIÑOS? 👩🏽‍💻\u00a0€ 3,14.",
    "descompuesto": unicodedata.normalize(
        "NFD", "¡ÁRBOL, pingüino! ¿NIÑOS? 👩🏽‍💻\u00a0€ 3,14."
    ),
    "invisibles": "\ufeff«el\u200b sol»\u2060\u2028día\u2029noche",
    "listas": " 1. El Sr. Díaz llegó a las 9.30.\r\n- ¿Lo viste?\r\n* 2026   ¡SÍ!",
    "idiomas": "la plaza\nThe sun is shining today.\n明日は雨です。",
    "formato": 'Introducción\r\n**"<<Título>>"**\r\nFin',
    "json": '```json\n{"título": "café", "dato": null, "a": 1, "a": 2}\n```',
    "separadores": "PÁRRAFO 1\n*uno* *** Dos\n\n******\nPÁRRAFO 2\n[fecha] **sí**",
    "posdata": "«Sí.»\nP. D. Gracias.\nP.P.D. Espero que esté de acuerdo conmigo..",
}
RELATIONS = {
    "es:keywords:frequency": "relation",
    "es:keywords:letter_frequency": "let_relation",
    "es:change_case:capital_word_frequency": "capital_relation",
    "es:length_constraints:number_sentences": "relation",
    "es:length_constraints:number_words": "relation",
}


def load_rows():
    if torch.version.cuda is not None:
        raise RuntimeError("Usá el entorno de CPU de este proyecto")
    spacy.require_cpu()
    load_reference_scorer()
    rows = list(
        load_dataset(
            ifeval_es.hf_repo,
            name=ifeval_es.hf_subset,
            revision=DATASET_REVISION,
            split="test",
        )
    )
    ids = [r for row in rows for r in row["instruction_id_list"]]
    if (len(rows), len({r["key"] for r in rows}), len(ids)) != (541, 541, 834) or set(
        ids
    ) != set(INSTRUCTION_DICT_ES):
        raise ValueError("Revisá la versión del dataset y el registro")
    return rows


def score(task, row, response):
    """Misma profundidad de llamada en las dos rutas, incluso al explorar JSON anidado."""
    doc = task.prompt_function(row)
    (result,) = apply_metric([response], [doc], task.metrics)
    return result


def observe(task, row, response):
    try:
        return score(task, row, response)
    except (ValueError, LookupError, TypeError, RuntimeError, AssertionError) as exc:
        # Un error de cualquiera de las rutas no equivale a una respuesta incorrecta.
        return {"error": type(exc).__name__, "detalle": str(exc)[:180]}


def compare(row, response, seed, language_seed=0):
    original = random.getstate()
    old_seed = DetectorFactory.seed
    outputs, states = {}, []
    try:
        for name, task in TASKS.items():
            random.seed(seed)
            DetectorFactory.seed = language_seed
            outputs[name] = observe(task, row, response)
            states.append(random.getstate())
        return outputs, states[0] == states[1]
    finally:
        random.setstate(original)
        DetectorFactory.seed = old_seed


def category(pair):
    if any("error" in result for result in pair.values()):
        return "error"
    return "iguales" if pair["A"] == pair["B3"] else "diferencia"


def matrix(rows):
    totals = Counter()
    changes = []
    coverage = Counter()
    # Invertir el orden y variar las semillas sin depender de hash() ni del reloj.
    for i, (label, text) in enumerate(CORPUS.items()):
        for row in rows if i % 2 == 0 else reversed(rows):
            seed = 10000 * i + row["key"]
            # En las rondas impares el texto original y la primera salida final difieren.
            response = (
                ModelResponse(
                    text=["otra entrada"], text_post_processed=[text, "ignorada"]
                )
                if i % 2
                else ModelResponse(text=[text])
            )
            pair, same_state = compare(row, response, seed, i % 3)
            status = category(pair)
            totals[status] += 1
            coverage.update(row["instruction_id_list"])
            if not same_state or status != "iguales":
                changes.append(
                    {
                        "key": row["key"],
                        "texto": label,
                        "semilla": seed,
                        "azar_igual": same_state,
                        **pair,
                    }
                )
        print(label, dict(totals), file=sys.stderr, flush=True)
    return {
        "textos": list(CORPUS),
        "casos": dict(totals),
        "por_regla": dict(sorted(coverage.items())),
        "incidencias": changes,
    }


def stack_depths(row):
    """Observar cuántos marcos de Python hay al entrar a json.loads en cada pasada."""
    depths = {}

    def trace(frame, event, arg):
        if (
            event == "call"
            and frame.f_code is json.loads.__code__
            and frame.f_locals["s"] == "[0]"
        ):
            n = 0
            while frame is not None:
                n += 1
                frame = frame.f_back
            calls.append(n)

    previous = sys.getprofile()
    for name, task in TASKS.items():
        calls = []
        try:
            sys.setprofile(trace)
            score(task, row, ModelResponse(text=["[0]"]))
        finally:
            sys.setprofile(previous)
        depths[name] = calls
    return depths


def depth_probe(row):
    # No se eleva el límite del intérprete. El umbral cambia con la pila de llamadas.
    limit = sys.getrecursionlimit()
    if limit > 3000:
        raise RuntimeError(
            "Usá el límite de recursión estándar de Python para esta prueba"
        )
    counts = Counter()
    thresholds = {}
    different = []
    for n in [1, 64, *range(max(65, limit - 96), limit + 2)]:
        pair, _ = compare(row, ModelResponse(text=["[" * n + "0" + "]" * n]), 0)
        states = {}
        for name, result in pair.items():
            states[name] = result.get(
                "error", "pasa" if result.get("prompt_level_strict_acc") else "falla"
            )
            if "error" in result:
                thresholds.setdefault(name, n)
        counts[" / ".join(states.values())] += 1
        if states["A"] != states["B3"]:
            different.append(n)
    return {
        "limite": limit,
        "primer_error": thresholds,
        "marcos_json_loads_estricto_flexible": stack_depths(row),
        "profundidades_distintas": different,
        "casos_A_B3": dict(counts),
    }


def sensitivity(by_key):
    cases = {}
    for key, text in [(1019, "la plaza"), (1122, "yyyyyy"), (1129, "yyyyyy")]:
        observations = Counter()
        # Para 1019 se varía solo langdetect. Para las letras, solo random.
        for i in range(32):
            seed, language_seed = (0, i) if key == 1019 else (i, 0)
            pair, same = compare(
                by_key[key], ModelResponse(text=[text]), seed, language_seed
            )
            if category(pair) != "iguales" or not same:
                raise AssertionError((key, i, pair))
            result = pair["A"]
            index = (
                by_key[key]["instruction_id_list"].index("es:keywords:letter_frequency")
                if key != 1019
                else 0
            )
            flags = [
                result[f"inst_level_{mode}_acc"][index] for mode in ("strict", "loose")
            ]
            observations[str(flags)] += 1
        cases[str(key)] = dict(observations)
    return cases


def unseeded(row):
    # Medición observacional. No se presupone que una repetición deba diferir.
    counts = Counter()
    for _ in range(40):
        x, _ = compare(row, ModelResponse(text=["la plaza"]), 0, None)
        y, _ = compare(row, ModelResponse(text=["la plaza"]), 0, None)
        if "error" in (category(x), category(y)):
            raise AssertionError((x, y))
        counts["A_vs_B3"] += int(x["A"] != x["B3"])
        for name in TASKS:
            counts[name + "_vs_si_misma"] += int(x[name] != y[name])
    return {"pares_por_grupo": 40, "distintos": dict(counts)}


def omitted_relations(rows):
    totals = {k: Counter() for k in RELATIONS}
    examples = {}
    for row in rows:
        for index, (rule, params) in enumerate(
            zip(row["instruction_id_list"], row["kwargs"], strict=True)
        ):
            if rule not in RELATIONS:
                continue
            counter = totals[rule]
            counter["reales"] += 1
            field = RELATIONS[rule]
            if not params.get(field):
                counter["sin_relacion_real"] += 1
                continue
            # Cambiar un solo parámetro de una copia aislada. El original permanece intacto.
            modified = {k: v for k, v in params.items() if k != field}
            synthetic = dict(row, instruction_id_list=[rule], kwargs=[modified])
            pair, _ = compare(synthetic, ModelResponse(text=["0"]), 0)
            status = category(pair)
            counter[status] += 1
            if status == "diferencia" and rule not in examples:
                examples[rule] = {
                    "key": row["key"],
                    "indice": index,
                    "omitido": field,
                    **{
                        name: [
                            val["prompt_level_strict_acc"],
                            val["prompt_level_loose_acc"],
                        ]
                        for name, val in pair.items()
                    },
                }
    return {"por_regla": totals, "ejemplos": examples}


def omitted_fields(rows):
    """Quitar un campo activo por vez. Separar los rechazos de datos sin puntuación."""
    counts = Counter()
    rejected = Counter()
    incidents = []
    response = ModelResponse(text=["Tiempo y perro. Una casa en la ciudad."])
    for row in rows:
        for index, (rule, params) in enumerate(
            zip(row["instruction_id_list"], row["kwargs"], strict=True)
        ):
            for field, value in params.items():
                if not value:
                    continue
                copy = dict(
                    row,
                    instruction_id_list=[rule],
                    kwargs=[{k: v for k, v in params.items() if k != field}],
                )
                pair, same = compare(copy, response, seed=0)
                if (
                    "error" in pair["A"]
                    and pair["B3"].get("error") == "ValueError"
                    and field in ("language", "section_spliter", "prompt_to_repeat")
                ):
                    rejected[field] += 1
                    continue
                status = category(pair)
                counts[status] += 1
                if not same or status != "iguales":
                    incidents.append(
                        {
                            "key": row["key"],
                            "indice": index,
                            "campo": field,
                            "azar_igual": same,
                            **pair,
                        }
                    )
    return {"casos": counts, "rechazados_por_ambos": rejected, "incidencias": incidents}


def invalid_inputs(row):
    examples = {
        "sin_instrucciones": dict(row, instruction_id_list=[], kwargs=[]),
        "sin_parametros": dict(row, kwargs=[]),
        "parametros_sobrantes": dict(row, kwargs=[*row["kwargs"], {}]),
        "id_desconocido": dict(row, instruction_id_list=["es:desconocida"]),
    }
    return {
        name: compare(case, ModelResponse(text=["tt"]), 0)[0]
        for name, case in examples.items()
    }


def probes(rows):
    by_key = {r["key"]: r for r in rows}
    return {
        "json_2395": depth_probe(by_key[2395]),
        "semillas_sincronizadas": sensitivity(by_key),
        "idioma_sin_semilla_1019": unseeded(by_key[1019]),
        "relacion_omitida_sintetica": omitted_relations(rows),
        "campo_omitido_sintetico": omitted_fields(rows),
        "entradas_invalidas_sinteticas": invalid_inputs(by_key[1130]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=Path(".cache/auditoria_b3.json"))
    parser.add_argument(
        "--solo",
        choices=["matriz", "sondas"],
        help="Por defecto se ejecutan ambos recorridos.",
    )
    args = parser.parse_args()
    rows = load_rows()
    reference = Path(load_reference_scorer().__code__.co_filename).parent
    report = {
        "sha256_referencia": {
            filename: sha256((reference / filename).read_bytes()).hexdigest()
            for filename in (
                "utils.py",
                "instructions/es_instructions.py",
                "instruction_utils/es_instructions_util.py",
                "instructions_registry.py",
            )
        },
        "revision": DATASET_REVISION,
        "versiones": {
            p: version(p)
            for p in (
                "lm_eval",
                "lighteval",
                "torch",
                "langdetect",
                "ijson",
                "spacy",
                "es_core_news_sm",
                "xx_sent_ud_sm",
                "ca_core_news_sm",
            )
        },
        "python": sys.version.split()[0],
    }
    # langdetect deja mensajes de error esperados ante entradas sin letras.
    level = logging.root.manager.disable
    try:
        logging.disable(logging.ERROR)
        if args.solo != "matriz":
            report["sondas"] = probes(rows)
        if args.solo != "sondas":
            report["matriz"] = matrix(rows)
    finally:
        logging.disable(level)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    args.salida.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(args.salida)
    if report.get("matriz", {}).get("incidencias"):
        raise SystemExit("Se detectaron diferencias en las filas originales")
    if "sondas" in report:
        checks = report["sondas"]
        if checks["campo_omitido_sintetico"]["incidencias"]:
            raise SystemExit("Revisá los parámetros omitidos")
        if checks["idioma_sin_semilla_1019"]["distintos"]["B3_vs_si_misma"]:
            raise SystemExit("B3 no repite su dictamen de idioma")
        if any(not k.endswith(" / pasa") for k in checks["json_2395"]["casos_A_B3"]):
            raise SystemExit("B3 rechazó un JSON válido o falló al procesarlo")
        counts = checks["relacion_omitida_sintetica"]["por_regla"]
        if any(c.get("iguales") != c["reales"] for c in counts.values()):
            raise SystemExit("Revisá los sorteos de relaciones omitidas")


if __name__ == "__main__":
    main()
