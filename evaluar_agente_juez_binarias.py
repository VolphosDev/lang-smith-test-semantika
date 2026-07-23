"""
Evaluación offline del Agente Juez de Semantika (AgentJudgeAgent.java, rama BINARIA)
usando LangSmith.

Ramas cubiertas: OPCION_MULTIPLE, VERDADERO_FALSO, VISUAL_QUIZ, VIDEO_EXPLICATIVO.
Solo hay 100 (correcto) o 0 (incorrecto), sin puntajes intermedios.
"""

import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from langsmith import Client
from langsmith.evaluation import evaluate

load_dotenv()

DATASET_PATH = Path(__file__).parent / "dataset_agente_juez_binarias.jsonl"
DATASET_NAME = "semantika-agente-juez-binarias"
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "semantika-agente-juez-binarias")

MODELO_PRINCIPAL = "gemini-3.1-flash-lite"
MODELO_FALLBACK = "gemini-2.5-flash"

genai_client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])


def construir_prompt_binario(tipo_pregunta: str, pregunta: str, respuesta_esperada: str, respuesta_estudiante: str) -> str:
    reglas = f"""\
REGLA ABSOLUTA: Esta pregunta es de tipo {tipo_pregunta}. Solo hay correcto o incorrecto.
- Si coincide con la respuesta esperada → puntaje: 100, esCorrecta: true
- Si no coincide → puntaje: 0, esCorrecta: false
NO uses valores intermedios.
SIEMPRE escribe una explicacion de 3 a 4 oraciones indicando por qué es correcta
o incorrecta, mencionando cuál era la respuesta esperada si falló.
"""
    return f"""\
Actúa como un profesor experto, justo y objetivo.
{reglas}
PREGUNTA: "{pregunta}"
RÚBRICA / RESPUESTA ESPERADA: "{respuesta_esperada}"
RESPUESTA DEL ESTUDIANTE: "{respuesta_estudiante}"

REGLAS DE FORMATO JSON:
1. Tu respuesta debe ser un objeto JSON válido.
2. Usa comillas dobles (") para todos los nombres de campos y valores de tipo texto.
3. Para citar textos dentro del campo "explicacion", usa comillas simples ('). Nunca uses comillas dobles dentro del valor de "explicacion".

Responde ÚNICAMENTE con JSON sin markdown de la siguiente forma:
- Para otros tipos:
{{"esCorrecta": boolean, "puntaje": 100, "explicacion": "..."}}
"""


def llamar_gemini(prompt: str) -> str:
    for modelo in (MODELO_PRINCIPAL, MODELO_FALLBACK):
        try:
            resp = genai_client.models.generate_content(model=modelo, contents=prompt)
            return resp.text
        except Exception as e:
            print(f"  [aviso] falló {modelo}: {e}")
    raise RuntimeError("Ambos modelos (principal y fallback) fallaron.")


def limpiar_json(texto: str) -> str:
    texto = texto.strip()
    texto = re.sub(r"^```json\s*|```$", "", texto, flags=re.MULTILINE).strip()
    return texto


def parsear_evaluacion(texto_ia: str) -> dict:
    limpio = limpiar_json(texto_ia)
    try:
        data = json.loads(limpio)
        es_correcta = bool(data.get("esCorrecta", False))
        return {
            "esCorrecta": es_correcta,
            "puntaje_100": 100 if es_correcta else 0,
            "explicacion": data.get("explicacion", ""),
        }
    except Exception:
        es_correcta = '"esCorrecta": true' in limpio or '"esCorrecta":true' in limpio
        m_explicacion = re.search(r'"explicacion":\s*["\'](.*?)["\']\s*[,}]', limpio, re.DOTALL)
        explicacion = m_explicacion.group(1) if m_explicacion else "Evaluación completada."
        return {
            "esCorrecta": es_correcta,
            "puntaje_100": 100 if es_correcta else 0,
            "explicacion": explicacion,
        }


def evaluar_respuesta(inputs: dict) -> dict:
    prompt = construir_prompt_binario(
        inputs["tipo_pregunta"], inputs["pregunta"], inputs["rubrica"], inputs["respuesta_estudiante"]
    )
    texto_ia = llamar_gemini(prompt)
    resultado = parsear_evaluacion(texto_ia)

    puntaje_100 = resultado["puntaje_100"]
    puntaje_escala = round((puntaje_100 / 100.0) * 20.0, 2)

    return {
        "esCorrecta": resultado["esCorrecta"],
        "puntaje_100": puntaje_100,
        "puntaje_escala": puntaje_escala,
        "explicacion": resultado["explicacion"],
    }


def evaluador_rango_nota(run, example) -> dict:
    obtenido = run.outputs["puntaje_escala"]
    minimo = example.outputs["nota_esperada_min"]
    maximo = example.outputs["nota_esperada_max"]
    dentro_de_rango = minimo <= obtenido <= maximo

    return {
        "key": "nota_en_rango_esperado",
        "score": 1 if dentro_de_rango else 0,
        "comment": (
            f"Obtenido: {obtenido} | Esperado: [{minimo}, {maximo}] | "
            f"tipo: {example.inputs.get('tipo_pregunta', '?')}"
        ),
    }


def subir_dataset(client: Client) -> str:
    if client.has_dataset(dataset_name=DATASET_NAME):
        print(f"Dataset '{DATASET_NAME}' ya existe, se reutiliza.")
        return DATASET_NAME

    dataset = client.create_dataset(
        dataset_name=DATASET_NAME,
        description="Casos de evaluación del Agente Juez (RAMAS BINARIAS) para Semantika",
    )

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        for linea in f:
            linea = linea.strip()
            if not linea:
                continue
            item = json.loads(linea)
            client.create_example(
                dataset_id=dataset.id,
                inputs={
                    "id": item["id"],
                    "tipo_pregunta": item["tipo_pregunta"],
                    "pregunta": item["pregunta"],
                    "rubrica": item["rubrica"],
                    "respuesta_estudiante": item["respuesta_estudiante"],
                    "categoria": item.get("categoria", ""),
                },
                outputs={
                    "nota_esperada_min": item["nota_esperada_min"],
                    "nota_esperada_max": item["nota_esperada_max"],
                },
                metadata={
                    "categoria": item.get("categoria", ""),
                    "comentario": item.get("comentario", ""),
                },
            )

    print(f"Dataset '{DATASET_NAME}' creado exitosamente en LangSmith.")
    return DATASET_NAME


def main():
    ls_client = Client()
    subir_dataset(ls_client)

    print(f"\nIniciando evaluación en LangSmith (proyecto: '{LANGSMITH_PROJECT}')...\n")
    results = evaluate(
        evaluar_respuesta,
        data=DATASET_NAME,
        evaluators=[evaluador_rango_nota],
        experiment_prefix="agente-juez-binarias",
    )
    print("\nEvaluación de ramas binarias completada exitosamente.")


if __name__ == "__main__":
    main()
