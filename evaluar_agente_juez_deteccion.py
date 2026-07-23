"""
Evaluación offline del Agente Juez de Semantika (AgentJudgeAgent.java, rama DETECCION_ERRORES)
usando LangSmith.

Qué hace:
1. Reconstruye el prompt específico de DETECCION_ERRORES (reglas de sinonimia rigurosa, generalizaciones y formato con detalles/texto_corregido).
2. Llama a Gemini directamente y parsea la respuesta.
3. Evalúa si el puntaje obtenido y el estado esCorrecta corresponden con los rangos esperados.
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

DATASET_PATH = Path(__file__).parent / "dataset_agente_juez_deteccion.jsonl"
DATASET_NAME = "semantika-agente-juez-deteccion"
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "semantika-agente-juez-deteccion")

MODELO_PRINCIPAL = "gemini-3.1-flash-lite"
MODELO_FALLBACK = "gemini-2.5-flash"

genai_client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

REGLAS_DETECCION = """\
REGLAS (pregunta DETECCION_ERRORES):
1. El estudiante debió identificar los términos erróneos en el texto y proporcionar sus correcciones.
2. La respuesta esperada tiene las respuestas correctas en formato: 'correccion1 | correccion2'.
3. La respuesta del estudiante contiene las correcciones enviadas por él (en formato de texto o JSON).
4. Evalúa si el estudiante encontró los errores conceptuales y si los corrigió correctamente.
5. El puntaje debe ser proporcional (ej: si son 2 errores y corrigió ambos bien = 100, si solo uno = 50, si ninguno = 0).
6. En la explicación, detalla qué correcciones fueron acertadas y cuáles no, comparando con la respuesta esperada.
7. 'esCorrecta' será true si obtuvo un puntaje de 75 o más.
8. Adicionalmente, evalúa cada corrección de forma semántica pero rigurosa. Acepta sinónimos directos o respuestas semánticamente equivalentes, pero NO aceptes conceptos que tengan matices filosóficos o teóricos distintos que alteren el sentido exacto del texto original (por ejemplo, 'fatalista' no debe ser aceptado como válido si la respuesta correcta es 'pesimista').
9. CUIDADO CON LA GENERALIZACIÓN: No aceptes respuestas que sean excesivamente generales o vagas si la respuesta esperada exige un término técnico o específico del tema.
10. Debes incluir en la respuesta un campo "detalles" que sea un arreglo de objetos. Cada objeto en "detalles" debe tener exactamente:
    - "palabra_con_error": la palabra original errónea del texto.
    - "esCorrecto": boolean indicando si la corrección ingresada por el estudiante es válida o semánticamente equivalente a la esperada.
11. También debes incluir un campo "texto_corregido" que contenga el texto completo de la pregunta con TODAS las correcciones aplicadas.
"""


def construir_prompt_deteccion(pregunta: str, respuesta_esperada: str, respuesta_estudiante: str) -> str:
    return f"""\
Actúa como un profesor experto, justo y objetivo.
{REGLAS_DETECCION}
PREGUNTA: "{pregunta}"
RÚBRICA / RESPUESTA ESPERADA: "{respuesta_esperada}"
RESPUESTA DEL ESTUDIANTE: "{respuesta_estudiante}"

REGLAS DE FORMATO JSON:
1. Tu respuesta debe ser un objeto JSON válido.
2. Usa comillas dobles (") para todos los nombres de campos y valores de tipo texto.
3. Para citar textos dentro del campo "explicacion", usa comillas simples ('). Nunca uses comillas dobles dentro del valor de "explicacion".

Responde ÚNICAMENTE con JSON sin markdown de la siguiente forma:
{{"esCorrecta": boolean, "puntaje": 100, "explicacion": "...", "detalles": [{{"palabra_con_error": "palabra1", "esCorrecto": true}}], "texto_corregido": "texto completo con las correcciones aplicadas"}}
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
        return {
            "esCorrecta": bool(data.get("esCorrecta", False)),
            "puntaje_100": int(data.get("puntaje", 0)),
            "explicacion": data.get("explicacion", ""),
            "detalles": data.get("detalles", []),
            "texto_corregido": data.get("texto_corregido", ""),
        }
    except Exception:
        es_correcta = '"esCorrecta": true' in limpio or '"esCorrecta":true' in limpio
        m_puntaje = re.search(r'"puntaje":\s*(\d+)', limpio)
        puntaje = int(m_puntaje.group(1)) if m_puntaje else 0
        m_explicacion = re.search(r'"explicacion":\s*["\'](.*?)["\']\s*[,}]', limpio, re.DOTALL)
        explicacion = m_explicacion.group(1) if m_explicacion else "Evaluación completada."
        return {
            "esCorrecta": es_correcta,
            "puntaje_100": puntaje,
            "explicacion": explicacion,
            "detalles": [],
            "texto_corregido": "",
        }


def evaluar_respuesta(inputs: dict) -> dict:
    prompt = construir_prompt_deteccion(
        inputs["pregunta"], inputs["rubrica"], inputs["respuesta_estudiante"]
    )
    texto_ia = llamar_gemini(prompt)
    resultado = parsear_evaluacion(texto_ia)

    puntaje_100 = max(0, min(100, resultado["puntaje_100"]))
    puntaje_escala = round((puntaje_100 / 100.0) * 20.0, 2)

    return {
        "esCorrecta": resultado["esCorrecta"],
        "puntaje_100": puntaje_100,
        "puntaje_escala": puntaje_escala,
        "explicacion": resultado["explicacion"],
        "detalles": resultado["detalles"],
        "texto_corregido": resultado["texto_corregido"],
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
            f"categoría: {example.inputs.get('categoria', '?')}"
        ),
    }


def subir_dataset(client: Client) -> str:
    if client.has_dataset(dataset_name=DATASET_NAME):
        print(f"Dataset '{DATASET_NAME}' ya existe, se reutiliza.")
        return DATASET_NAME

    dataset = client.create_dataset(
        dataset_name=DATASET_NAME,
        description="Casos de evaluación del Agente Juez (DETECCION_ERRORES) para Semantika",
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
        experiment_prefix="agente-juez-deteccion",
    )
    print("\nEvaluación de detección de errores completada exitosamente.")


if __name__ == "__main__":
    main()
