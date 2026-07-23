"""
Evaluación offline del Agente Juez de Semantika (AgentJudgeAgent.java, rama ABIERTA)
usando LangSmith, SIN tocar el backend de Java.

Qué hace:
1. Sube (o reutiliza) un dataset de LangSmith con los casos de
   dataset_agente_juez_abierta.jsonl
2. Para cada caso, reconstruye EXACTAMENTE el mismo prompt que arma
   AgentJudgeAgent.evaluarRespuestaUnitaria() en Java (rama ABIERTA/DETECCION
   omitida a propósito por ahora — ver nota al final del archivo) y llama a
   Gemini directamente (mismo modelo/fallback que GeminiService.java).
3. Parsea la respuesta igual que JsonParsingUtils + el fallback por regex
   de AgentJudgeAgent.
4. Corre la evaluación en LangSmith (langsmith.evaluate) comparando el
   puntaje obtenido contra el rango esperado del dataset.

Requisitos (variables de entorno, ej. en un .env):
    GOOGLE_API_KEY=...
    LANGSMITH_API_KEY=...
    LANGSMITH_PROJECT=semantika-agente-juez   (opcional, tiene default abajo)

Uso:
    pip install -r requirements.txt
    python evaluar_agente_juez.py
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

DATASET_PATH = Path(__file__).parent / "dataset_agente_juez_abierta.jsonl"
DATASET_NAME = "semantika-agente-juez-abierta"
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "semantika-agente-juez")

# Mismo par modelo principal / fallback que GeminiConfig.java
MODELO_PRINCIPAL = "gemini-3.1-flash-lite"
MODELO_FALLBACK = "gemini-2.5-flash"

genai_client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])


# ---------------------------------------------------------------------------
# 1. Reconstrucción EXACTA del prompt de AgentJudgeAgent.java (rama ABIERTA)
# ---------------------------------------------------------------------------

REGLAS_ABIERTA = """\
REGLAS (pregunta ABIERTA / VIDEO_PRESENTACION):
1. CRÍTICO — DETECCIÓN DE RESPUESTA VACÍA O EVASIÓN:
   a) Si la respuesta del estudiante es genérica, no responde a la pregunta, es evasiva (ej. "respuesta correcta", "no sé", "esa es la respuesta", texto sin relación con el tema), o no tiene contenido sustancial que demuestre comprensión: ASIGNA PUNTAJE 0, esCorrecta: false, y en la explicación indica que no respondió adecuadamente a la pregunta.
   b) NO asumas que el estudiante respondió correctamente solo porque usó palabras clave de la rúbrica. Verifica que la respuesta realmente DESARROLLE un argumento coherente y específico que demuestre comprensión.
2. Si la respuesta es sustancial y demuestra comprensión: evalúa profundidad, conceptos y cumplimiento de la rúbrica o respuesta esperada. Puntaje de 0 a 100 proporcional.
3. RETROALIMENTACIÓN PEDAGÓGICA:
   a) Si acertó: felicítalo y explica por qué su respuesta es correcta, destacando los aciertos concretos.
   b) Si se equivocó o está incompleta: explica EXPLÍCITAMENTE cuál era la respuesta correcta o qué conceptos debería haber incluido según la rúbrica. No te limites a decir "está incorrecto"; enseña mostrando qué esperabas y por qué.
   c) Siempre compara la respuesta del estudiante con la esperada, señalando qué incluyó bien, qué omitió y qué debe corregir.
4. Explicación de 3 a 6 oraciones, en tono docente y constructivo.
"""


def construir_prompt(pregunta: str, rubrica: str, respuesta_estudiante: str) -> str:
    """Replica el String.format(...) de AgentJudgeAgent.evaluarRespuestaUnitaria."""
    return f"""\
Actúa como un profesor experto, justo y objetivo.
{REGLAS_ABIERTA}
PREGUNTA: "{pregunta}"
RÚBRICA / RESPUESTA ESPERADA: "{rubrica}"
RESPUESTA DEL ESTUDIANTE: "{respuesta_estudiante}"

REGLAS DE FORMATO JSON:
1. Tu respuesta debe ser un objeto JSON válido.
2. Usa comillas dobles (") para todos los nombres de campos y valores de tipo texto.
3. Para citar textos dentro del campo "explicacion", usa comillas simples ('). Nunca uses comillas dobles dentro del valor de "explicacion".

Responde ÚNICAMENTE con JSON sin markdown de la siguiente forma:
- Para otros tipos:
{{"esCorrecta": boolean, "puntaje": 100, "explicacion": "..."}}
"""


# ---------------------------------------------------------------------------
# 2. Llamada a Gemini con el mismo fallback de modelo que GeminiService.java
# ---------------------------------------------------------------------------

def llamar_gemini(prompt: str) -> str:
    for modelo in (MODELO_PRINCIPAL, MODELO_FALLBACK):
        try:
            resp = genai_client.models.generate_content(model=modelo, contents=prompt)
            return resp.text
        except Exception as e:  # noqa: BLE001 - igual que el catch amplio del wrapper Java
            print(f"  [aviso] falló {modelo}: {e}")
    raise RuntimeError("Ambos modelos (principal y fallback) fallaron.")


# ---------------------------------------------------------------------------
# 3. Parseo — replica JsonParsingUtils.cleanJsonString + el fallback regex
# ---------------------------------------------------------------------------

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
        }
    except Exception:
        # Fallback por regex, igual que el catch de AgentJudgeAgent.java
        es_correcta = '"esCorrecta": true' in limpio or '"esCorrecta":true' in limpio
        m_puntaje = re.search(r'"puntaje":\s*(\d+)', limpio)
        puntaje = int(m_puntaje.group(1)) if m_puntaje else 0
        m_explicacion = re.search(r'"explicacion":\s*["\'](.*?)["\']\s*[,}]', limpio, re.DOTALL)
        explicacion = m_explicacion.group(1) if m_explicacion else "Evaluación completada."
        return {"esCorrecta": es_correcta, "puntaje_100": puntaje, "explicacion": explicacion}


# ---------------------------------------------------------------------------
# 4. Target function que LangSmith va a ejecutar por cada fila del dataset
# ---------------------------------------------------------------------------

def evaluar_respuesta(inputs: dict) -> dict:
    prompt = construir_prompt(
        inputs["pregunta"], inputs["rubrica"], inputs["respuesta_estudiante"]
    )
    texto_ia = llamar_gemini(prompt)
    resultado = parsear_evaluacion(texto_ia)

    puntaje_100 = max(0, min(100, resultado["puntaje_100"]))
    # Escala vigesimal asumiendo 1 sola pregunta en el examen (pesoMaximoPregunta = 20)
    puntaje_escala = round((puntaje_100 / 100.0) * 20.0, 2)

    return {
        "esCorrecta": resultado["esCorrecta"],
        "puntaje_100": puntaje_100,
        "puntaje_escala": puntaje_escala,
        "explicacion": resultado["explicacion"],
    }


# ---------------------------------------------------------------------------
# 5. Evaluador: ¿el puntaje cayó dentro del rango esperado por el humano?
# ---------------------------------------------------------------------------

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
            f"categoría: {example.inputs.get('categoria', example.metadata.get('categoria', '?'))}"
        ),
    }


def evaluador_caso_evasion(run, example) -> dict:
    """Solo aplica score a los casos marcados como evasivos/vacíos:
    puntaje debe ser EXACTAMENTE 0 y esCorrecta EXACTAMENTE false."""
    categoria = example.metadata.get("categoria", "")
    if categoria not in ("vacia_evasiva", "evasiva_generica"):
        return {"key": "deteccion_evasion", "score": None}  # no aplica a este caso

    correcto = run.outputs["puntaje_100"] == 0 and run.outputs["esCorrecta"] is False
    return {
        "key": "deteccion_evasion",
        "score": 1 if correcto else 0,
        "comment": f"puntaje={run.outputs['puntaje_100']}, esCorrecta={run.outputs['esCorrecta']}",
    }


# ---------------------------------------------------------------------------
# 6. Subir dataset (idempotente) y correr el experimento
# ---------------------------------------------------------------------------

def subir_dataset(client: Client) -> str:
    if client.has_dataset(dataset_name=DATASET_NAME):
        print(f"Dataset '{DATASET_NAME}' ya existe, se reutiliza.")
        return DATASET_NAME

    dataset = client.create_dataset(
        dataset_name=DATASET_NAME,
        description="Casos de evaluación del Agente Juez (preguntas ABIERTA) para Semantika",
    )

    with open(DATASET_PATH, encoding="utf-8") as f:
        filas = [json.loads(line) for line in f if line.strip()]

    for fila in filas:
        client.create_example(
            inputs={
                "pregunta": fila["pregunta"],
                "rubrica": fila["rubrica"],
                "respuesta_estudiante": fila["respuesta_estudiante"],
            },
            outputs={
                "nota_esperada_min": fila["nota_esperada_min"],
                "nota_esperada_max": fila["nota_esperada_max"],
            },
            metadata={"id": fila["id"], "categoria": fila["categoria"], "comentario": fila["comentario"]},
            dataset_id=dataset.id,
        )

    print(f"Dataset '{DATASET_NAME}' creado con {len(filas)} casos.")
    return DATASET_NAME


def main():
    client = Client()
    nombre_dataset = subir_dataset(client)

    evaluate(
        evaluar_respuesta,
        data=nombre_dataset,
        evaluators=[evaluador_rango_nota, evaluador_caso_evasion],
        experiment_prefix="agente-juez-abierta",
        client=client,
    )
    print(f"\nListo. Revisa los resultados en el proyecto LangSmith: {LANGSMITH_PROJECT}")


if __name__ == "__main__":
    main()

# -----------------------------------------------------------------------------
# NOTA: este script solo cubre la rama ABIERTA del Agente Juez. Las ramas
# binaria (OPCION_MULTIPLE/VERDADERO_FALSO/VISUAL_QUIZ/VIDEO_EXPLICATIVO) y
# DETECCION_ERRORES tienen sus propias reglas en AgentJudgeAgent.java y
# necesitan su propio dataset — se puede replicar el mismo patrón de este
# archivo (otra función construir_prompt_* + otro .jsonl).
# -----------------------------------------------------------------------------
