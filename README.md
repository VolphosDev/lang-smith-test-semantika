# Evaluación Offline del Agente Juez con LangSmith (Semantika)

Evalúa `AgentJudgeAgent.java` en sus 3 ramas de evaluación sin tocar tu backend de Spring Boot ni tu VPS. Corre 100% desde tu máquina, llamando a Gemini directamente con los mismos prompts que usa tu aplicación Java.

---

## 1. Instalación y Entorno

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1   # En Windows PowerShell
pip install -r requirements.txt
```

*(Si sale error de permisos en PowerShell, ejecuta primero: `Set-ExecutionPolicy Unrestricted -Scope Process`)*

---

## 2. Configurar Credenciales (.env)

Crea o edita el archivo `.env` en esta misma carpeta:

```env
GOOGLE_API_KEY=tu_api_key_de_gemini
LANGSMITH_API_KEY=tu_api_key_de_langsmith
LANGSMITH_PROJECT=semantika-agente-juez
LANGSMITH_TRACING=true
```

---

## 3. Scripts de Evaluación por Rama

Hemos construido 3 scripts y datasets completos para probar todas las capacidades del `AgentJudgeAgent.java`:

### 🟢 1. Rama ABIERTA (Preguntas de desarrollo)
```powershell
python evaluar_agente_juez.py
```
* **Dataset:** `dataset_agente_juez_abierta.jsonl`
* **Prueba:** Detección de respuestas evasivas/vacías (asigna 0 exacto), respuestas completas, parciales e inversión de conceptos clave.

---

### 🔵 2. Rama BINARIA (Opción múltiple, V/F, Visual Quiz, Video Explicativo)
```powershell
python evaluar_agente_juez_binarias.py
```
* **Dataset:** `dataset_agente_juez_binarias.jsonl`
* **Prueba:** Evaluación estricta de binarias (solamente 100% o 0%, sin puntajes intermedios) e inclusión de explicación pedagógica de 3 a 4 oraciones.

---

### 🟡 3. Rama DETECCIÓN DE ERRORES (`DETECCION_ERRORES`)
```powershell
python evaluar_agente_juez_deteccion.py
```
* **Dataset:** `dataset_agente_juez_deteccion.jsonl`
* **Prueba:** Proporcionalidad de puntaje (50% por 1 error, 100% por 2 errores), regla de sinonimia rigurosa (rechaza `fatalista` por `pesimista`), rechazo de términos excesivamente generales y formato estructurado con arreglo `detalles` y `texto_corregido`.

---

## 4. Qué mirar en la consola gráfica de LangSmith

Al correr cualquiera de los scripts, entra a [smith.langchain.com](https://smith.langchain.com/):
1. Podrás ver la ejecución paso a paso (latencia, tokens de Gemini utilizados).
2. Verás cada caso con su etiqueta `nota_en_rango_esperado`.
3. Podrás inspeccionar la respuesta JSON completa generada por Gemini y comparar si el Agente Juez evalúa de forma justa y rigurosa.
