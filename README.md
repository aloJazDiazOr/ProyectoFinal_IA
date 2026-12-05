# EduGestión IA

Prototipo académico para administrar solicitudes docentes ficticias, analizarlas con aprendizaje automático y consultar documentos de demostración mediante IA local o en línea.

> **Solo demostración:** todas las personas, reglas, solicitudes, planteles y documentos incluidos son inventados. No cargues información personal ni uses las orientaciones para resolver trámites reales.

## Funciones actuales

- Dashboard con indicadores y gráficas interactivas.
- Catálogos de regiones, municipios, planteles, docentes y categorías.
- Registro y seguimiento de solicitudes con eventos de historial.
- Clasificador Random Forest con TF-IDF, métricas de evaluación y matriz de confusión.
- Historial persistente de predicciones y respuestas de IA.
- Asistente local Qwen para resumir, revisar información faltante y redactar notas administrativas.
- Indexación de PDFs en ChromaDB con embeddings de Ollama, búsqueda por similitud y referencias a documento, página, apartado y fragmento.
- Asistente OpenAI que responde sobre los fragmentos recuperados cuando se configura una clave localmente.
- SQLite para los datos transaccionales; ChromaDB guarda los vectores en el proyecto.

## Estructura

```text
app.py
src/
  ai/                 Integraciones de Ollama y OpenAI
  database/            Modelos, sesiones y datos iniciales
  ml/                  Datos sintéticos y clasificador
  rag/                 PDF ficticio, fragmentación y recuperación
data/
  documentos/          PDF de demostración
  ml_training_data.csv Datos ficticios de entrenamiento
models/                Modelo y métricas de evaluación
```

La base de datos se crea en `data/edugestion.db`. `data/uploads/`, `.env`, `.venv/` y `chroma_db/` se mantienen fuera de Git. Los archivos de modelo entrenado y las métricas quedan en `models/`.

## Requisitos

- Windows de 64 bits y Python 3.12.
- Git y PowerShell.
- Para Qwen y los embeddings: Ollama y conexión a Internet solo para la descarga inicial de los modelos.
- Recomendación para esta computadora: Qwen 2.5 1.5B y `nomic-embed-text`. Se ejecutan localmente por CPU.
- OpenAI es opcional y requiere Internet y una API key configurada en el archivo local `.env`.

## Preparar el entorno

En PowerShell, desde la carpeta del proyecto:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

`requirements.txt` fija las dependencias directas. `requirements-lock.txt` registra las versiones completas verificadas en este entorno de Windows.

## Ollama local

En este equipo, Ollama se instaló en `D:\Apps\Ollama` y los modelos se guardan en `D:\OllamaModels` para no llenar la unidad C:. La variable de usuario `OLLAMA_MODELS` ya apunta a esa carpeta. Si la variable todavía no aparece en la sesión, abre una nueva ventana de PowerShell.

Si Ollama no está corriendo, inicia el servicio en una ventana y déjala abierta:

```powershell
& 'D:\Apps\Ollama\ollama.exe' serve
```

La primera vez, descarga los modelos:

```powershell
& 'D:\Apps\Ollama\ollama.exe' pull qwen2.5:1.5b-instruct
& 'D:\Apps\Ollama\ollama.exe' pull nomic-embed-text
```

Ollama y ambos modelos ya están instalados en este equipo. Si instalas Ollama en otra ruta o computadora, ajusta `OLLAMA_HOST`, `OLLAMA_CHAT_MODEL` y `OLLAMA_EMBED_MODEL` en `.env` y sigue la ubicación que hayas elegido para los modelos.

## Base de datos, modelo y documentos

Con el entorno virtual activo o usando el ejecutable directamente:

```powershell
.\.venv\Scripts\python.exe -m src.database.seed
.\.venv\Scripts\python.exe -m src.ml.training
.\.venv\Scripts\python.exe -m src.rag.retrieval
```

La carga de base de datos es repetible. El script del clasificador guarda `models/request_classifier.joblib` y `models/evaluation_metrics.json`. El último comando indexa la guía ficticia en ChromaDB y guarda la referencia documental en SQLite.

## Ejecutar la aplicación

Con el servicio de Ollama activo:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit abre la aplicación en el navegador local. Para detenerla, usa `Ctrl+C` en su terminal.

## OpenAI opcional

1. Copia `.env.example` a `.env`.
2. Edita `.env` localmente y agrega `OPENAI_API_KEY`.
3. Si tu cuenta usa otro modelo, cambia `OPENAI_MODEL`.
4. Reinicia Streamlit.

`.env` está excluido de Git. Nunca publiques ni compartas una API key.

## Evaluación del clasificador

La partición usa 810 textos de entrenamiento y 270 de prueba, con `random_state=42` y separación estratificada. La última ejecución obtuvo accuracy, precision ponderada, recall ponderado y F1 ponderado de `1.000`, y cero errores en la matriz de confusión. Estos valores son resultados reales de esa ejecución sobre 1,080 textos generados con plantillas. **No miden generalización a solicitudes reales**; la pantalla del clasificador muestra esta limitación junto a las métricas.

## Uso de Git

```powershell
git init
git add .
git status
git commit -m "Crear prototipo EduGestión IA"
```

El remoto `origin` está configurado para `https://github.com/aloJazDiazOr/ProyectoFinal_IA`. Al preparar esta documentación, la rama local `main` seguía `origin/main` sin cambios pendientes. Antes de compartir el repositorio, revisa `git status` y confirma que `.env`, la base de datos y `chroma_db/` no estén incluidos.
