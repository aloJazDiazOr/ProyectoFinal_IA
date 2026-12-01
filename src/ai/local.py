"""Local Qwen tasks through the Ollama service."""

from __future__ import annotations

import os

import ollama
from dotenv import load_dotenv

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

MODEL_NAME = os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5:1.5b-instruct")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")


def model_available() -> bool:
    """Return whether the configured local chat model is installed and reachable."""
    try:
        available = {model.model for model in ollama.Client(host=OLLAMA_HOST, timeout=10).list().models}
        return MODEL_NAME in available
    except Exception:
        return False


def _generate(task: str, request_text: str) -> str:
    if not request_text.strip():
        raise ValueError("Escribe el texto de una solicitud.")
    client = ollama.Client(host=OLLAMA_HOST, timeout=180)
    response = client.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "Eres un asistente local para una demostración académica de trámites docentes ficticios. "
                    "Responde en español, de forma breve y clara. No inventes datos personales, reglas "
                    "institucionales, fechas ni documentos. Si falta contexto, dilo explícitamente."
                ),
            },
            {"role": "user", "content": f"Tarea: {task}\n\nSolicitud:\n{request_text[:8000]}"},
        ],
        options={"temperature": 0.2, "num_predict": 256},
    )
    return response.message.content.strip()


def summarize_request(request_text: str) -> str:
    return _generate("Resume la solicitud en dos o tres oraciones sin agregar información.", request_text)


def identify_missing_info(request_text: str) -> str:
    return _generate(
        "Indica qué información concreta podría faltar para entender o canalizar la solicitud. "
        "No afirmes que un documento es obligatorio si no aparece en el texto.",
        request_text,
    )


def draft_admin_note(request_text: str) -> str:
    return _generate(
        "Redacta una nota administrativa breve y neutral basada solo en el texto. "
        "Separa hechos expresados y datos pendientes; no resuelvas el trámite.",
        request_text,
    )


def answer_from_evidence(question: str, sources: list[dict]) -> str:
    if not sources:
        return "No encontré evidencia documental suficiente para responder."
    evidence = "\n\n".join(
        f"[{index}] {source['document']} - página {source['page']} - {source['section']}\n{source['text']}"
        for index, source in enumerate(sources, start=1)
    )
    return _generate(
        "Responde la pregunta usando exclusivamente los fragmentos numerados que siguen. "
        "Cita cada dato con [n], usando solo referencias incluidas. Si no hay evidencia suficiente, dilo. "
        "No agregues políticas ni referencias documentales.\n\n"
        f"Pregunta: {question.strip()}\n\nFragmentos:\n{evidence}",
        question,
    )
