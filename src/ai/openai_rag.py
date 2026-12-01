"""Online OpenAI answer generation grounded in retrieved document excerpts."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from openai import OpenAI

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")


def api_configured() -> bool:
    return bool(os.getenv("OPENAI_API_KEY", "").strip())


def answer_from_evidence(question: str, sources: list[dict]) -> str:
    if not sources:
        return "No encontré fragmentos documentales pertinentes. No puedo fundamentar una respuesta con los documentos cargados."
    if not api_configured():
        raise RuntimeError("OpenAI no está configurado. Copia .env.example a .env y agrega tu clave localmente; no la compartas en el chat.")

    evidence = "\n\n".join(
        f"[{index}] Documento: {source['document']}; página {source['page']}; apartado: {source['section']}\n"
        f"Fragmento original:\n{source['text']}"
        for index, source in enumerate(sources, start=1)
    )
    client = OpenAI(timeout=60)
    response = client.responses.create(
        model=MODEL_NAME,
        instructions=(
            "Responde en español a consultas administrativas sobre una institución ficticia de demostración. "
            "Utiliza exclusivamente la evidencia proporcionada. Cita cada afirmación factual con [n], usando "
            "solo los números de evidencia presentes. No inventes nombres de documentos, páginas, apartados, "
            "reglas ni citas. Si la evidencia no basta, indícalo y pide consultar al área responsable."
        ),
        input=f"Pregunta:\n{question.strip()}\n\nEvidencia recuperada:\n{evidence}",
        max_output_tokens=500,
    )
    return response.output_text.strip()
