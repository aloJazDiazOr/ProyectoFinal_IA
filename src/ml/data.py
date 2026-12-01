"""Deterministic synthetic text data used to train the demo classifier."""

from __future__ import annotations

import csv
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "ml_training_data.csv"

SYNTHETIC_PATTERNS = {
    "Licencias y permisos": {
        "requests": [
            "licencia médica", "permiso económico", "permiso por asunto personal",
            "justificación de ausencia", "licencia por cuidados familiares",
            "permiso para asistir a una consulta",
        ],
        "contexts": [
            "por motivos de salud", "para una cita médica", "por una diligencia personal",
            "para atender un asunto familiar", "durante el próximo viernes",
        ],
        "closings": [
            "Agradezco que me indiquen los requisitos.",
            "¿Podrían informarme qué documentos debo presentar?",
            "Necesito conocer el procedimiento y los plazos.",
        ],
        "openings": ["Solicito tramitar", "Quisiera gestionar", "Necesito información para pedir"],
    },
    "Incidencias de pago": {
        "requests": [
            "una aclaración de mi pago", "la revisión de mi recibo de nómina",
            "la corrección de una percepción", "la aclaración de un descuento",
            "la revisión del pago de horas", "información sobre una quincena pendiente",
        ],
        "contexts": [
            "del periodo de demostración", "por horas frente a grupo", "que aparece en el comprobante",
            "del ciclo escolar actual", "que no se refleja en el recibo",
        ],
        "closings": [
            "Solicito orientación para revisar el caso.",
            "¿Me indican qué comprobantes ficticios debo entregar?",
            "Quisiera conocer el procedimiento de aclaración.",
        ],
        "openings": ["Solicito", "Quisiera tramitar", "Necesito apoyo para gestionar"],
    },
    "Constancias": {
        "requests": [
            "una constancia de trabajo", "una constancia de servicio",
            "un comprobante de antigüedad", "una constancia de horario docente",
            "un documento que acredite mi adscripción", "una constancia laboral",
        ],
        "contexts": [
            "para un trámite académico", "del semestre actual", "con mis años de servicio",
            "para integrar un expediente", "con los datos de mi plantel",
        ],
        "closings": [
            "Agradezco información sobre el tiempo de emisión.",
            "¿Podrían indicarme dónde se presenta la solicitud?",
            "Necesito conocer los requisitos para obtenerla.",
        ],
        "openings": ["Solicito emitir", "Quisiera obtener", "Necesito tramitar"],
    },
    "Cambio de adscripción": {
        "requests": [
            "un cambio de adscripción", "mi traslado a otro plantel",
            "una reubicación de centro de trabajo", "el movimiento a otro municipio",
            "la permuta de plantel", "un cambio de centro educativo",
        ],
        "contexts": [
            "para el siguiente ciclo escolar", "a un plantel del municipio vecino",
            "por motivos de traslado", "a una localidad más cercana", "cuando abra la convocatoria",
        ],
        "closings": [
            "Solicito conocer los requisitos del trámite.",
            "¿Me informan cuáles son las fechas de recepción?",
            "Quisiera orientación sobre el procedimiento vigente.",
        ],
        "openings": ["Solicito iniciar", "Quisiera gestionar", "Necesito información para solicitar"],
    },
}


def synthetic_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for category, parts in SYNTHETIC_PATTERNS.items():
        for opening in parts["openings"]:
            for request in parts["requests"]:
                for context in parts["contexts"]:
                    for closing in parts["closings"]:
                        text = f"{opening} {request} {context}. {closing}"
                        rows.append({"text": text, "category": category})
    return rows


def write_synthetic_csv(path: Path = DATA_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = synthetic_rows()
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["text", "category"])
        writer.writeheader()
        writer.writerows(rows)
    return path


if __name__ == "__main__":
    output = write_synthetic_csv()
    print(f"Datos sintéticos escritos en {output} ({len(synthetic_rows())} filas).")
