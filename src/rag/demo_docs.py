"""Create the deliberately fictional PDF used for the academic demo."""

from __future__ import annotations

from pathlib import Path

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEMO_PDF = PROJECT_ROOT / "data" / "documentos" / "guia_administrativa_ficticia.pdf"

PAGES = [
    (
        "Orientación general y permisos",
        [
            (
                "Apartado 1. Permisos de demostración",
                "En este ejercicio ficticio, una solicitud de permiso ordinario se presenta mediante el formato D-01 con cinco días hábiles de anticipación. Si el supuesto es imprevisto, la persona registra una explicación dentro de las siguientes veinticuatro horas. La autoridad revisora confirma la recepción por el canal de demostración. Estos plazos son inventados y no sustituyen una disposición oficial.",
            ),
            (
                "Apartado 2. Constancias",
                "Para practicar la emisión de una constancia se utiliza el formato D-02 y una clave docente de ejemplo. El área ficticia de control escolar registra la solicitud y prevé una respuesta dentro de tres días hábiles. La constancia de práctica no tiene validez oficial ni acredita relación laboral alguna.",
            ),
        ],
    ),
    (
        "Pagos y adscripción",
        [
            (
                "Apartado 3. Aclaraciones de pago",
                "Las diferencias en recibos creados para la demostración se describen en el formato D-03. Se recomienda anotar el periodo ficticio, el concepto que se desea revisar y una vía de contacto inventada. El área de nómina de ejemplo entrega un acuse en dos días hábiles y una respuesta de práctica en un máximo de ocho días hábiles.",
            ),
            (
                "Apartado 4. Cambio de adscripción",
                "El caso académico de cambio de adscripción se registra en el formato D-04. La persona indica el plantel actual, el plantel que solicita y el motivo general. Para el ejercicio se supone que las solicitudes se revisan al final de cada semestre y que dependen de la disponibilidad de plazas ficticias. Este texto no establece un derecho ni un procedimiento real.",
            ),
        ],
    ),
    (
        "Protección de datos y alcance",
        [
            (
                "Apartado 5. Información para la práctica",
                "EduGestión IA utiliza únicamente datos inventados. Los ejemplos no deben incluir nombres reales, datos de contacto reales, información médica identificable ni números oficiales. Si una solicitud de demostración no incluye asunto, plantel ficticio o una explicación suficiente, el área puede pedir que se complete antes de continuar.",
            ),
            (
                "Apartado 6. Alcance de esta guía",
                "Esta guía fue creada exclusivamente para una actividad académica. No es un reglamento, no pertenece a una institución real y no debe utilizarse para decidir casos laborales. Ante una duda real, se debe consultar la normativa aplicable y al área administrativa correspondiente.",
            ),
        ],
    ),
]


def ensure_demo_pdf(path: Path = DEMO_PDF, force: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        return path
    document = pymupdf.open()
    for title, sections in PAGES:
        page = document.new_page(width=595, height=842)
        page.insert_textbox(pymupdf.Rect(48, 56, 548, 115), f"FICTICIO - {title}", fontsize=19, fontname="hebo", color=(0.1, 0.2, 0.35))
        y = 145
        for heading, body in sections:
            heading_rect = pymupdf.Rect(48, y, 548, y + 24)
            if page.insert_textbox(heading_rect, heading, fontsize=12, fontname="hebo", color=(0.1, 0.25, 0.4)) < 0:
                raise ValueError(f"El encabezado no cabe en la página {document.page_count}.")
            y += 30
            body_rect = pymupdf.Rect(48, y, 548, y + 140)
            remaining_height = page.insert_textbox(body_rect, body, fontsize=10.5, fontname="helv", lineheight=1.25)
            if remaining_height < 0:
                raise ValueError(f"El texto no cabe en la página {document.page_count}.")
            used_height = body_rect.height - remaining_height
            y += used_height + 48
        page.insert_text((48, 812), f"Guía ficticia - Página {document.page_count}", fontsize=8, color=(0.4, 0.4, 0.4))
    document.set_metadata({"title": "Guía administrativa ficticia para docentes", "author": "EduGestión IA · demostración académica"})
    document.save(path, garbage=4, deflate=True)
    document.close()
    return path


if __name__ == "__main__":
    print(ensure_demo_pdf(force=True))
