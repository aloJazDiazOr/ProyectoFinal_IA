"""Idempotent seed data for local academic demonstrations."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import select

from .db import get_session, init_db
from .models import (
    AdministrativeRequest,
    Campus,
    Municipality,
    Region,
    RequestCategory,
    Teacher,
)

CATEGORIES = [
    ("Licencias y permisos", "licencias-permisos", "Solicitudes de licencia, permiso o justificación."),
    ("Incidencias de pago", "incidencias-pago", "Dudas o aclaraciones ficticias sobre percepciones y pagos."),
    ("Constancias", "constancias", "Emisión de constancias y comprobantes laborales."),
    ("Cambio de adscripción", "cambio-adscripcion", "Solicitudes de cambio de plantel o adscripción."),
]

SAMPLE_REQUESTS = [
    ("Constancia de servicio", "Solicito una constancia laboral para un trámite académico."),
    ("Aclaración de pago", "Mi comprobante ficticio no refleja el concepto de horas adicionales."),
    ("Permiso por consulta", "Solicito permiso para acudir a una consulta médica el próximo jueves."),
    ("Cambio de plantel", "Quisiera conocer los requisitos para solicitar cambio de adscripción."),
    ("Constancia de antigüedad", "Necesito comprobar mis años de servicio mediante una constancia."),
    ("Pago pendiente", "No aparece registrado el pago correspondiente al periodo de demostración."),
    ("Licencia personal", "Deseo información sobre el trámite de licencia por motivos personales."),
    ("Solicitud de traslado", "Solicito orientación para cambiar de plantel al municipio vecino."),
    ("Comprobante laboral", "Requiero un documento que acredite que trabajo en el plantel."),
    ("Revisión de nómina", "Pido revisar una diferencia ficticia en el recibo de pago."),
    ("Permiso económico", "¿Cuál es el procedimiento para pedir un permiso económico?"),
    ("Adscripción docente", "Quiero conocer las fechas para concursar por un cambio de adscripción."),
    ("Constancia de horario", "Solicito una constancia con mi horario docente del semestre."),
    ("Duda de percepciones", "Tengo una duda sobre un descuento que aparece en mi recibo ficticio."),
    ("Licencia médica", "¿Qué documentos se necesitan para registrar una licencia médica?"),
    ("Cambio de centro", "Me interesa solicitar movimiento a otro centro educativo."),
    ("Constancia de trabajo", "Favor de expedir una constancia de trabajo para un trámite."),
    ("Pago de horas", "Solicito aclaración del pago de horas frente a grupo registradas."),
    ("Permiso de ausencia", "Necesito tramitar permiso para ausentarme un día por una diligencia."),
    ("Solicitud de reubicación", "Quisiera pedir reubicación a un plantel más cercano a mi domicilio."),
]


def seed_database() -> None:
    init_db()
    with get_session() as session:
        region = session.scalar(select(Region).where(Region.code == "DEMO-N"))
        if region is None:
            region = Region(name="Región Demostrativa Norte", code="DEMO-N")
            session.add(region)
            session.flush()

        municipality_names = ["Villa Esperanza", "San Miguel del Valle", "Puerto Claro", "Los Pinos"]
        municipalities: list[Municipality] = []
        for name in municipality_names:
            municipality = session.scalar(
                select(Municipality).where(Municipality.region_id == region.id, Municipality.name == name)
            )
            if municipality is None:
                municipality = Municipality(region_id=region.id, name=name)
                session.add(municipality)
                session.flush()
            municipalities.append(municipality)

        campuses: list[Campus] = []
        for index, municipality in enumerate(municipalities, start=1):
            code = f"PL-DEMO-{index:02d}"
            campus = session.scalar(select(Campus).where(Campus.code == code))
            if campus is None:
                campus = Campus(
                    municipality_id=municipality.id,
                    name=f"Plantel Demostrativo {index}",
                    code=code,
                    address=f"Avenida Ficticia {100 + index}, {municipality.name}",
                )
                session.add(campus)
                session.flush()
            campuses.append(campus)

        category_by_slug: dict[str, RequestCategory] = {}
        for name, slug, description in CATEGORIES:
            category = session.scalar(select(RequestCategory).where(RequestCategory.slug == slug))
            if category is None:
                category = RequestCategory(name=name, slug=slug, description=description)
                session.add(category)
                session.flush()
            category_by_slug[slug] = category

        teacher_names = [
            ("Alex", "Luna", "Matemáticas"), ("Sam", "Ríos", "Biología"),
            ("Noa", "Vega", "Historia"), ("Dani", "Solís", "Informática"),
            ("Ari", "Cruz", "Física"), ("Cris", "León", "Literatura"),
            ("Vale", "Mora", "Química"), ("Ren", "Soto", "Inglés"),
        ]
        teachers: list[Teacher] = []
        for index, (first, last, subject) in enumerate(teacher_names, start=1):
            employee_code = f"DOC-DEMO-{index:03d}"
            teacher = session.scalar(select(Teacher).where(Teacher.employee_code == employee_code))
            if teacher is None:
                teacher = Teacher(
                    campus_id=campuses[(index - 1) % len(campuses)].id,
                    employee_code=employee_code,
                    first_name=first,
                    last_name=last,
                    email=f"{employee_code.lower()}@example.invalid",
                    subject_area=subject,
                )
                session.add(teacher)
                session.flush()
            teachers.append(teacher)

        if session.scalar(select(AdministrativeRequest.id).limit(1)) is None:
            slugs = ["constancias", "incidencias-pago", "licencias-permisos", "cambio-adscripcion"]
            base_time = datetime.now(UTC) - timedelta(days=len(SAMPLE_REQUESTS))
            for index, (subject, description) in enumerate(SAMPLE_REQUESTS):
                status = ["Recibida", "En revisión", "En proceso", "Resuelta"][index % 4]
                created = base_time + timedelta(days=index)
                session.add(
                    AdministrativeRequest(
                        teacher_id=teachers[index % len(teachers)].id,
                        category_id=category_by_slug[slugs[index % len(slugs)]].id,
                        subject=subject,
                        description=description,
                        status=status,
                        created_at=created,
                        updated_at=created,
                        resolved_at=created + timedelta(days=2) if status == "Resuelta" else None,
                    )
                )
        session.commit()


if __name__ == "__main__":
    seed_database()
    print("Base de datos ficticia lista.")
