"""Streamlit entry point for EduGestión IA."""

from __future__ import annotations

from datetime import UTC, datetime
import hashlib
import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import aliased

from src.database.db import get_session, init_db
from src.database.models import (
    AIResponse, AdministrativeRequest, Campus, HistoryEvent, Municipality,
    Prediction, Region, RequestCategory, Teacher,
)
from src.database.seed import seed_database
from src.ml.training import load_metrics, predict_request, train_and_evaluate
from src.ai import local as local_ai
from src.ai.openai_rag import MODEL_NAME as OPENAI_MODEL, api_configured, answer_from_evidence as answer_openai
from src.rag.demo_docs import ensure_demo_pdf
from src.rag.retrieval import append_citations, index_demo_pdf, index_pdf, indexed_documents, retrieve

st.set_page_config(page_title="EduGestión IA", page_icon="🎓", layout="wide")


@st.cache_resource
def prepare_database() -> None:
    init_db()
    seed_database()


prepare_database()


def save(session, message: str) -> bool:
    try:
        session.commit()
        st.success(message)
        return True
    except IntegrityError:
        session.rollback()
        st.error("El registro ya existe o contiene una referencia inválida.")
        return False


def dashboard() -> None:
    st.title("Dashboard institucional")
    st.caption("Vista demostrativa con información completamente ficticia.")
    with get_session() as session:
        total = session.scalar(select(func.count()).select_from(AdministrativeRequest)) or 0
        pending = session.scalar(
            select(func.count()).select_from(AdministrativeRequest).where(
                AdministrativeRequest.status.in_(["Recibida", "En revisión", "En proceso"])
            )
        ) or 0
        teachers = session.scalar(select(func.count()).select_from(Teacher).where(Teacher.active.is_(True))) or 0
        campuses = session.scalar(select(func.count()).select_from(Campus).where(Campus.active.is_(True))) or 0
        by_category = session.execute(
            select(RequestCategory.name, func.count(AdministrativeRequest.id))
            .outerjoin(AdministrativeRequest, AdministrativeRequest.category_id == RequestCategory.id)
            .group_by(RequestCategory.id, RequestCategory.name)
            .order_by(func.count(AdministrativeRequest.id).desc())
        ).all()
        by_status = session.execute(
            select(AdministrativeRequest.status, func.count())
            .group_by(AdministrativeRequest.status)
            .order_by(AdministrativeRequest.status)
        ).all()
        recent = session.execute(
            select(
                AdministrativeRequest.subject, AdministrativeRequest.status,
                AdministrativeRequest.created_at, RequestCategory.name,
                Teacher.first_name, Teacher.last_name,
            )
            .join(Teacher, AdministrativeRequest.teacher_id == Teacher.id)
            .outerjoin(RequestCategory, AdministrativeRequest.category_id == RequestCategory.id)
            .order_by(AdministrativeRequest.created_at.desc()).limit(8)
        ).all()

    for col, label, value in zip(st.columns(4), ["Solicitudes", "Pendientes", "Docentes activos", "Planteles activos"], [total, pending, teachers, campuses]):
        col.metric(label, value)
    left, right = st.columns(2)
    with left:
        st.subheader("Solicitudes por categoría")
        frame = pd.DataFrame(by_category, columns=["Categoría", "Solicitudes"])
        st.plotly_chart(px.bar(frame, x="Categoría", y="Solicitudes", color="Categoría"), width="stretch")
    with right:
        st.subheader("Solicitudes por estado")
        frame = pd.DataFrame(by_status, columns=["Estado", "Solicitudes"])
        if frame.empty:
            st.info("Aún no hay solicitudes registradas.")
        else:
            st.plotly_chart(px.pie(frame, names="Estado", values="Solicitudes", hole=0.35), width="stretch")
    st.subheader("Actividad reciente")
    st.dataframe(pd.DataFrame([
        {"Solicitud": r.subject, "Docente": f"{r.first_name} {r.last_name}",
         "Categoría": r.name or "Sin clasificar", "Estado": r.status, "Fecha": r.created_at}
        for r in recent
    ]), hide_index=True, width="stretch")


def requests_page() -> None:
    st.title("Solicitudes administrativas")
    st.info("Usa solo información inventada en esta demostración.")
    with get_session() as session:
        teachers = session.scalars(select(Teacher).where(Teacher.active.is_(True)).order_by(Teacher.last_name)).all()
        categories = session.scalars(select(RequestCategory).order_by(RequestCategory.name)).all()
    teacher_options = {f"{t.employee_code} · {t.first_name} {t.last_name}": t.id for t in teachers}
    category_options = {c.name: c.id for c in categories}

    with st.expander("Registrar solicitud"):
        if teachers and categories:
            with st.form("new_request", clear_on_submit=True):
                teacher_label = st.selectbox("Docente", list(teacher_options))
                subject = st.text_input("Asunto", max_chars=180)
                description = st.text_area("Descripción")
                category = st.selectbox("Categoría real conocida", list(category_options))
                submitted = st.form_submit_button("Guardar solicitud", type="primary")
            if submitted:
                if not subject.strip() or not description.strip():
                    st.error("Completa el asunto y la descripción.")
                else:
                    with get_session() as session:
                        record = AdministrativeRequest(
                            teacher_id=teacher_options[teacher_label], category_id=category_options[category],
                            subject=subject.strip(), description=description.strip(), status="Recibida",
                        )
                        session.add(record)
                        session.flush()
                        session.add(HistoryEvent(entity_type="solicitud", entity_id=record.id, action="creada", details={"estado": "Recibida"}))
                        if save(session, "Solicitud guardada."):
                            st.rerun()
        else:
            st.warning("Agrega un docente y una categoría antes de registrar solicitudes.")

    with get_session() as session:
        rows = session.execute(
            select(
                AdministrativeRequest.id, AdministrativeRequest.subject, AdministrativeRequest.status,
                AdministrativeRequest.created_at, RequestCategory.name.label("category"),
                Teacher.employee_code, Teacher.first_name, Teacher.last_name,
            )
            .join(Teacher, AdministrativeRequest.teacher_id == Teacher.id)
            .outerjoin(RequestCategory, AdministrativeRequest.category_id == RequestCategory.id)
            .order_by(AdministrativeRequest.created_at.desc())
        ).all()
    st.subheader("Solicitudes registradas")
    st.dataframe(pd.DataFrame([
        {"ID": r.id, "Asunto": r.subject, "Docente": f"{r.employee_code} · {r.first_name} {r.last_name}",
         "Categoría": r.category or "Sin clasificar", "Estado": r.status, "Creada": r.created_at}
        for r in rows
    ]), hide_index=True, width="stretch")
    if rows:
        options = {f"#{r.id} · {r.subject}": r.id for r in rows}
        with st.form("update_request"):
            request_label = st.selectbox("Solicitud para actualizar", list(options))
            status = st.selectbox("Nuevo estado", ["Recibida", "En revisión", "En proceso", "Resuelta", "Rechazada"])
            submitted = st.form_submit_button("Actualizar seguimiento")
        if submitted:
            with get_session() as session:
                record = session.get(AdministrativeRequest, options[request_label])
                old = record.status
                record.status = status
                record.updated_at = datetime.now(UTC)
                record.resolved_at = datetime.now(UTC) if status in {"Resuelta", "Rechazada"} else None
                session.add(HistoryEvent(entity_type="solicitud", entity_id=record.id, action="estado_actualizado", details={"anterior": old, "nuevo": status}))
                if save(session, "Estado actualizado y agregado al historial."):
                    st.rerun()


def catalogs_page() -> None:
    st.title("Docentes y planteles")
    st.info("Usa nombres, correos y domicilios ficticios.")
    muni_tab, campus_tab, teacher_tab = st.tabs(["Municipios", "Planteles", "Docentes"])
    with muni_tab:
        with get_session() as session:
            regions = session.scalars(select(Region).order_by(Region.name)).all()
            rows = session.execute(select(Municipality.name, Region.name.label("region")).join(Region).order_by(Municipality.name)).all()
        region_options = {r.name: r.id for r in regions}
        if region_options:
            with st.form("new_municipality", clear_on_submit=True):
                region = st.selectbox("Región", list(region_options))
                name = st.text_input("Nombre del municipio")
                submitted = st.form_submit_button("Agregar municipio")
            if submitted:
                if not name.strip():
                    st.error("Escribe el nombre del municipio.")
                else:
                    with get_session() as session:
                        session.add(Municipality(region_id=region_options[region], name=name.strip()))
                        if save(session, "Municipio agregado."):
                            st.rerun()
        st.dataframe(pd.DataFrame(rows, columns=["Municipio", "Región"]), hide_index=True, width="stretch")
    with campus_tab:
        with get_session() as session:
            municipalities = session.execute(select(Municipality.id, Municipality.name, Region.name.label("region")).join(Region).order_by(Municipality.name)).all()
            rows = session.execute(select(Campus.name, Campus.code, Campus.active, Municipality.name.label("municipality")).join(Municipality).order_by(Campus.name)).all()
        options = {f"{m.name} · {m.region}": m.id for m in municipalities}
        if options:
            with st.form("new_campus", clear_on_submit=True):
                municipality = st.selectbox("Municipio", list(options))
                name = st.text_input("Nombre del plantel")
                code = st.text_input("Clave")
                address = st.text_input("Domicilio ficticio")
                submitted = st.form_submit_button("Agregar plantel")
            if submitted:
                if not name.strip() or not code.strip():
                    st.error("El nombre y la clave son obligatorios.")
                else:
                    with get_session() as session:
                        session.add(Campus(municipality_id=options[municipality], name=name.strip(), code=code.strip().upper(), address=address.strip() or "Domicilio ficticio"))
                        if save(session, "Plantel agregado."):
                            st.rerun()
        st.dataframe(pd.DataFrame(rows, columns=["Plantel", "Clave", "Activo", "Municipio"]), hide_index=True, width="stretch")
    with teacher_tab:
        with get_session() as session:
            campuses = session.execute(select(Campus.id, Campus.name, Campus.code, Municipality.name.label("municipality")).join(Municipality).where(Campus.active.is_(True)).order_by(Campus.name)).all()
            rows = session.execute(select(Teacher.employee_code, Teacher.first_name, Teacher.last_name, Teacher.email, Teacher.subject_area, Teacher.active, Campus.name.label("campus")).join(Campus).order_by(Teacher.last_name)).all()
        options = {f"{c.code} · {c.name} ({c.municipality})": c.id for c in campuses}
        if options:
            with st.form("new_teacher", clear_on_submit=True):
                campus = st.selectbox("Plantel", list(options))
                code = st.text_input("Clave ficticia")
                first = st.text_input("Nombre")
                last = st.text_input("Apellidos")
                email = st.text_input("Correo ficticio")
                subject = st.text_input("Área académica")
                submitted = st.form_submit_button("Agregar docente")
            if submitted:
                if not all(v.strip() for v in [code, first, last, email, subject]) or "@" not in email:
                    st.error("Completa los campos y usa un correo ficticio válido, como docente@example.invalid.")
                else:
                    with get_session() as session:
                        session.add(Teacher(campus_id=options[campus], employee_code=code.strip().upper(), first_name=first.strip(), last_name=last.strip(), email=email.strip().lower(), subject_area=subject.strip()))
                        if save(session, "Docente agregado."):
                            st.rerun()
        st.dataframe(pd.DataFrame(rows, columns=["Clave", "Nombre", "Apellidos", "Correo", "Área", "Activo", "Plantel"]), hide_index=True, width="stretch")


def classification_page() -> None:
    st.title("Clasificación automática")
    st.caption("Random Forest con TF-IDF; el conjunto de entrenamiento contiene solicitudes totalmente ficticias.")
    st.warning("Las métricas corresponden a textos sintéticos creados con plantillas. Sirven para demostrar el flujo y no representan el desempeño esperado con solicitudes reales.")

    metrics = load_metrics()
    if st.button("Entrenar o actualizar el modelo", type="primary"):
        try:
            train_and_evaluate()
            st.success("Modelo entrenado y evaluación guardada.")
            st.rerun()
        except Exception as exc:
            st.error(f"No se pudo entrenar el modelo: {exc}")
            return

    if metrics:
        st.write(f"Evaluación: {metrics['samples_train']} ejemplos de entrenamiento y {metrics['samples_test']} de prueba, separados con una semilla fija.")
        st.caption(f"Modelo: {metrics['model_name']} · actualizado {metrics['trained_at']}")
        columns = st.columns(4)
        for column, label, key in zip(
            columns,
            ["Accuracy", "Precision ponderada", "Recall ponderado", "F1 ponderado"],
            ["accuracy", "precision_weighted", "recall_weighted", "f1_weighted"],
        ):
            column.metric(label, f"{metrics[key]:.3f}")
        labels = metrics["classes"]
        confusion = pd.DataFrame(metrics["confusion_matrix"], index=labels, columns=labels)
        st.subheader("Matriz de confusión")
        st.plotly_chart(
            px.imshow(
                confusion,
                text_auto=True,
                aspect="auto",
                color_continuous_scale="Blues",
                labels={"x": "Predicción", "y": "Categoría real", "color": "Solicitudes"},
            ),
            width="stretch",
        )
    else:
        st.info("Entrena el modelo para generar métricas reales y habilitar las predicciones.")
        return

    with get_session() as session:
        categories = session.scalars(select(RequestCategory).order_by(RequestCategory.name)).all()
    category_ids = {category.name: category.id for category in categories}
    with st.form("classify_request"):
        request_text = st.text_area("Texto de una solicitud nueva", height=130)
        actual_choice = st.selectbox("Categoría real conocida (opcional)", ["Sin evaluar", *category_ids])
        submitted = st.form_submit_button("Clasificar solicitud", type="primary")
    if submitted:
        if not request_text.strip():
            st.error("Escribe el texto de la solicitud.")
        else:
            try:
                predicted_name, confidence = predict_request(request_text.strip())
                actual_id = category_ids.get(actual_choice)
                with get_session() as session:
                    predicted_id = category_ids[predicted_name]
                    prediction = Prediction(
                        request_text=request_text.strip(),
                        predicted_category_id=predicted_id,
                        actual_category_id=actual_id,
                        confidence=confidence,
                        model_name=metrics["model_name"],
                    )
                    session.add(prediction)
                    session.flush()
                    session.add(HistoryEvent(
                        entity_type="prediccion",
                        entity_id=prediction.id,
                        action="clasificada",
                        details={"categoria_predicha": predicted_name, "evaluada": actual_id is not None},
                    ))
                    if save(session, "Predicción guardada en SQLite."):
                        st.rerun()
            except (FileNotFoundError, KeyError, ValueError) as exc:
                st.error(f"No se pudo clasificar la solicitud: {exc}")

    ActualCategory = aliased(RequestCategory)
    with get_session() as session:
        history = session.execute(
            select(
                Prediction.id,
                Prediction.request_text,
                Prediction.confidence,
                Prediction.predicted_at,
                RequestCategory.name.label("predicted"),
                ActualCategory.name.label("actual"),
            )
            .join(RequestCategory, Prediction.predicted_category_id == RequestCategory.id)
            .outerjoin(ActualCategory, Prediction.actual_category_id == ActualCategory.id)
            .order_by(Prediction.predicted_at.desc())
            .limit(30)
        ).all()
    st.subheader("Historial de predicciones")
    st.dataframe(pd.DataFrame([
        {
            "ID": row.id,
            "Solicitud": row.request_text,
            "Predicción": row.predicted,
            "Confianza": f"{row.confidence:.1%}",
            "Categoría real": row.actual or "Pendiente",
            "Coincide": "Sí" if row.actual and row.actual == row.predicted else ("No" if row.actual else "Sin evaluar"),
            "Fecha": row.predicted_at,
        }
        for row in history
    ]), hide_index=True, width="stretch")


def save_ai_response(provider: str, model: str, task: str, prompt: str, response: str, sources: list[dict]) -> None:
    with get_session() as session:
        record = AIResponse(
            provider=provider,
            model_name=model,
            task=task,
            input_text=prompt,
            response_text=response,
            citations=[
                {"document": item["document"], "page": item["page"], "section": item["section"],
                 "text": item["text"], "similarity": item["similarity"]}
                for item in sources
            ],
        )
        session.add(record)
        session.flush()
        session.add(HistoryEvent(
            entity_type="respuesta_ia", entity_id=record.id, action="generada",
            details={"proveedor": provider, "tarea": task},
        ))
        save(session, "Respuesta guardada en el historial.")


def show_sources(sources: list[dict]) -> None:
    st.subheader("Referencias recuperadas")
    if not sources:
        st.info("No se encontraron fragmentos que alcancen el nivel mínimo de relevancia.")
        return
    for index, source in enumerate(sources, start=1):
        with st.expander(
            f"[{index}] {source['document']} · página {source['page']} · {source['section']} · similitud {source['similarity']:.2f}"
        ):
            st.write(source["text"])


def assistant_page() -> None:
    st.title("Asistentes y consulta documental")
    st.caption("La guía incluida es ficticia; las respuestas se guardan en el historial local.")
    docs_tab, openai_tab, local_tab = st.tabs(["Documentos", "OpenAI con RAG", "Qwen local"])

    with docs_tab:
        st.subheader("Indexación de documentos PDF")
        st.write("La app extrae el texto, conserva página y apartado, y crea embeddings locales con Ollama para buscar fragmentos.")
        if st.button("Crear e indexar la guía ficticia", key="index_demo"):
            try:
                with st.spinner("Generando embeddings locales e indexando..."):
                    ensure_demo_pdf()
                    summary = index_demo_pdf()
                st.success(f"{summary['document']}: {summary['pages']} páginas, {summary['chunks']} fragmentos indexados.")
            except Exception as exc:
                st.error(f"No se pudo indexar la guía: {exc}")

        uploaded = st.file_uploader("O selecciona otro PDF ficticio", type=["pdf"], key="pdf_upload")
        if uploaded and st.button("Indexar PDF seleccionado", key="index_uploaded"):
            try:
                content = uploaded.getvalue()
                digest = hashlib.sha256(content).hexdigest()[:12]
                safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(uploaded.name).name)
                upload_path = Path(__file__).resolve().parent / "data" / "uploads" / f"{digest}_{safe_name}"
                upload_path.parent.mkdir(parents=True, exist_ok=True)
                upload_path.write_bytes(content)
                with st.spinner("Extrayendo el PDF e indexando con embeddings locales..."):
                    summary = index_pdf(upload_path)
                st.success(f"{summary['document']}: {summary['pages']} páginas, {summary['chunks']} fragmentos indexados.")
            except Exception as exc:
                st.error(f"No se pudo indexar el PDF: {exc}")

        documents = indexed_documents()
        st.subheader("Documentos indexados")
        st.dataframe(pd.DataFrame(documents, columns=["id", "title", "file_name", "pages", "indexed_at"]), hide_index=True, width="stretch")

    with openai_tab:
        st.subheader("Orientación administrativa en línea")
        if not api_configured():
            st.info("Para habilitar OpenAI, copia .env.example a .env y configura OPENAI_API_KEY localmente. No pegues tu clave en el chat.")
        else:
            with st.form("openai_question"):
                question = st.text_area("Pregunta basada en los documentos indexados", height=100)
                submitted = st.form_submit_button("Consultar OpenAI con evidencia", type="primary")
            if submitted:
                if not question.strip():
                    st.error("Escribe una pregunta.")
                else:
                    try:
                        with st.spinner("Buscando evidencia y consultando OpenAI..."):
                            sources = retrieve(question)
                            answer = answer_openai(question, sources)
                            answer = append_citations(answer, sources)
                        st.session_state["openai_answer"] = answer
                        st.session_state["openai_sources"] = sources
                        save_ai_response("openai", OPENAI_MODEL, "consulta documental", question, answer, sources)
                    except Exception as exc:
                        st.error(f"No se pudo completar la consulta: {exc}")
            if "openai_answer" in st.session_state:
                st.markdown(st.session_state["openai_answer"])
                show_sources(st.session_state.get("openai_sources", []))

    with local_tab:
        st.subheader("Tareas con Qwen mediante Ollama")
        st.caption(f"Modelo local: {local_ai.MODEL_NAME}. El equipo procesa las solicitudes por CPU.")
        if not local_ai.model_available():
            st.warning("Ollama no responde o el modelo Qwen no está instalado. Inicia Ollama y revisa la configuración local.")
        with st.form("local_task"):
            task = st.selectbox("Tarea", ["Resumir solicitud", "Identificar información faltante", "Redactar nota administrativa", "Consultar documentos (RAG)"])
            local_input = st.text_area("Texto de la solicitud o pregunta", height=110)
            submitted = st.form_submit_button("Ejecutar con Qwen", type="primary")
        if submitted:
            if not local_input.strip():
                st.error("Escribe un texto o una pregunta.")
            else:
                try:
                    with st.spinner("Qwen está respondiendo localmente..."):
                        sources = retrieve(local_input) if task == "Consultar documentos (RAG)" else []
                        if task == "Resumir solicitud":
                            answer = local_ai.summarize_request(local_input)
                        elif task == "Identificar información faltante":
                            answer = local_ai.identify_missing_info(local_input)
                        elif task == "Redactar nota administrativa":
                            answer = local_ai.draft_admin_note(local_input)
                        else:
                            answer = local_ai.answer_from_evidence(local_input, sources)
                            answer = append_citations(answer, sources)
                    st.session_state["local_answer"] = answer
                    st.session_state["local_sources"] = sources
                    save_ai_response("ollama", local_ai.MODEL_NAME, task, local_input, answer, sources)
                except Exception as exc:
                    st.error(f"No se pudo completar la tarea local: {exc}")
        if "local_answer" in st.session_state:
            st.markdown(st.session_state["local_answer"])
            if st.session_state.get("local_sources"):
                show_sources(st.session_state["local_sources"])

    with get_session() as session:
        history = session.scalars(select(AIResponse).order_by(AIResponse.created_at.desc()).limit(20)).all()
    st.subheader("Historial de respuestas de IA")
    for record in history:
        with st.expander(f"{record.provider} · {record.task} · {record.created_at:%Y-%m-%d %H:%M}"):
            st.write(f"Modelo: {record.model_name}")
            st.markdown(f"**Entrada:** {record.input_text}")
            st.markdown(record.response_text)
            if record.citations:
                show_sources(record.citations)


st.sidebar.title("EduGestión IA")
st.sidebar.caption("Prototipo académico · datos ficticios")
page = st.sidebar.radio("Navegación", ["Dashboard", "Solicitudes", "Docentes y planteles", "Clasificación ML", "Asistentes y documentos"])
if page == "Dashboard":
    dashboard()
elif page == "Solicitudes":
    requests_page()
elif page == "Docentes y planteles":
    catalogs_page()
elif page == "Asistentes y documentos":
    assistant_page()
else:
    classification_page()
