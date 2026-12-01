"""SQLAlchemy models for the fictional institutional records."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Boolean, CheckConstraint, DateTime, ForeignKey, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class Region(Base):
    __tablename__ = "regions"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True, nullable=False)
    code: Mapped[str] = mapped_column(String(20), unique=True, nullable=False)
    municipalities: Mapped[list[Municipality]] = relationship(back_populates="region")


class Municipality(Base):
    __tablename__ = "municipalities"
    __table_args__ = (UniqueConstraint("region_id", "name", name="uq_municipality_region_name"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    region_id: Mapped[int] = mapped_column(ForeignKey("regions.id"), nullable=False)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    region: Mapped[Region] = relationship(back_populates="municipalities")
    campuses: Mapped[list[Campus]] = relationship(back_populates="municipality")


class Campus(Base):
    __tablename__ = "campuses"

    id: Mapped[int] = mapped_column(primary_key=True)
    municipality_id: Mapped[int] = mapped_column(ForeignKey("municipalities.id"), nullable=False)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    code: Mapped[str] = mapped_column(String(24), unique=True, nullable=False)
    address: Mapped[str] = mapped_column(String(200), nullable=False, default="Domicilio ficticio")
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    municipality: Mapped[Municipality] = relationship(back_populates="campuses")
    teachers: Mapped[list[Teacher]] = relationship(back_populates="campus")


class Teacher(Base):
    __tablename__ = "teachers"

    id: Mapped[int] = mapped_column(primary_key=True)
    campus_id: Mapped[int] = mapped_column(ForeignKey("campuses.id"), nullable=False)
    employee_code: Mapped[str] = mapped_column(String(24), unique=True, nullable=False)
    first_name: Mapped[str] = mapped_column(String(80), nullable=False)
    last_name: Mapped[str] = mapped_column(String(100), nullable=False)
    email: Mapped[str] = mapped_column(String(160), unique=True, nullable=False)
    subject_area: Mapped[str] = mapped_column(String(100), nullable=False)
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    campus: Mapped[Campus] = relationship(back_populates="teachers")
    requests: Mapped[list[AdministrativeRequest]] = relationship(back_populates="teacher")


class RequestCategory(Base):
    __tablename__ = "request_categories"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True, nullable=False)
    slug: Mapped[str] = mapped_column(String(100), unique=True, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    requests: Mapped[list[AdministrativeRequest]] = relationship(back_populates="category")


class AdministrativeRequest(Base):
    __tablename__ = "administrative_requests"
    __table_args__ = (
        CheckConstraint(
            "status IN ('Recibida', 'En revisión', 'En proceso', 'Resuelta', 'Rechazada')",
            name="ck_request_status",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    teacher_id: Mapped[int] = mapped_column(ForeignKey("teachers.id"), nullable=False)
    category_id: Mapped[int | None] = mapped_column(ForeignKey("request_categories.id"))
    subject: Mapped[str] = mapped_column(String(180), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="Recibida")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    teacher: Mapped[Teacher] = relationship(back_populates="requests")
    category: Mapped[RequestCategory | None] = relationship(back_populates="requests")
    predictions: Mapped[list[Prediction]] = relationship(back_populates="request")
    ai_responses: Mapped[list[AIResponse]] = relationship(back_populates="request")


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    file_name: Mapped[str] = mapped_column(String(240), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    page_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    storage_path: Mapped[str] = mapped_column(String(400), nullable=False)
    chroma_collection: Mapped[str | None] = mapped_column(String(120))
    indexed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    request_id: Mapped[int | None] = mapped_column(ForeignKey("administrative_requests.id"))
    request_text: Mapped[str] = mapped_column(Text, nullable=False)
    predicted_category_id: Mapped[int] = mapped_column(ForeignKey("request_categories.id"), nullable=False)
    actual_category_id: Mapped[int | None] = mapped_column(ForeignKey("request_categories.id"))
    confidence: Mapped[float] = mapped_column(nullable=False)
    model_name: Mapped[str] = mapped_column(String(120), nullable=False)
    predicted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    request: Mapped[AdministrativeRequest | None] = relationship(back_populates="predictions")
    predicted_category: Mapped[RequestCategory] = relationship(foreign_keys=[predicted_category_id])
    actual_category: Mapped[RequestCategory | None] = relationship(foreign_keys=[actual_category_id])


class AIResponse(Base):
    __tablename__ = "ai_responses"

    id: Mapped[int] = mapped_column(primary_key=True)
    request_id: Mapped[int | None] = mapped_column(ForeignKey("administrative_requests.id"))
    provider: Mapped[str] = mapped_column(String(30), nullable=False)
    model_name: Mapped[str] = mapped_column(String(120), nullable=False)
    task: Mapped[str] = mapped_column(String(80), nullable=False)
    input_text: Mapped[str] = mapped_column(Text, nullable=False)
    response_text: Mapped[str] = mapped_column(Text, nullable=False)
    citations: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    request: Mapped[AdministrativeRequest | None] = relationship(back_populates="ai_responses")


class HistoryEvent(Base):
    __tablename__ = "history_events"

    id: Mapped[int] = mapped_column(primary_key=True)
    entity_type: Mapped[str] = mapped_column(String(60), nullable=False)
    entity_id: Mapped[int] = mapped_column(Integer, nullable=False)
    action: Mapped[str] = mapped_column(String(80), nullable=False)
    details: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
