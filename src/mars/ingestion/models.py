import enum
import uuid
from datetime import datetime
from typing import Any, List, Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    CHAR,
    Computed,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR, UUID
from sqlalchemy.ext.asyncio import AsyncAttrs
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class ModalityType(str, enum.Enum):
    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"


class IngestionStatus(str, enum.Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class Base(AsyncAttrs, DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    file_name: Mapped[str] = mapped_column(Text, nullable=False)
    storage_uri: Mapped[str] = mapped_column(Text, nullable=False)
    file_hash: Mapped[str] = mapped_column(CHAR(64), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(100), nullable=False)
    page_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    status: Mapped[IngestionStatus] = mapped_column(
        Enum(IngestionStatus, name="ingestion_status", values_callable=lambda x: [e.value for e in x]),
        nullable=False,
        default=IngestionStatus.PENDING,
    )
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, server_default="{}"
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    # Relationships
    parents: Mapped[List["ParentNode"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )

    __table_args__ = (
        UniqueConstraint("tenant_id", "file_hash", name="uq_documents_tenant_file_hash"),
    )


class ParentNode(Base):
    __tablename__ = "parent_nodes"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    modality: Mapped[ModalityType] = mapped_column(
        Enum(ModalityType, name="modality_type", values_callable=lambda x: [e.value for e in x]),
        nullable=False,
    )

    # Structural & Layout Anchoring
    sequence_order: Mapped[int] = mapped_column(Integer, nullable=False)
    page_start: Mapped[int] = mapped_column(Integer, nullable=False)
    page_end: Mapped[int] = mapped_column(Integer, nullable=False)
    section_path: Mapped[Optional[List[str]]] = mapped_column(ARRAY(Text), nullable=True)
    bbox: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONB, nullable=True)

    # Generation Content
    content: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    asset_uri: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    asset_phash: Mapped[Optional[str]] = mapped_column(CHAR(16), nullable=True)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)

    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, server_default="{}"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # Relationships
    document: Mapped["Document"] = relationship(back_populates="parents")
    children: Mapped[List["ChildChunk"]] = relationship(
        back_populates="parent", cascade="all, delete-orphan", passive_deletes=True
    )

    __table_args__ = (
        Index("idx_parent_nodes_doc_order", "document_id", "sequence_order"),
        Index(
            "idx_parent_nodes_phash",
            "tenant_id",
            "asset_phash",
            postgresql_where=(asset_phash.is_not(None)),
        ),
    )


class ChildChunk(Base):
    __tablename__ = "child_chunks"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    parent_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("parent_nodes.id", ondelete="CASCADE"), nullable=False
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    modality: Mapped[ModalityType] = mapped_column(
        Enum(ModalityType, name="modality_type", values_callable=lambda x: [e.value for e in x]),
        nullable=False,
    )

    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    search_text: Mapped[str] = mapped_column(Text, nullable=False)

    # Dense Vector (adjust dim: 1536 for OpenAI, 1024 for BGE/Cohere, 768 for Nomic)
    embedding: Mapped[List[float]] = mapped_column(Vector(768), nullable=False)

    # PostgreSQL Generated Column for Full-Text Search (BM25 / TS_RANK)
    fts: Mapped[Any] = mapped_column(
        TSVECTOR,
        Computed("to_tsvector('english', search_text)", persisted=True),
        nullable=False,
    )

    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, server_default="{}"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # Relationships
    parent: Mapped["ParentNode"] = relationship(back_populates="children")

    __table_args__ = (
        Index("idx_child_chunks_parent_id", "parent_id"),
        Index("idx_child_chunks_tenant_modality", "tenant_id", "modality"),
        Index("idx_child_chunks_fts", "fts", postgresql_using="gin"),
        Index(
            "idx_child_chunks_metadata",
            "metadata",
            postgresql_using="gin",
            postgresql_ops={"metadata": "jsonb_path_ops"},
        ),
        Index(
            "idx_child_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )