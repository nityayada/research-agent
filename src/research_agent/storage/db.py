from datetime import datetime

from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from research_agent.config.settings import settings

Base = declarative_base()


class RunModel(Base):
    __tablename__ = "runs"
    run_id = Column(String, primary_key=True)
    topic = Column(String, nullable=False)
    expanded_queries = Column(Text, default="[]")
    candidate_count = Column(Integer, default=0)
    deduplicated_count = Column(Integer, default=0)
    ranked_count = Column(Integer, default=0)
    selected_count = Column(Integer, default=0)
    processing_time_seconds = Column(Float, default=0.0)
    failed_papers = Column(Text, default="[]")
    llm_calls = Column(Integer, default=0)
    errors = Column(Text, default="[]")
    created_at = Column(DateTime, default=datetime.utcnow)


class PaperModel(Base):
    __tablename__ = "papers"
    id = Column(Integer, primary_key=True, autoincrement=True)
    paper_id = Column(String, unique=True, nullable=False, index=True)
    title = Column(Text, nullable=False)
    authors = Column(Text, default="[]")
    abstract = Column(Text, default="")
    published_date = Column(String, nullable=True)
    categories = Column(Text, default="[]")
    arxiv_url = Column(Text, nullable=True)
    pdf_url = Column(Text, nullable=True)
    bm25_score = Column(Float)
    semantic_score = Column(Float)
    combined_score = Column(Float)
    llm_relevance = Column(Float)
    llm_role = Column(String)
    llm_reason = Column(Text)
    fetched_at = Column(DateTime, default=datetime.utcnow)


class PaperInsightModel(Base):
    __tablename__ = "paper_insights"
    id = Column(Integer, primary_key=True, autoincrement=True)
    paper_id = Column(String, nullable=False, index=True)
    title = Column(Text, nullable=False)
    year = Column(Integer)
    problem = Column(Text, default="")
    research_question = Column(Text, default="")
    key_idea = Column(Text, default="")
    method = Column(Text, default="")
    architecture = Column(Text, default="")
    datasets = Column(Text, default="[]")
    baselines = Column(Text, default="[]")
    metrics = Column(Text, default="[]")
    results = Column(Text, default="[]")
    main_contribution = Column(Text, default="[]")
    limitations = Column(Text, default="[]")
    assumptions = Column(Text, default="[]")
    research_area = Column(Text, default="[]")
    related_concepts = Column(Text, default="[]")
    paper_role = Column(String)
    evidence = Column(Text, default="[]")


def get_engine():
    return create_engine(settings.DATABASE_URL, echo=False, future=True)


def get_session():
    engine = get_engine()
    SessionLocal = sessionmaker(bind=engine)
    return SessionLocal()


def init_db() -> None:
    engine = get_engine()
    Base.metadata.create_all(bind=engine)
