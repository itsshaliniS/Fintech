from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, JSON, String

from src.database.connection import Base


def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Customer(Base):
    __tablename__ = "customers"

    id = Column(Integer, primary_key=True, index=True)
    external_id = Column(String, unique=True, nullable=True)
    customer_type = Column(String, nullable=False)
    created_at = Column(DateTime, default=utcnow)


class Transaction(Base):
    __tablename__ = "transactions"

    id = Column(Integer, primary_key=True, index=True)
    customer_id = Column(Integer, ForeignKey("customers.id"), nullable=True)
    transaction_data = Column(JSON, nullable=False)
    created_at = Column(DateTime, default=utcnow)


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    customer_id = Column(Integer, ForeignKey("customers.id"), nullable=True)
    transaction_id = Column(Integer, ForeignKey("transactions.id"), nullable=True)
    model_type = Column(String, nullable=False)
    probability = Column(Float, nullable=False)
    threshold = Column(Float, nullable=False)
    prediction = Column(Integer, nullable=False)
    classification = Column(String, nullable=False)
    created_at = Column(DateTime, default=utcnow)


class RiskReport(Base):
    __tablename__ = "risk_reports"

    id = Column(Integer, primary_key=True, index=True)
    customer_id = Column(Integer, ForeignKey("customers.id"), nullable=True)
    fraud_assessment = Column(JSON, nullable=True)
    credit_risk_assessment = Column(JSON, nullable=True)
    churn_assessment = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=utcnow)


class SinglePredictionRecord(Base):
    __tablename__ = "single_predictions"

    id = Column(Integer, primary_key=True, index=True)
    model_type = Column(String, nullable=False)
    result = Column(JSON, nullable=False)
    created_at = Column(DateTime, default=utcnow)


class ModelMetadata(Base):
    __tablename__ = "model_metadata"

    id = Column(Integer, primary_key=True, index=True)
    model_type = Column(String, nullable=False)
    model_name = Column(String, nullable=False)
    model_version = Column(String, nullable=True)
    threshold = Column(Float, nullable=False)
    created_at = Column(DateTime, default=utcnow)
