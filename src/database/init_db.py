from src.database import models  # noqa: F401
from src.database.connection import Base, get_engine


def create_tables():
    Base.metadata.create_all(bind=get_engine())
    print("Database tables created:")
    for table_name in Base.metadata.tables:
        print("-", table_name)


if __name__ == "__main__":
    create_tables()
