from src.core.config import Settings


def test_settings_defaults() -> None:
    settings = Settings()
    assert settings.chunk_size > 0
    assert settings.chunk_overlap >= 0
    assert settings.database_url.startswith("postgresql+psycopg://")
