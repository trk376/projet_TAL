from pathlib import Path

from dotenv import load_dotenv


def load_environment() -> None:
    load_dotenv(dotenv_path=Path(__file__).resolve().with_name(".env"), override=False)
