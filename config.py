import os
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL: str = os.environ["DATABASE_URL"]
OPENAI_API_KEY: str = os.environ["OPENAI_API_KEY"]
DEFAULT_OWNER_ID: int = int(os.environ.get("DEFAULT_OWNER_ID", "1"))
