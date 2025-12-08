import os
import logging
from dotenv import load_dotenv

# Load .env in development mode
load_dotenv()

# Configure Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Settings:
    """
    Global application settings.
    """
    def __init__(self):
        self.API_TITLE: str = "Portfolio Admin Agent"

        # --- REPO DETAILS ---
        self.REPO_NAME: str = "Amrutha0401/portfolio"  # GitHub repo

        # --- VERCEL CONFIGURATION ---
        self.VERCEL_PROJECT_NAME: str = "amrutha-p-portfolio"
        
        # Base project domain for production build
        self.VERCEL_PROD_URL: str = f"https://{self.VERCEL_PROJECT_NAME}.vercel.app"

        # Base part used to construct preview URLs
        # Example final preview URL:
        # https://amrutha-p-portfolio-git-test-branch-amrutha0401.vercel.app
        self.VERCEL_PREVIEW_BASE: str = f"https://{self.VERCEL_PROJECT_NAME}-git-"

        # For compatibility with your tool functions
        self.VERCEL_URL_BASE: str = self.VERCEL_PROJECT_NAME

        # --- SECRET KEYS ---
        self.GITHUB_TOKEN: str = os.getenv("GITHUB_TOKEN", "")
        self.GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
        self.ADMIN_SECRET: str = os.getenv("ADMIN_SECRET", "")

        # Logging validations
        if not self.GITHUB_TOKEN:
            logger.error("CRITICAL ERROR: GITHUB_TOKEN missing or empty! GitHub access will fail.")
        else:
            logger.info("SUCCESS: GITHUB_TOKEN loaded.")

        if not self.GROQ_API_KEY:
            logger.error("CRITICAL ERROR: GROQ_API_KEY missing or empty!")
        else:
            logger.info("SUCCESS: GROQ_API_KEY loaded.")

        if not self.ADMIN_SECRET:
            logger.warning("WARNING: ADMIN_SECRET is missing. Admin commands may fail.")

    def get_preview_url(self, branch: str, username: str = "amrutha0401"):
        """
        Build dynamic Vercel preview deployment URL.
        """
        return f"{self.VERCEL_PREVIEW_BASE}{branch}-{username}.vercel.app"


settings = Settings()

