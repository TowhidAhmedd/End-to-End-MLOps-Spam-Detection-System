"""
Download the SMS Spam Collection dataset from UCI ML Repository.
Run: python src/download_data.py
"""
import os
import urllib.request
import zipfile
import shutil
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

DATA_DIR = "data"
URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
ZIP_PATH = os.path.join(DATA_DIR, "sms_spam.zip")
CSV_PATH = os.path.join(DATA_DIR, "spam.csv")


def download():
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(CSV_PATH):
        logger.info(f"Dataset already exists at {CSV_PATH}. Skipping download.")
        return

    logger.info(f"Downloading dataset from {URL}...")
    urllib.request.urlretrieve(URL, ZIP_PATH)
    logger.info("Download complete. Extracting...")

    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        z.extractall(DATA_DIR)

    # The file inside is 'SMSSpamCollection' (tab-separated, no header)
    raw_path = os.path.join(DATA_DIR, "SMSSpamCollection")
    if os.path.exists(raw_path):
        import pandas as pd
        df = pd.read_csv(raw_path, sep="\t", header=None, names=["v1", "v2"])
        df.to_csv(CSV_PATH, index=False)
        os.remove(raw_path)
        logger.info(f"Saved {len(df)} rows to {CSV_PATH}")
    else:
        raise FileNotFoundError("Extraction failed: SMSSpamCollection not found.")

    os.remove(ZIP_PATH)
    logger.info("Done.")


if __name__ == "__main__":
    download()