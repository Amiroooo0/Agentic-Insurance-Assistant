import json
import os
import re
import torch
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

INPUT_FILE = "bimeh_mag_articles_full.json" if os.path.exists("bimeh_mag_articles_full.json") else "bimeh_mag_articles.json"
COLLECTION_NAME = "bimeh_mag_temporal"
EMBED_MODEL = os.environ.get("EMBED_MODEL", "intfloat/multilingual-e5-base")
QDRANT_URL = os.environ.get("QDRANT_URL")

DIGIT_MAP = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩يك", "01234567890123456789یک")

def norm(s: str) -> str:
    return (s or "").translate(DIGIT_MAP)

