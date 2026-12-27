
import os
import time
import logging

from functools import lru_cache
from uuid import uuid4
from datetime import datetime, timezone

from pinecone import Pinecone, ServerlessSpec
from pinecone.exceptions import PineconeApiException

from langchain_ollama import OllamaEmbeddings


# Nomic embedding dimension
EMBEDDING_DIMENSION = 768


def initialize_index(pc, timeout=180):

    name = os.getenv(
        "PINECONE_INDEX_NAME",
        "travel-support-memory-nomic"
    )

    if name not in pc.list_indexes().names():

        try:
            pc.create_index(
                name=name,
                dimension=EMBEDDING_DIMENSION,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud=os.getenv("PINECONE_CLOUD", "aws"),
                    region=os.getenv("PINECONE_REGION", "us-east-1")
                ),
                timeout=timeout
            )

        except PineconeApiException as exc:
            if exc.status != 409:
                raise

    deadline = time.monotonic() + timeout

    while True:

        info = pc.describe_index(name)

        if (
            info.dimension != EMBEDDING_DIMENSION
            or info.metric != "cosine"
            or info.vector_type != "dense"
        ):
            raise RuntimeError(
                f"Index {name} must be dense, "
                f"{EMBEDDING_DIMENSION}-dimensional and cosine. "
                "Choose another PINECONE_INDEX_NAME."
            )

        if info.status["ready"]:

            logging.info("Pinecone index %s is ready", name)

            return pc.Index(host=info.host)

        if time.monotonic() >= deadline:

            raise TimeoutError(
                f"Pinecone index {name} is not ready yet."
            )

        time.sleep(2)


@lru_cache(maxsize=1)
def clients():

    pc = Pinecone(
        api_key=os.environ["PINECONE_API_KEY"]
    )

    embed = OllamaEmbeddings(
        model=os.getenv(
            "OLLAMA_EMBEDDING_MODEL",
            "nomic-embed-text"
        ),
        base_url=os.getenv(
            "OLLAMA_BASE_URL",
            "http://localhost:11434"
        )
    )

    return initialize_index(pc), embed


def recall(session, question):

    index, embed = clients()

    matches = index.query(
        namespace=session,
        vector=embed.embed_query(question),
        top_k=4,
        include_metadata=True
    ).matches

    return "\n".join(
        m.metadata.get("text", "")
        for m in matches
        if m.metadata
    )


def remember(session, question, answer):

    index, embed = clients()

    text = f"User: {question}\nAssistant: {answer}"[:6000]

    index.upsert(
        namespace=session,
        vectors=[
            {
                "id": str(uuid4()),
                "values": embed.embed_query(text),
                "metadata": {
                    "text": text,
                    "created_at": datetime.now(
                        timezone.utc
                    ).isoformat()
                }
            }
        ]
    )
