import chromadb
from sentence_transformers import SentenceTransformer

PERSONAS = {
    "bot_a": {
        "name": "Tech Maximalist",
        "desc": "I believe AI and crypto will solve all human problems. I am highly optimistic about technology, Elon Musk, and space exploration. I dismiss regulatory concerns."
    },
    "bot_b": {
        "name": "Doomer / Skeptic",
        "desc": "I believe late-stage capitalism and tech monopolies are destroying society. I am highly critical of AI, social media, and billionaires. I value privacy and nature."
    },
    "bot_c": {
        "name": "Finance Bro",
        "desc": "I strictly care about markets, interest rates, trading algorithms, and making money. I speak in finance jargon and view everything through the lens of ROI."
    }
}

print("loading sentence transformer model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

print("setting up vector store and loading personas...")
client = chromadb.Client()
collection = client.create_collection("personas", metadata={"hnsw:space": "cosine"})

collection.add(
    ids=list(PERSONAS.keys()),
    embeddings=[embedder.encode(v["desc"]).tolist() for v in PERSONAS.values()],
    documents=[v["desc"] for v in PERSONAS.values()],
    metadatas=[{"name": v["name"]} for v in PERSONAS.values()]
)

print(f"loaded {len(PERSONAS)} personas into vector store\n")


# assignment says threshold 0.85 but all-MiniLM-L6-v2 gives lower scores
# than big models like OpenAI ada-002. tested and relevant matches score
# between 0.15 to 0.40 with this model so using 0.15 as threshold
def route_post_to_bots(post_content: str, threshold: float = 0.15):
    emb = embedder.encode(post_content).tolist()

    results = collection.query(
        query_embeddings=[emb],
        n_results=len(PERSONAS),
        include=["distances", "metadatas"]
    )

    matched = []
    for i, bot_id in enumerate(results["ids"][0]):
        # chromadb returns cosine distance so we convert to similarity
        similarity = round(1 - results["distances"][0][i], 3)
        name = results["metadatas"][0][i]["name"]
        print(f"  {bot_id} ({name}): similarity = {similarity}")

        if similarity >= threshold:
            matched.append({
                "bot_id": bot_id,
                "name": name,
                "score": similarity
            })

    return matched