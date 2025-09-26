import re
import nltk
nltk.download('punkt', quiet=True)
from nltk.tokenize import sent_tokenize

from sentence_transformers import SentenceTransformer
import numpy as np
from tqdm import tqdm

from qdrant_client import QdrantClient
from qdrant_client.http import models



book_title = "Florentine villas by Janet Ross"

with open("florentine.txt", "r", encoding="utf-8") as f:
    text = f.read()

matches = list(re.finditer(r'(?m)^CHAPTER\s+.*', text))
if not matches:
    matches = list(re.finditer(r'(?im)^\s*Chapter\s+.*', text))

chapters = []
if matches:
    starts = [m.start() for m in matches]
    starts.append(len(text))
    chapters = [text[starts[i]:starts[i+1]] for i in range(len(matches))]
    selected_chapters = chapters[:2]
    print("Extracted", len(selected_chapters), "chapters.")
else:
    paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 0]
    selected_chapters = paragraphs[:2]
    print("No chapters found, using first 2 paragraphs instead.")


# Split into sentences

sentences = []
for ch_idx, ch_text in enumerate(selected_chapters, start=1):
    sents = sent_tokenize(ch_text)
    for i, s in enumerate(sents):
        s = s.strip()
        if len(s) < 10:
            continue
        sentences.append({
            "book": book_title,
            "chapter": ch_idx,
            "sent_idx": i,
            "text": s
        })

print("Prepared", len(sentences), "sentences for embedding.")
for doc in sentences[:5]:
    print(doc['chapter'], doc['sent_idx'], doc['text'][:120])


# Step 3: Embeddings

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

texts = [doc["text"] for doc in sentences]

embeddings = model.encode(texts, show_progress_bar=True, batch_size=32, convert_to_numpy=True)
embeddings = embeddings.astype(np.float32)

# Attach embeddings
for doc, emb in zip(sentences, embeddings):
    doc["embedding"] = emb.tolist()

print("Embeddings shape:", embeddings.shape)


# Save to Qdrant

client = QdrantClient(host="localhost", port=6333)
collection_name = "sentences"

# Recreate collection 
client.recreate_collection(
    collection_name=collection_name,
    vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
)

# Insert
client.upsert(
    collection_name=collection_name,
    points=[
        models.PointStruct(
            id=i,
            vector=embeddings[i].tolist(),
            payload={
                "book": doc["book"],
                "chapter": doc["chapter"],
                "sent_idx": doc["sent_idx"],
                "text": doc["text"],
            },
        )
        for i, doc in enumerate(sentences)
    ],
)

print(f"Inserted {len(sentences)} docs into Qdrant.")


# Query

query = "palace and hall in Florence"
query_embedding = model.encode([query], convert_to_numpy=True)[0]

results = client.search(
    collection_name=collection_name,
    query_vector=query_embedding.tolist(),
    limit=5
)

print("\nTop 5 most similar sentences:\n")
for r in results:
    payload = r.payload
    print(f"[Chapter {payload['chapter']}, Sentence {payload['sent_idx']}] (score={r.score:.3f})")
    print(payload['text'])
    print("-" * 80)
