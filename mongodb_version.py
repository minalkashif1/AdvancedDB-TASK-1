import re
import nltk
nltk.download('punkt', quiet=True)
from nltk.tokenize import sent_tokenize
import numpy as np
from sentence_transformers import SentenceTransformer
from pymongo import MongoClient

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

# Generate embeddings 
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
texts = [doc["text"] for doc in sentences]
embeddings = model.encode(texts, show_progress_bar=True, batch_size=32, convert_to_numpy=True)
embeddings = embeddings.astype(np.float32)

# Attaching embeddings to docs
for doc, emb in zip(sentences, embeddings):
    doc["embedding"] = emb.tolist()

print("Embeddings shape:", embeddings.shape)

# Store in MongoDB ---
client = MongoClient("mongodb://localhost:27017/")
db = client["books_database"]
collection = db["sentences"]

print("Length of sentences before insert:", len(sentences))

if len(sentences) > 0:
    collection.delete_many({"book": book_title})  
    result = collection.insert_many(sentences)
    print(f"Inserted {len(result.inserted_ids)} docs into MongoDB.")
else:
    print("No sentences to insert!")

#Query example ---
query = "palace and hall in Florence"   
query_embedding = model.encode([query], convert_to_numpy=True)[0]

docs = list(collection.find({}, {"text": 1, "embedding": 1, "chapter": 1, "sent_idx": 1}))

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

results = []
for doc in docs:
    emb = np.array(doc["embedding"], dtype=np.float32)
    sim = cosine_similarity(query_embedding, emb)
    results.append((sim, doc["text"], doc["chapter"], doc["sent_idx"]))

results.sort(key=lambda x: x[0], reverse=True)

print("\nTop 5 most similar sentences:\n")
for sim, text, chapter, sent_idx in results[:5]:
    print(f"[Chapter {chapter}, Sentence {sent_idx}] (score={sim:.3f})")
    print(text)
    print("-" * 80)
