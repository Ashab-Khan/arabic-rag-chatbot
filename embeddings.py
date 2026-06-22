from sentence_transformers import SentenceTransformer
import chromadb
from llm_handler import translate_to_arabic

print("Loading Arabic embedding model... (this happens once)")
embedding_model = SentenceTransformer("Omartificial-Intelligence-Space/Arabic-Triplet-Matryoshka-V2")
print("Embedding model loaded successfully")


def create_embeddings(text_chunks):
    """
    Takes a list of text chunks (strings) and converts each
    one into a vector using our Arabic embedding model.

    Input:  ["chunk 1 text", "chunk 2 text", "chunk 3 text"]
    Output: [[0.12, -0.45, ...], [0.33, 0.21, ...], ...]
            (each chunk becomes a list of 768 numbers)
    """
    embeddings = embedding_model.encode(text_chunks)
    return embeddings.tolist()


def create_single_embedding(text):
    """
    Same as above but for a single piece of text.
    We use this specifically for converting the USER'S
    QUESTION into a vector, separate from the bulk
    document chunks.
    """
    embedding = embedding_model.encode([text])
    return embedding.tolist()[0]


def setup_vector_store(chunks, embeddings, collection_name="vision2030"):
    """
    Creates a ChromaDB collection and stores our chunks
    along with their embeddings.

    A 'collection' in ChromaDB is like a table in a normal
    database - it holds related vectors together.
    """
    client = chromadb.PersistentClient(path="./chroma_db")

    # Delete existing collection if it exists, so we always
    # start fresh and avoid "already exists" warnings when
    # re-running during development or re-uploading a document
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    collection = client.get_or_create_collection(name=collection_name)

    ids = [str(i) for i in range(len(chunks))]

    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=ids
    )

    print(f"Stored {len(chunks)} chunks in vector store")
    return collection


def search_vector_store(question, collection_name="vision2030", top_k=3, language="arabic"):
    """
    Takes a user's question, converts it to a vector, and finds
    the most similar chunks in the vector store.

    If language is "english", we first translate the question
    into Arabic using Groq, BEFORE creating the embedding. This
    ensures we are searching using Arabic text, matching our
    all-Arabic vector store, which gives far more reliable
    retrieval than searching cross-lingually (verified through
    testing - see README for details on this fix).
    """
    if language == "english":
        print(f"Original English question: {question}")
        question = translate_to_arabic(question)
        print(f"Translated to Arabic for search: {question}")

    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_collection(name=collection_name)

    question_embedding = create_single_embedding(question)

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k
    )

    matched_chunks = results["documents"][0]
    return matched_chunks