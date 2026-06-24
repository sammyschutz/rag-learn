# Retrieval-Augmented Generation (RAG)

RAG is a technique for giving a large language model access to information it was
not trained on. Instead of relying only on what the model memorized during
training, you retrieve relevant passages from your own documents at query time
and place them into the prompt. The model then answers from that supplied
context. This reduces hallucination and lets the model cite specific sources.

## The four stages

A RAG system has four stages. The first runs once, when you ingest your data;
the other three run every time a user asks a question.

Indexing happens up front. You load your documents, split them into smaller
chunks, convert each chunk into an embedding vector, and store those vectors in a
database. This is the slow, one-time step.

Retrieval happens per query. You embed the user's question with the same model
used for the chunks, then search the vector database for the chunks whose vectors
are closest to the question's vector. Closeness is usually measured with cosine
similarity.

Augmentation is where "retrieval-augmented" gets its name. You take the retrieved
chunks and insert them into the prompt, typically with an instruction telling the
model to answer using only the provided context.

Generation is the final step. The language model reads the augmented prompt and
produces an answer grounded in the retrieved chunks.

## Chunking

Chunking is the single biggest lever on RAG quality. If chunks are too large,
retrieval pulls in irrelevant text that dilutes the context and wastes tokens. If
chunks are too small, a single chunk may not contain enough information to answer
the question. Overlapping adjacent chunks slightly helps avoid losing meaning at
the boundaries where you split the text. Good chunking respects natural
boundaries like paragraphs or sections rather than cutting in the middle of a
sentence.

## Embeddings

An embedding is a list of numbers that represents the meaning of a piece of text.
Texts with similar meaning have embeddings that point in similar directions.
Retrieval works by comparing the embedding of the question to the embeddings of
the stored chunks. The same embedding model must be used for both indexing and
querying, otherwise the vectors are not comparable.

## Improving retrieval

Dense vector search based on embeddings is a strong baseline but it can miss exact
keyword matches. Hybrid search combines dense vector search with a keyword method
such as BM25 to get the best of both. A reranker is a second model that re-scores
the top retrieved chunks for relevance before they reach the language model, which
often improves answer quality further. Evaluation matters too: to improve a RAG
system you should measure whether the correct chunk was retrieved and whether the
final answer actually used it.
