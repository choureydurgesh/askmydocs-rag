# ADR 0001: Use RAG instead of fine-tuning

# Status
Accepted

# Context
AskMyDocs must answer questions about documents that the user adds and changes at any time, and it must show where each answer came from.

# Decision
Use retrieval-augmented generation (RAG): index document chunks in a vector database, retrieve the most relevant ones for each question, and have the model answer only from them. Do not fine-tune a model on the documents.

# Consequences
- New or changed documents are usable as soon as they are indexed, with no training step
- Answers can cite the exact passages they used
- Works with small local models
- Answer quality depends on text extraction, chunking and retrieval, so those need care and tests
