# AskMyDocs – Product Requirements

## 1. Overview
AskMyDocs is a local assistant that answers questions about the user's own documents, with citations to the passages it used.

## 2. Problem
Information people need is spread across long PDFs, Word files, spreadsheets and notes. Finding one fact means searching and reading many pages, and general chatbots either can't see these files or answer from outside knowledge without saying where an answer came from.

## 3. Goal
Let a user upload any common document and get clear, grounded answers in a chat, without their files leaving their computer.

## 4. Users
- Individuals working with personal paperwork (contracts, manuals, statements)
- Professionals searching reports, policies and meeting notes
- Students and researchers working through papers and course material

## 5. Primary use cases
- "What does this contract say about cancellation?"
- "Summarise chapter 3 of this report."
- "Which items in the budget went over plan?"
- Follow-up questions that build on the previous answer

## 6. In scope
- Uploading, listing, downloading and deleting documents
- PDF, Word, Excel, CSV, HTML, Markdown and plain text files
- Chat with conversation history and streaming answers
- Citations showing file, location and passage
- Limiting a question to selected documents

## 7. Out of scope (for now)
- OCR for scanned PDFs and images
- Legacy formats such as .doc and .ppt
- User accounts and sharing between users
- Cloud hosting

## 8. Functional requirements
- Upload one or more files at once; replace a document when a file with the same name is uploaded again
- Answer only from the uploaded documents, and say so when they don't contain the answer
- Cite sources as numbered references with file name, page or section, and excerpt
- Keep conversation history for follow-up questions within a chat
- Capture feedback on answers (planned)

## 9. Non-functional requirements
- Local-only processing of documents, questions and answers
- Answers start streaming within a few seconds on a typical laptop
- Readable errors when Ollama is not running or a model is missing
- Automated tests that run without Ollama or network access

## 10. Success metrics
- Share of answers that are fully supported by their citations
- Share of questions answered when the documents contain the answer
- Time to first token and total answer time
- User feedback score (once feedback is added)

## 11. Risks
- Hallucinated or over-confident answers
- Poor text extraction from complex layouts
- Users trusting answers without checking sources
- Small local models struggling with long or complex questions

## 12. Open questions
- Which OCR engine, if any, to add for scanned documents?
- Should answers support a "compare these two documents" mode?
