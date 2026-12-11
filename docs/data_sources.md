# Data Sources – AskMyDocs

AskMyDocs answers from the documents you upload in the chat page, through `POST /api/documents`, or with `scripts/ingest.py <folder>`.

## Sample documents

`data/samples/` holds the Dutch income tax notes from the original BelastingBuddy prototype. Load them with `python scripts/ingest.py` to try the app:

1. **`m_form.txt`**: when and why to file the M-form (migration year).
2. **`resident_checklist.txt`**: documents to gather before filing as a resident.
3. **`tax_deadlines.txt`**: filing deadlines, extensions and the online portal.

## Supported formats

| Format | Loader | Location shown in citations |
| --- | --- | --- |
| `.pdf` | `pypdf`, text layer only | page |
| `.docx` | `python-docx`, paragraphs and tables | nearest heading |
| `.xlsx` | `openpyxl`, one `column: value` line per row | sheet and rows |
| `.csv` | Python `csv`, one `column: value` line per row | rows |
| `.html`, `.htm` | Python `html.parser`, visible text only | – |
| `.txt`, `.md`, `.markdown`, `.rst`, `.json` | plain text (UTF-8, UTF-16 with BOM, or Windows-1252) | – |

## Ingestion pipeline

`app/store.py` (`DocumentStore.add_document`) handles every upload:
1. Extract text sections with the loader for the file's extension (`app/loaders.py`).
2. Split each section into sentence-aware chunks (`app/chunking.py`, 900 characters with 150 overlap by default).
3. Embed the chunks with Ollama (`nomic-embed-text` by default).
4. Store chunks with metadata (document id, file name, location, chunk index, upload time) in the Chroma collection `documents-<embedding-model>`, and keep the original in `data/uploads/<doc_id>/`.
