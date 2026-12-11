# AI Document Intelligence and RAG System

A document question-answering application that lets a user upload a document, retrieve relevant passages, and ask questions grounded in that document. The project includes a FastAPI backend and a browser-based chat interface.

## Features

- Upload and index one document at a time through the web interface.
- Read PDF, Word, PowerPoint, Excel, CSV, HTML, text, and common source/configuration files; accept image uploads for vision-based questions.
- Extract text from scanned PDF pages with a Groq vision model when the page has little or no embedded text.
- Split extracted text into chunks, embed them with a Hugging Face sentence-transformer, and retrieve relevant chunks for each question.
- Generate answers with Groq models using retrieved document context; decline to answer when the information is not found.
- Use an in-memory ChromaDB collection for each indexing session. The active index is not persistent across server restarts.
- Provide a responsive frontend with upload status, chat history, and light/dark theme controls.

The backend also contains audio/video transcription handlers. Those formats are not currently listed in the web interface's file picker.

## Technology stack

| Area | Current implementation |
| --- | --- |
| Language | Python |
| API server | FastAPI and Uvicorn |
| RAG orchestration | LangChain and LangGraph |
| Language and vision models | Groq API via `langchain-groq` |
| Embeddings | Hugging Face `all-MiniLM-L6-v2` |
| Vector store | ChromaDB, using an ephemeral in-memory client |
| Frontend | HTML, CSS, and vanilla JavaScript |
| SQL / MySQL | Not currently integrated |
| FAISS | Not currently integrated; ChromaDB is the current vector store |

SQL, MySQL, and FAISS are included here as potential target technologies, not as dependencies or active components in the current source code.

## Architecture

1. The browser serves the HTML, CSS, and JavaScript frontend from FastAPI.
2. The frontend submits a document to `POST /upload`.
3. The backend extracts text, splits it into chunks, creates embeddings, and builds an in-memory ChromaDB collection. Uploading another document replaces the active knowledge base.
4. For a question, `POST /chat` retrieves up to five relevant chunks and sends the question with that context to the configured Groq model.
5. For scanned PDF pages, the backend renders pages with little embedded text and requests transcription from the configured vision model.

The vector index is held in memory; uploading a document again or restarting the application does not preserve the previous index.

## Installation

From the project directory, create and activate a virtual environment in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell prevents environment activation, use the Python executable inside `.venv` directly or follow your organization's PowerShell policy.

## Configure the Groq API key securely

The application reads `GROQ_API_KEY` from the process environment or a local `.env` file.

1. Create or edit `.env` in the project root.
2. Add your key locally, replacing the placeholder below:

   ```dotenv
   GROQ_API_KEY=your_groq_api_key_here
   ```

3. Keep `.env` private. It is excluded by `.gitignore`; do not commit it, paste the key into source code, or include it in logs or screenshots.
4. For hosted deployments, configure `GROQ_API_KEY` using the host's secret/environment-variable settings rather than committing a `.env` file.

Check that Git ignores the local file with:

```powershell
git check-ignore .env
```

## Run the application

With the virtual environment active and the API key configured:

```powershell
python app.py
```

Open [http://127.0.0.1:8500](http://127.0.0.1:8500). The equivalent local Uvicorn command is:

```powershell
uvicorn app:app --host 127.0.0.1 --port 8500
```

The repository also includes a Dockerfile that listens on port `7860` by default:

```powershell
docker build -t ai-document-rag .
docker run --rm -p 7860:7860 --env-file .env ai-document-rag
```

## Deployment

The Dockerfile uses port `7860` by default, while the Procfile uses the hosting platform's `PORT` environment variable. Configure `GROQ_API_KEY` through the platform's secret settings. The repository also contains `vercel.json`; deployment compatibility and resource limits should be validated on the selected host.

## API endpoints

These are the application routes defined in `app.py`:

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Serve the frontend. Static assets such as `/style.css` and `/script.js` are served from the project directory. |
| `POST` | `/upload` | Accept a multipart form field named `file`; replace the active knowledge base and index the uploaded document. |
| `POST` | `/chat` | Accept a multipart form field named `message` and an optional file field named `image`; return a generated response. |
| `GET` | `/clear` | Clear the active knowledge base and locally stored upload files. |
| `GET` | `/health` | Return service status and whether a Groq key was detected. |

## Project structure

```text
.
├── app.py                # FastAPI app, API routes, and static-file serving
├── rag_engine.py         # Document loading, embeddings, retrieval, and generation
├── index.html            # Chat interface markup
├── style.css             # Frontend styles
├── script.js             # Upload and chat interactions
├── requirements.txt      # Python dependencies
├── Dockerfile            # Container build and startup configuration
├── Procfile              # Platform startup command
├── vercel.json           # Vercel routing/build configuration
├── .gitignore            # Local secrets, uploads, and generated-file exclusions
├── .env                  # Local-only API key configuration (create locally; do not commit)
├── .vscode/
│   └── settings.json     # Workspace editor settings
└── uploads/              # Local uploaded files (ignored by Git)
```

## Future improvements

- Add a MySQL schema and SQL-backed document metadata, users, and chat history.
- Evaluate FAISS as an alternative vector index and compare it with the current ChromaDB setup.
- Persist and manage multiple document collections instead of replacing the active index on each upload.
- Add authentication, upload size/type validation, and clearer request limits.
- Expose audio/video upload in the frontend and add automated API and RAG evaluation tests.
- Improve deployment guidance and monitoring for hosted environments.
