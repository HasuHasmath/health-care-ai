# 🏥 HealthCare AI – Agentic RAG Assistant

An AI-powered healthcare information assistant that combines Retrieval-Augmented Generation (RAG), intelligent query routing, and web search to provide context-aware responses from local medical documents and online sources.

Built using Python, LangGraph, LangChain, Groq, ChromaDB, Hugging Face, Tavily, and Streamlit.

## 🚀 Features

- **Retrieval-Augmented Generation (RAG)** – Retrieves relevant information from local medical PDF documents.
- **Intelligent Query Routing** – Routes user queries between the local knowledge base and web search.
- **Web Search Integration** – Uses Tavily to retrieve online information.
- **Vector Database** – Stores and retrieves document embeddings using ChromaDB.
- **Semantic Search** – Uses Hugging Face sentence-transformer embeddings.
- **Source Attribution** – Displays information sources alongside generated responses.
- **Interactive Chat Interface** – Provides a user-friendly Streamlit interface.
- **PDF Ingestion** – Supports ingestion and re-ingestion of medical documents.
- **CPU-Optimized Execution** – Supports systems without dedicated NVIDIA GPUs.
- **Context Management** – Limits retrieved context to reduce oversized API requests.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangGraph | Agent workflow orchestration |
| LangChain | LLM and retrieval integration |
| Groq | LLM inference |
| Tavily | Web search |
| ChromaDB | Vector database |
| Hugging Face | Text embeddings |
| Sentence Transformers | Semantic text representation |
| PyTorch CPU | Local embedding computation |
| PyPDF | PDF document processing |
| Streamlit | Interactive user interface |
| uv | Dependency and environment management |

## 🧠 System Architecture

The application uses a LangGraph-based workflow to route questions to the appropriate information source, retrieve relevant context, and generate responses using an LLM.

```mermaid
flowchart TD
    A[User Question] --> B[Streamlit Interface]
    B --> C[LangGraph Query Router]
    C -->|Knowledge Base| D[ChromaDB Retriever]
    C -->|Online Information| E[Tavily Web Search]
    D --> F[Context Preparation]
    E --> F
    F --> G[Groq LLM]
    G --> H[Response and Sources]
    H --> B
```

## 📂 Project Structure

```text
health-care-ai/
├── colab-notebooks/
├── src/
│   ├── knowledge-base/
│   ├── main.py
│   ├── hello.py
│   ├── pyproject.toml
│   ├── uv.lock
│   └── .python-version
├── studio/
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/HasuHasmath/health-care-ai.git
cd health-care-ai/src
```

### 2. Install dependencies

Make sure Python and uv are installed.

```bash
uv sync
```

### 3. Configure environment variables

Create a `.env` file inside the `src` directory.

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
```

### 4. Add medical documents

Place your PDF documents inside:

```text
src/knowledge-base/
```

### 5. Run the application

```bash
uv run streamlit run main.py
```

Open the application at:

http://localhost:8501

### 6. Initialize the knowledge base

Click **Ingest/Re-ingest PDFs** in the application sidebar to create the vector database.

## 💬 Example Questions

- What is malaria?
- What are the symptoms of malaria?
- How can malaria be prevented?
- What is the latest WHO report on malaria?

## 📸 Application Screenshots

### Healthcare AI Chat Interface

![Chat Interface](screenshots/chat-interface.png)

### Knowledge Base Retrieval

![Knowledge Base](screenshots/knowledge-base.png)

### Web Search Integration

![Web Search](screenshots/web-search.png)

## 🔧 My Enhancements

- Configured CPU-only PyTorch for machines without dedicated NVIDIA GPUs.
- Optimized local embedding execution.
- Improved web search context handling.
- Implemented context-size restrictions to reduce request-size errors.
- Addressed deprecated vector database persistence methods.
- Configured reproducible dependency management using uv.
- Tested and debugged the application in an Ubuntu development environment.

## 🔮 Future Enhancements

- Conversational memory and persistent chat history.
- Document relevance grading and reranking.
- Improved source verification and freshness checking.
- Hallucination detection and response evaluation.
- Medical safety guardrails.
- FastAPI backend integration.
- Docker containerization.
- Cloud deployment.

## ⚠️ Disclaimer

This application is intended for educational and informational purposes only. It does not provide professional medical advice, diagnosis, or treatment. Generated responses may contain inaccuracies or outdated information.

## 🙏 Acknowledgements

This project is adapted from the LangGraph Beginners tutorial repository by Akash Balakrishnan.

Original repository:
https://github.com/akash-balakrishnan-22/langgraph-beginners

Customized and enhanced by Hasmath Ismail.

Original licensing and attribution requirements apply.

## 👨‍💻 Developer

**Hasmath Ismail**

GitHub: https://github.com/HasuHasmath

Interests: Agentic AI, Generative AI, RAG Systems, and Full-Stack Software Engineering.
