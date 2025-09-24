#  Legal Document Analyzer RAG System

A professional, modular Retrieval-Augmented Generation (RAG) system for legal document analysis, powered by Google Gemini and Streamlit.

---

##  Features

- **Document Upload & Processing**: Upload PDF/DOCX files, automatic chunking, and embedding.
- **Vector Storage**: Hybrid search using ChromaDB and FAISS for fast, accurate retrieval.
- **Legal Analysis**: Clause extraction, risk assessment, compliance checking, and contract comparison.
- **RAG Engine**: Google Gemini LLM integration for intelligent, context-aware responses.
- **Professional UI**: Modern Streamlit dashboard with custom CSS, analytics, and interactive tools.
- **Persistent Storage**: Uploaded documents and embeddings are saved for future sessions.
- **Advanced Querying**: Legal-specific query classification and analysis.

---

##  Project Structure

```
├── streamlit_app.py           # Main Streamlit UI
├── requirements.txt           # Python dependencies
├── .env                       # Environment variables (API keys, config)
├── README.md                  # Project documentation
├── src/
│   ├── document_processor.py  # PDF/DOCX chunking & preprocessing
│   ├── vector_store.py        # ChromaDB/FAISS vector storage
│   ├── legal_analyzer.py      # Clause extraction, risk, compliance
│   ├── rag_engine.py          # RAG pipeline & Gemini integration
├── utils/
│   ├── config.py              # Config loader
│   ├── legal_utils.py         # Legal helper functions
├── data/
│   ├── chroma_db/             # ChromaDB persistent storage
│   ├── faiss_index/           # FAISS index files
```

---

##  How It Works

1. **Upload Documents**: Drag-and-drop PDFs/DOCX via the Streamlit UI.
2. **Chunking & Embedding**: Documents are split into chunks and embedded for semantic search.
3. **Vector Storage**: Chunks are stored in ChromaDB/FAISS for fast retrieval.
4. **Legal Analysis**: The system extracts clauses, assesses risks, checks compliance, and compares contracts.
5. **RAG Engine**: Queries are processed using Google Gemini, combining retrieved context and LLM reasoning.
6. **Interactive Dashboard**: Analyze, search, and visualize your legal documents with a modern UI.

---

##  Setup & Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/legal-document-analyzer.git
   cd legal-document-analyzer
   ```
2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure environment variables**
   - Copy `.env.example` to `.env` and add your Google Gemini API key and other settings.
4. **Run the app**
   ```bash
   streamlit run streamlit_app.py
   ```
   - The app will be available at `http://localhost:8501`

---

##  Environment Variables

Create a `.env` file with:
```
GOOGLE_API_KEY=your-google-gemini-api-key
CHROMA_DB_PATH=./data/chroma_db/
FAISS_INDEX_PATH=./data/faiss_index/
EMBEDDING_MODEL=your-embedding-model
```

---

##  Usage

- **Upload**: Add legal documents via the UI.
- **Analyze**: Extract clauses, assess risks, check compliance, and compare contracts.
- **Query**: Ask legal questions and get context-aware answers from Gemini.
- **Visualize**: View analytics, charts, and document details.

---

##  Extensibility

- Modular codebase for easy extension (add new analyzers, storage backends, UI features).
- Supports additional LLMs and embedding models.

---

##  Security & Privacy

- Documents are processed locally and stored securely.
- API keys and sensitive config are kept in `.env` (never commit this file).

---

##  Contributing

Pull requests and issues are welcome! Please open an issue for feature requests or bug reports.

---

##  License

MIT License. See [LICENSE](LICENSE) for details.

---

##  Acknowledgements

- [Streamlit](https://streamlit.io/)
- [Google Gemini](https://ai.google.dev/)
- [ChromaDB](https://www.trychroma.com/)
- [FAISS](https://github.com/facebookresearch/faiss)

---

##  Contact

For questions or support, open an issue or contact [nishitbohra@gmail.com].
