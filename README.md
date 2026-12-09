# 🏙️ Real Estate Research Assistant Using RAG

## 📌 Project Overview

The Real Estate Research Assistant is a Generative AI-powered application designed to simplify online research by extracting, processing, and retrieving relevant information from web articles.

The application uses Retrieval-Augmented Generation (RAG) to generate context-aware answers based on the content of user-provided URLs.

Built using LangChain, Llama 3.3, Groq, Hugging Face embeddings, ChromaDB, and Streamlit, the system combines semantic information retrieval with large language model capabilities.

Although the application focuses on real estate research, its underlying architecture can be adapted to other domains, including finance, education, technology, business, and general news research.

## 🎯 Problem Statement

Researching real estate markets, mortgage rates, property investments, and financial trends often requires reading multiple lengthy articles from different sources.

Manually extracting relevant information from these articles can be time-consuming and inefficient.

Traditional keyword-based search systems may also struggle to understand the semantic meaning behind user questions.

This project addresses these challenges by implementing a RAG-based research assistant that retrieves relevant information from processed articles and uses a large language model to generate context-aware responses with source references.

## 🎯 Project Objectives

- Automate information extraction from online articles.
- Process unstructured web content using LangChain.
- Convert textual information into numerical vector embeddings.
- Store and retrieve document embeddings using ChromaDB.
- Implement semantic search for relevant information retrieval.
- Integrate Llama 3.3 through the Groq API.
- Generate answers based on retrieved document context.
- Provide source references for generated answers.
- Build an interactive research interface using Streamlit.

## 🚀 Key Features

- Interactive Streamlit web application.
- Supports up to three article URLs at a time.
- Automated web content extraction.
- Recursive text splitting.
- Hugging Face sentence embeddings.
- Persistent ChromaDB vector storage.
- Semantic similarity-based document retrieval.
- Llama 3.3 integration through Groq.
- Retrieval-Augmented Generation pipeline.
- Natural language question answering.
- Source URL references.
- Document processing status updates.
- Support for research across multiple domains.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| LangChain | RAG pipeline orchestration |
| Llama 3.3 70B | Large language model |
| Groq | LLM inference API |
| Hugging Face | Text embedding generation |
| Sentence Transformers | Semantic text representation |
| ChromaDB | Vector storage and retrieval |
| Unstructured | Web document extraction |
| Python-dotenv | Environment variable management |
| UUID | Unique document chunk identification |
| Pathlib | Cross-platform file path management |

## 📂 Project Structure

```text
Real-Estate-Research-Assistant-RAG/
│
├── resources/
│   ├── image.png
│   └── vectorstore/
│       └── Generated ChromaDB files
│
├── main.py
├── rag.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

The `.env` and `.gitignore` files must be created during setup. The `vectorstore` directory is generated automatically when the application initializes ChromaDB.

### File Description

| File | Description |
|---|---|
| main.py | Streamlit interface, URL input, question input, and answer display |
| rag.py | Document processing, embeddings, vector storage, retrieval, and LLM integration |
| requirements.txt | Required Python dependencies |
| resources/image.png | Application screenshot |
| resources/vectorstore/ | Automatically generated persistent vector database |
| .env | Local API credential configuration |
| .gitignore | Prevents sensitive and generated files from being committed |

## 🧠 What is Retrieval-Augmented Generation?

Retrieval-Augmented Generation, commonly known as RAG, is an AI architecture that combines information retrieval with large language model-based text generation.

Instead of relying entirely on information learned during model training, a RAG system retrieves relevant information from an external knowledge source and provides that information to the language model as context.

This approach can improve the relevance and grounding of generated responses.

The application does not retrain or fine-tune the language model. It supplies relevant external information during inference.

### Traditional LLM Workflow

```text
User Question
      ↓
Large Language Model
      ↓
Generated Answer
```

### RAG-Based Workflow

```text
User Question
      ↓
Retrieve Relevant Documents
      ↓
Question + Retrieved Context
      ↓
Large Language Model
      ↓
Generated Answer + Sources
```

## 🏗️ System Architecture

The application consists of two primary pipelines: document ingestion and question answering.

### Document Ingestion Pipeline

```text
       User-Provided URLs
                │
                ▼
      UnstructuredURLLoader
                │
                ▼
       Extracted Documents
                │
                ▼
 RecursiveCharacterTextSplitter
                │
                ▼
          Text Chunks
                │
                ▼
    Hugging Face Embeddings
                │
                ▼
        Vector Embeddings
                │
                ▼
        ChromaDB Storage
```

### Question Answering Pipeline

```text
          User Question
                │
                ▼
        Question Embedding
                │
                ▼
       ChromaDB Retriever
                │
                ▼
      Relevant Text Chunks
                │
                ▼
 RetrievalQAWithSourcesChain
                │
                ▼
       Llama 3.3 via Groq
                │
                ▼
       Context-Aware Answer
                │
                ▼
         Source References
                │
                ▼
       Streamlit Interface
```

## 🔍 Detailed RAG Workflow

### 1. URL Input

The Streamlit sidebar provides three input fields where users can enter article URLs.

The application requires at least one non-empty URL before document processing begins.

Users initiate the ingestion pipeline by clicking the Process URLs button.

### 2. Component Initialization

The application initializes two primary components:

- Groq-hosted large language model.
- ChromaDB vector store with Hugging Face embeddings.

These components are initialized when required and reused within the running Python process.

### 3. Document Loading

LangChain's `UnstructuredURLLoader` is used to extract content from the supplied URLs.

```python
loader = UnstructuredURLLoader(urls=urls)
data = loader.load()
```

The loader converts extracted web content into LangChain Document objects containing textual information and associated metadata.

Source metadata is useful for providing references alongside generated answers.

### 4. Text Splitting

Large documents are divided into smaller chunks using `RecursiveCharacterTextSplitter`.

```python
text_splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", ".", " "],
    chunk_size=1000
)

docs = text_splitter.split_documents(data)
```

The splitter attempts to preserve natural text boundaries by prioritizing paragraphs, lines, sentences, and spaces.

The configured chunk size is 1,000 characters.

Text chunking allows the retrieval system to identify relevant portions of articles instead of processing entire documents for every question.

### 5. Embedding Generation

The application uses the following Hugging Face embedding model:

```text
sentence-transformers/all-MiniLM-L6-v2
```

This model converts text into 384-dimensional numerical vector representations.

Text with similar semantic meanings tends to have similar vector representations.

```python
ef = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={"trust_remote_code": True}
)
```

These embeddings enable semantic retrieval rather than relying solely on exact keyword matching.

### 6. Vector Database Storage

ChromaDB is used to store document embeddings and their associated content.

```python
vector_store = Chroma(
    collection_name="real_estate",
    embedding_function=ef,
    persist_directory=str(VECTORSTORE_DIR)
)
```

The vector database is stored locally inside:

```text
resources/vectorstore/
```

Each document chunk is assigned a unique identifier using Python's UUID module.

```python
uuids = [str(uuid4()) for _ in range(len(docs))]

vector_store.add_documents(docs, ids=uuids)
```

The existing collection is reset whenever a new batch of URLs is processed.

This means the current implementation replaces previously indexed articles rather than continuously expanding its knowledge base.

### 7. Semantic Retrieval

When a user submits a question, the vector store is converted into a retriever.

```python
vector_store.as_retriever()
```

The retriever identifies document chunks that are semantically relevant to the question.

These retrieved chunks are passed to the question-answering chain as contextual information.

### 8. Large Language Model Integration

The application uses Llama 3.3 70B Versatile through Groq.

```python
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.9,
    max_tokens=500
)
```

### Model Configuration

| Parameter | Value |
|---|---|
| Model | llama-3.3-70b-versatile |
| Provider | Groq |
| Temperature | 0.9 |
| Maximum output tokens | 500 |

The language model generates natural language answers using the retrieved document context.

### 9. RetrievalQAWithSourcesChain

LangChain's `RetrievalQAWithSourcesChain` connects the document retriever with the language model.

```python
chain = RetrievalQAWithSourcesChain.from_llm(
    llm=llm,
    retriever=vector_store.as_retriever()
)
```

The user question is passed to the chain:

```python
result = chain.invoke(
    {"question": query},
    return_only_outputs=True
)
```

The application extracts the generated answer and available source references.

```python
sources = result.get("sources", "")

return result["answer"], sources
```

### 10. Answer and Source Display

The Streamlit interface displays:

- The generated answer.
- Source references, when returned by the chain.

Source references allow users to inspect the original articles and independently verify generated information.

However, the presence of a source reference does not guarantee that every generated statement is supported by that source.

## 🖥️ Application Interface

![Real Estate Research Assistant](resources/image.png)

The application provides a simple interface consisting of:

- URL input fields.
- Process URLs button.
- Document processing status messages.
- Natural language question input.
- Generated answer section.
- Source references section.

## ⚙️ Installation and Setup

### Prerequisites

Ensure the following requirements are available:

- Python 3.11 recommended
- Git
- pip
- Internet connection
- Groq account and API key
- VS Code or another Python IDE (optional)

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Real-Estate-Research-Assistant-RAG.git
```

Replace `YOUR_USERNAME` with your GitHub username.

Navigate to the repository:

```bash
cd Real-Estate-Research-Assistant-RAG
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the virtual environment.

**Windows — Command Prompt:**

```bash
venv\Scripts\activate
```

**Windows — PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

**Linux or macOS:**

```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the required packages:

```bash
pip install -r requirements.txt
```

The original requirements file contains:

```text
python-dotenv
streamlit
unstructured
tiktoken
langchain-chroma
langchain-groq
langchain-community
protobuf
langchain-huggingface
```

For the original LangChain chain and text splitter imports, a compatible legacy LangChain installation may also be required.

```bash
pip install "langchain>=0.3,<0.4"
```

The embedding integration may require Sentence Transformers:

```bash
pip install sentence-transformers
```

The original project does not pin dependency versions. Compatibility with newer LangChain releases is not guaranteed.

### Step 4: Generate a Groq API Key

1. Visit the Groq Console:

   https://console.groq.com/

2. Create an account or sign in.
3. Navigate to the API Keys section.
4. Create a new API key.
5. Copy the generated key.

API usage is subject to Groq's available models, usage limits, and pricing policies.

### Step 5: Configure Environment Variables

Create a file named `.env` in the project root directory.

```env
GROQ_API_KEY=your_groq_api_key_here
```

Replace the placeholder with your actual API key.

The current implementation specifies the model name directly inside `rag.py`, so a separate `GROQ_MODEL` environment variable is not required.

Never upload your actual `.env` file or API credentials to GitHub.

### Step 6: Configure .gitignore

Create a `.gitignore` file containing:

```text
.env
venv/
.venv/
__pycache__/
*.pyc
.idea/
.vscode/
.ipynb_checkpoints/
resources/vectorstore/
```

This prevents sensitive credentials, virtual environments, temporary files, and generated vector database files from being committed.

### Step 7: Run the Application

Execute the following command from the project root directory:

```bash
streamlit run main.py
```

Alternatively:

```bash
python -m streamlit run main.py
```

### Step 8: Access the Application

The application should automatically open in your default browser.

If it does not, navigate to:

```text
http://localhost:8501
```

The Hugging Face embedding model may be downloaded automatically during the first document processing operation.

No separate database server or manual model training is required.

To stop the application, press `Ctrl + C` in the terminal.

## 🚀 How to Use the Application

1. Launch the Streamlit application.
2. Enter one to three article URLs in the sidebar.
3. Click Process URLs.
4. Wait for the application to extract article content.
5. Allow the system to split documents into chunks.
6. Wait for embedding generation and vector storage.
7. Enter a natural language question.
8. View the generated answer and available source references.

## 📰 Example Research Articles

The original project uses the following articles for demonstration:

### Article 1

How the Federal Reserve's rate policy affects mortgages:

https://www.cnbc.com/2024/12/21/how-the-federal-reserves-rate-policy-affects-mortgages.html

### Article 2

Why mortgage rates jumped despite a Fed interest rate cut:

https://www.cnbc.com/2024/12/20/why-mortgage-rates-jumped-despite-fed-interest-rate-cut.html

### Article 3

Real estate dividend-paying stocks:

https://www.cnbc.com/2024/12/17/wall-street-sees-upside-in-2025-for-these-dividend-paying-real-estate-stocks.html

These articles are historical examples from the original tutorial. Their accessibility depends on the publisher's website and access restrictions.

## 💬 Example Questions

After processing relevant articles, users can ask questions such as:

- What was the 30-year fixed mortgage rate mentioned in the articles?
- How do Federal Reserve interest rate decisions affect mortgage rates?
- Why did mortgage rates increase despite interest rate cuts?
- What factors influence real estate investment decisions?
- Summarize the key findings from the supplied articles.
- Compare the mortgage market trends discussed in the articles.
- What risks are associated with real estate investments?

The quality and relevance of the answers depend on the content available in the processed articles.

## 🔧 Troubleshooting

### Invalid API Key

Verify that the `.env` file contains a valid Groq API key.

```env
GROQ_API_KEY=your_actual_key
```

Restart the application after updating environment variables.

### Model Not Found

If Groq no longer supports the configured model, select an available compatible model from the Groq Console and update the model parameter inside `rag.py`.

### ModuleNotFoundError

Ensure that the virtual environment is activated and the required dependencies are installed.

```bash
pip install -r requirements.txt
```

### LangChain Import Errors

The project uses legacy LangChain APIs, including `RetrievalQAWithSourcesChain`.

Install compatible package versions or migrate the implementation to the newer LangChain APIs.

### URL Processing Failure

Some websites may prevent automated content extraction due to:

- Paywalls
- Authentication requirements
- JavaScript-rendered content
- Bot protection
- Network restrictions

Try using publicly accessible articles.

### Vector Database Not Initialized

Process at least one article URL before submitting a question.

### Embedding Model Download Failure

Verify your internet connection and ensure that Hugging Face model downloads are accessible.

### Port Already in Use

Launch Streamlit using another port:

```bash
streamlit run main.py --server.port 8502
```

## 🏭 Potential Applications

The RAG architecture can be adapted to multiple research-oriented domains.

| Domain | Potential Application |
|---|---|
| Real Estate | Property market and mortgage research |
| Finance | Financial news and investment research |
| Education | Learning material question answering |
| Technology | Technical documentation research |
| Business | Market and competitor analysis |
| News | Multi-article information retrieval |
| Research | Literature exploration and summarization |

These are potential extensions of the existing architecture rather than separately implemented features.

## 💡 Technical Concepts Demonstrated

- Generative AI
- Large Language Models
- Retrieval-Augmented Generation
- Natural Language Processing
- Document loading
- Text chunking
- Semantic search
- Sentence embeddings
- Vector databases
- Similarity-based retrieval
- LangChain orchestration
- LLM API integration
- Context-aware question answering
- Source attribution
- Prompt-based generation
- Environment variable management
- Modular Python programming
- Streamlit application development

## 📈 Project Outcome

The project demonstrates how unstructured online content can be transformed into a searchable knowledge base and combined with a large language model.

It integrates document extraction, text chunking, vector embeddings, semantic retrieval, and natural language generation into a unified research application.

The application allows users to ask questions about selected articles and receive generated answers with available source references without manually reading every document.

## ⚠️ Current Limitations

- The interface supports a maximum of three article URLs at a time.
- Processing new URLs resets the existing vector collection.
- The application does not support PDF or local document uploads.
- Some websites may block automated content extraction.
- The application does not maintain conversational memory.
- The LLM temperature is relatively high for factual research tasks.
- Generated responses may contain inaccurate or unsupported information.
- Source references are not independently validated.
- Retrieval quality and answer accuracy have not been formally evaluated.
- The application depends on an external LLM API.
- The application uses shared global components and does not isolate individual users' knowledge bases.
- Dependency versions are not pinned.
- The application is intended for educational and demonstration purposes rather than production deployment.

## 🔮 Future Enhancements

- Support PDF, CSV, DOCX, and text document uploads.
- Add conversational memory and chat history.
- Support unlimited article URLs.
- Implement incremental document indexing.
- Introduce metadata-based filtering.
- Implement hybrid keyword and semantic search.
- Add document reranking.
- Introduce query rewriting.
- Implement citation validation.
- Add structured output generation.
- Reduce generation temperature for factual research.
- Evaluate retrieval and generation using RAGAS.
- Implement prompt injection protection.
- Add user authentication and isolated knowledge bases.
- Introduce multiple LLM provider options.
- Develop REST APIs using FastAPI.
- Add automated testing and error handling.
- Containerize the application using Docker.
- Deploy the application to a cloud platform.


**Project Domain:** Generative AI and Real Estate Research

**Project Type:** Retrieval-Augmented Generation (RAG)

**LLM:** Llama 3.3 70B Versatile

**LLM Provider:** Groq

**Embedding Model:** all-MiniLM-L6-v2

**Vector Database:** ChromaDB

**Orchestration Framework:** LangChain

**Application Framework:** Streamlit

**Programming Language:** Python
