
# AI RAG System with MySQL, FAISS, and ReAct Agentic Workflow

An advanced Retrieval-Augmented Generation (RAG) platform that fuses semantic search, MySQL database storage, and a ReAct-based agentic AI workflow for intelligent business case study analysis and content generation. This project leverages state-of-the-art frameworks and libraries for hybrid search, LLM orchestration, and interactive user experience.


## 🌟 Key Features

- **ReAct Agentic AI**: Implements the ReAct (Reasoning + Acting) agent pattern for advanced, multi-step reasoning and tool use, enabling the agent to combine retrieval, database querying, and creative generation in a single workflow.
- **Hybrid RAG+SQL Search**: Seamlessly blends semantic vector search (RAG) with structured SQL queries for comprehensive information access.
- **Auto Data Loading**: Automatically detects and ingests Excel/CSV files from the `data` folder, dynamically mapping schema to MySQL.
- **Multi-LLM Support**: Integrates both OpenAI GPT and Google Gemini models for flexible, provider-agnostic LLM access.
- **Modern Web UI**: Built with Streamlit for a responsive, interactive, and user-friendly experience.
- **Business Case Study Focus**: Tailored for business case study analysis, content creation, and knowledge management.


## 🧩 Tech Stack & Unique Frameworks

This project brings together a robust set of modern technologies and frameworks:

- **Python 3.10+**: Core programming language for backend and orchestration.
- **Streamlit**: Rapid web application framework for building interactive UIs with minimal code.
- **Sentence Transformers**: For generating high-quality semantic embeddings from text data.
- **FAISS (Facebook AI Similarity Search)**: High-performance vector database for fast, scalable semantic search.
- **MySQL**: Relational database for structured storage and SQL querying of case study data.
- **OpenAI API**: Access to GPT-3.5/4 LLMs for advanced language understanding and generation.
- **Google Generative AI (Gemini)**: Integration with Google’s Gemini LLM for alternative and complementary AI capabilities.
- **Pandas & Numpy**: Data wrangling, transformation, and efficient numerical operations.
- **mysql-connector-python**: Native MySQL connectivity from Python.
- **scikit-learn**: Utility functions for data processing and machine learning support.
- **torch**: Backend for deep learning and transformer models.
- **openpyxl**: Excel file parsing and manipulation.

**Unique/Notable Frameworks & Patterns:**
- **ReAct Agent Pattern**: Implements the ReAct (Reasoning + Acting) agent, a cutting-edge approach for LLMs to interleave reasoning steps with tool use (retrieval, SQL, generation) for complex, multi-hop queries.
- **Hybrid RAG+SQL Workflow**: Uniquely combines FAISS-based semantic search with MySQL SQL queries, orchestrated by the agent.



## 🏗️ System Architecture & Agent Design

```

┌─────────────────┐    ┌────────────────────┐    ┌─────────────────┐
│   Streamlit UI  │────│   ReAct Agent      │────│  LLM Provider   │
│   (Frontend)    │    │ (Reason+Act Loop)  │    │ (OpenAI/Gemini) │
└─────────────────┘    └────────────────────┘    └─────────────────┘
         │                        │
         │               ┌────────┴─────────┐
         │               │                  │
┌─────────────────┐    ┌─────────────────┐ │ ┌─────────────────┐
│  MySQL Database │    │  FAISS Index    │ │ │  SQL Generator  │
│ (Structured)    │    │ (Vector Search) │ │ │ (Text-to-SQL)   │ 
└─────────────────┘    └─────────────────┘ │ └─────────────────┘
                                          │
                       ┌─────────────────┐ │
                       │ Content Creator │ │
                       │ (LLM-based)     │ │
                       └─────────────────┘ │
                                          │
                       ┌─────────────────┐ │
                       │ Data Processor  │ │
                       │ (Auto-loading)  │ │
                       └─────────────────┘

### 🤖 Agent Type: ReAct (Reason+Act)

This project implements a **ReAct agent** (Reasoning + Acting), a modern LLM orchestration pattern where the agent alternates between reasoning steps and tool use. The agent can:
- Retrieve information via semantic search (RAG)
- Query structured data via SQL
- Generate new content using LLMs
- Chain multiple steps for complex, multi-hop queries
```

## 📋 Prerequisites

- **Python 3.10+** (tested with Python 3.10.12)
- **MySQL Server** (running locally or remotely)
- **API Key** from OpenAI or Google (for AI features)

## 🚀 Installation & Setup

### 1. Clone and Navigate
```bash
cd handsonn_way2
```

### 2. Create and Activate Virtual Environment
Linux / macOS:
```bash
python3 -m venv venv
source venv/bin/activate
```

Windows (PowerShell):
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

Windows (Command Prompt):
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

### 3. Install Dependencies
First upgrade pip, then install all requirements:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Note**: If you encounter CUDA-related issues and only need CPU inference, you can install a CPU-only version of PyTorch:
> ```bash
> pip install torch==2.2.0+cpu -f https://download.pytorch.org/whl/torch_stable.html
> ```

### 4. Configure MySQL Database
Edit the MySQL configuration in `frontend.py`:
```python
# MySQL Configuration (Change these as needed)
MYSQL_HOST = "localhost"
MYSQL_PORT = 3306
MYSQL_USER = "root"
MYSQL_PASSWORD = "your_password_here"  # Update this!
MYSQL_DATABASE = "rag_database"
MYSQL_TABLE = "case_studies"
```

### 5. Start MySQL Server
Ensure MySQL is running on your system:
- **Linux**: `sudo systemctl start mysql` or `sudo service mysql start`
- **macOS**: `brew services start mysql` or use MySQL Workbench
- **Windows**: Start MySQL service from Services or use XAMPP/WAMP


### 6. Prepare Your Data
Create a `data` folder and add your case study files:
```bash
mkdir data
# Copy your .xlsx, .xls, or .csv files to the data folder
```

**Expected data format:**
- Each row = One case study
- Columns should include: Title, Client Name, Industry, Solution, etc.
- The system auto-detects column names and creates appropriate database schema

### 7. Get LLM API Keys
- **OpenAI**: Get API key from [OpenAI Platform](https://platform.openai.com/api-keys)
- **Google Gemini**: Get API key from [Google AI Studio](https://makersuite.google.com/app/apikey)

## 🎯 Usage

### Starting the Application
```bash
streamlit run frontend.py
```

The application will open at `http://localhost:8501`

### Using the System

#### Step 1: Database Setup
- The system automatically creates the database and loads data from the `data` folder
- Monitor the status indicators for database and table creation

#### Step 2: Build RAG Index  
- Click "Build / Rebuild RAG Index" to create the semantic search index
- This processes your data and creates vector embeddings for intelligent search

#### Step 3: Configure AI
- Select your LLM provider (OpenAI or Gemini) in the sidebar
- Enter your API key
- The AI agent is now ready for intelligent queries

#### Step 4: Ask Questions
The AI agent can handle three types of queries:

**🔍 Retrieval Queries** (Find existing information):
```
"Show me all insurance case studies"
"Find projects with ROI greater than 30%"  
"List healthcare clients and their solutions"
```

**🎨 Creative Queries** (Generate new content):
```
"Create a presentation storyline for insurance clients"
"Suggest a proposal structure for banking sector"
"Generate a comparison framework for our solutions"
```

**🔄 Hybrid Queries** (Retrieve + Create):
```
"Find aviation projects and create a success story"
"Compare our fintech solutions and suggest improvements"
"Analyze retail cases and propose a new service offering"
```


## 🛠️ Key Components & Files

### Core Files
- **frontend.py**: Streamlit web interface, user interaction, and MySQL connection management.
- **ver5_app_updated.py**: Core RAG logic, FAISS vector search, LLM integration, and SQL orchestration.
- **agent_system.py**: Implements the ReAct agent, handling reasoning, tool selection, and multi-step query resolution.

### AI Agent Tools
The ReAct agent is equipped with the following tools:
1. **rag_search**: Semantic search over case studies using FAISS and sentence transformers.
2. **sql_query**: Structured SQL queries over MySQL for precise data retrieval.
3. **generate_creative**: LLM-powered content generation based on retrieved context.
4. **finish**: Final answer formatting and response delivery.

### Data Processing Pipeline
- **Auto-detection** of Excel/CSV files in the `data` folder
- **Dynamic schema mapping** for flexible case study fields
- **Text chunking** for optimal semantic search
- **Vector embedding** using Sentence Transformers and FAISS


## 🎛️ Configuration & Customization

### MySQL Settings
Update database credentials in `frontend.py`:
```python
MYSQL_HOST = "localhost"        # MySQL server host
MYSQL_PORT = 3306              # MySQL port
MYSQL_USER = "root"            # MySQL username  
MYSQL_PASSWORD = "pass123"     # MySQL password
MYSQL_DATABASE = "rag_database" # Database name
MYSQL_TABLE = "case_studies"   # Table name
```

### RAG Parameters
Modify in `ver5_app_updated.py`:
```python
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # Sentence transformer model
CHUNK_SIZE_WORDS = 300                      # Text chunk size
CHUNK_OVERLAP = 50                          # Overlap between chunks
```

### Agent Behavior
Adjust in `agent_system.py`:
```python
max_iterations = 20  # Maximum reasoning steps
```


## 📊 Supported Data Formats & Workflows

### File Types
- `.xlsx` (Excel 2007+)
- `.xls` (Excel 97-2003)  
- `.csv` (Comma-separated values)


## 🔧 Troubleshooting & FAQ

### Common Issues

**Virtual Environment Issues**
```bash
# Ensure you're in the virtual environment
source venv/bin/activate  # Linux/macOS
# or
venv\Scripts\activate.bat  # Windows

# Check if correct Python is being used
which python  # Should show path to venv/bin/python
```

**Database Connection Failed**
```bash
# Check MySQL is running
mysql -u root -p

# Verify credentials in frontend.py match your MySQL setup
# Test connection manually
python -c "import mysql.connector; print('MySQL connector working')"
```

**No Data Loaded**
- Ensure files are in the `data` folder
- Check file format is .xlsx, .xls, or .csv
- Verify files contain data (not just headers)

**RAG Index Build Failed**  
- Check database has data loaded
- Ensure sufficient memory for vector processing
- Try with smaller dataset first

**LLM API Errors**
- Verify API key is correct and active
- Check internet connection
- Ensure sufficient API credits/quota

**Schema Loading Issues**
- Restart the application to reload schema
- Check MySQL permissions for the user
- Verify table exists and has data

## 🎭 Example Queries

### Business Intelligence
```
"How many case studies do we have per industry?"
"Show me our top 5 clients by project value"  
"Find all projects completed in 2024"
```

### Content Generation
```
"Create a success story presentation for banking clients"
"Generate a proposal template based on our insurance projects"
"Suggest talking points for a fintech pitch"
```

### Analysis & Insights
```
"Compare our cloud migration projects across industries"
"What technologies appear most in successful projects?"
"Find patterns in our highest ROI case studies"
```


## 🔒 Security & Best Practices

- Use appropriate MySQL user permissions
- Keep database credentials private
- Regularly update dependencies for security patches


## 📈 Performance & Scalability

- **For Large Datasets**: Increase MySQL memory settings
- **For Faster Search**: Use GPU-enabled sentence transformers
- **For Better Results**: Fine-tune chunk size based on your data
- **For Production**: Use connection pooling and caching

---


## 🤖 One-Click Setup with GitHub Copilot

Copy and paste this prompt into GitHub Copilot to set up the entire project automatically:

```
Set up an AI RAG System with MySQL and Agentic Workflow project:

1. Create project directory: mkdir handsonn_way2 && cd handsonn_way2

2. Create virtual environment:
   - Linux/macOS: python3 -m venv venv && source venv/bin/activate
   - Windows: python -m venv venv && venv\Scripts\activate.bat

3. Install dependencies:
   python -m pip install --upgrade pip
   pip install streamlit==1.39.0 pandas==2.3.3 numpy==1.26.4 mysql-connector-python==9.4.0 openai==2.7.1 google-generativeai==0.8.5 sentence-transformers==2.7.0 faiss-cpu==1.12.0 scikit-learn==1.4.2 torch==2.2.0 transformers==4.38.0 openpyxl==3.1.5

4. Create directory structure:
   mkdir data rag_index

5. Create core files:
   - frontend.py: Streamlit web interface with MySQL integration
   - ver5_app_updated.py: RAG system with FAISS vector search and LLM integration
   - agent_system.py: AI agent with ReAct pattern for intelligent query processing
   - requirements.txt: All project dependencies

6. Configure MySQL:
   - Update database credentials in frontend.py
   - Set MYSQL_HOST, MYSQL_USER, MYSQL_PASSWORD, MYSQL_DATABASE

7. Add sample data files (.xlsx, .csv) to the data/ folder

8. Get API keys:
   - OpenAI: https://platform.openai.com/api-keys
   - Google Gemini: https://makersuite.google.com/app/apikey

9. Run the application:
   streamlit run frontend.py

Features: Hybrid RAG+SQL search, intelligent AI agent, auto data loading, case study analysis, content generation, MySQL integration, vector embeddings, multi-LLM support.

Please create all the necessary files with proper implementations for each component.
```


---

**Built with ❤️ using modern agentic AI, hybrid RAG+SQL search, and the ReAct orchestration pattern for next-generation business intelligence and content generation.**

---
### 🔧 Environment Notes
- Created a `venv` virtual environment with Python 3.10+ compatibility
- All dependencies are optimized for current Python versions
- CUDA-enabled PyTorch is included for GPU acceleration (falls back to CPU if no GPU available)
- Uses latest Streamlit with modern caching (`st.cache_resource`)
- Heavy packages (e.g. `torch`) may download large CUDA wheels; use CPU-only version if needed (see installation section)
- If you see dependency conflicts, ensure you're using Python 3.10 or newer

### ✅ Quick Start (Linux/macOS)
```bash
cd handsonn_way2
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run frontend.py
```

### ✅ Quick Start (Windows)
```cmd
cd handsonn_way2
python -m venv venv
venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run frontend.py
```

### 🧪 Verifying Installation
```bash
# Test core dependencies
python -c "import torch, pandas, sentence_transformers, streamlit, mysql.connector; print('✅ All core dependencies imported successfully')"

# Test FAISS
python -c "import faiss; print('✅ FAISS working')"

# Test LLM providers
python -c "import openai, google.generativeai; print('✅ LLM providers ready')"

# Check Python version
python --version
```

If all commands succeed, your environment is ready!