import streamlit as st
import pandas as pd
import numpy as np
import os
import glob
import pickle
import faiss
import re
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Tuple

import mysql.connector
from mysql.connector import Error


# Optional LLM SDKs
try:
    import openai
except Exception:
    openai = None

try:
    import google.generativeai as genai
except Exception:
    genai = None

# -----------------------------
# ----- CONFIG / CONSTANTS -----
# -----------------------------
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE_WORDS = 300
CHUNK_OVERLAP = 50
INDEX_DIR = "rag_index"
FAISS_INDEX_FILE = os.path.join(INDEX_DIR, "faiss.index")
METADATA_FILE = os.path.join(INDEX_DIR, "metadata.pkl")
VECTORS_FILE = os.path.join(INDEX_DIR, "vectors.npy")

os.makedirs(INDEX_DIR, exist_ok=True)

# -----------------------------
# ----- MySQL Functions with Smart Database Management -------
# -----------------------------

def check_database_exists(host, port, user, password, database_name):
    """Check if a database exists."""
    try:
        connection = mysql.connector.connect(
            host=host,
            port=port,
            user=user,
            password=password
        )
        cursor = connection.cursor()
        cursor.execute("SHOW DATABASES")
        databases = [db[0] for db in cursor.fetchall()]
        cursor.close()
        connection.close()
        return database_name in databases
    except Error as e:
        st.error(f"Error checking database existence: {e}")
        return False



def create_database_if_not_exists(host, port, user, password, database_name):
    """Create database if it doesn't exist, otherwise just confirm it exists."""
    try:
        if check_database_exists(host, port, user, password, database_name):
            return "exists"
        
        connection = mysql.connector.connect(
            host=host,
            port=port,
            user=user,
            password=password
        )
        cursor = connection.cursor()
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS {database_name}")
        connection.commit()  # ADD THIS LINE
        cursor.close()
        connection.close()
        return "created"
    except Error as e:
        st.error(f"❌ Error managing database: {e}")
        return "error"


def create_mysql_connection(host, port, database, user, password):
    """Create and return MySQL connection. Ensures database exists before connecting."""
    try:
        # First ensure database exists
        db_status = create_database_if_not_exists(host, port, user, password, database)
        if db_status == "error":
            st.error("Failed to create/verify database")
            return None
        
        # Add a small delay to ensure database is ready (especially after creation)
        import time
        time.sleep(0.5)
        
        # Now connect to the database
        connection = mysql.connector.connect(
            host=host,
            port=port,
            database=database,
            user=user,
            password=password
        )
        if connection.is_connected():
            return connection
    except Error as e:
        st.error(f"❌ Error connecting to MySQL database '{database}': {e}")
        st.error(f"Details: Host={host}, Port={port}, User={user}, Database={database}")
        st.info("💡 Check: MySQL running? Password correct? User has permissions?")
        return None
    
def check_table_exists(connection, table_name):
    """Check if a table exists in the database."""
    try:
        cursor = connection.cursor()
        cursor.execute("SHOW TABLES")
        tables = [table[0] for table in cursor.fetchall()]
        cursor.close()
        return table_name in tables
    except Error as e:
        st.error(f"Error checking table existence: {e}")
        return False

def get_table_schema(connection, table_name):
    """Get table schema as a formatted string."""
    try:
        cursor = connection.cursor()
        cursor.execute(f"DESCRIBE {table_name}")
        schema = cursor.fetchall()
        cursor.close()
        
        schema_text = f"Table: {table_name}\nColumns:\n"
        for col in schema:
            schema_text += f"  - {col[0]} ({col[1]})\n"
        return schema_text
    except Error as e:
        st.error(f"Error getting schema: {e}")
        return None

def get_sample_data(connection, table_name, limit=5):
    """Get sample rows from table."""
    try:
        query = f"SELECT * FROM {table_name} LIMIT {limit}"
        df = pd.read_sql(query, connection)
        return df
    except Error as e:
        st.error(f"Error getting sample data: {e}")
        return None

def load_table_to_dataframe(connection, table_name):
    """Load entire table into pandas DataFrame."""
    try:
        query = f"SELECT * FROM {table_name}"
        df = pd.read_sql(query, connection)
        return df
    except Error as e:
        st.error(f"Error loading table: {e}")
        return None

def execute_sql_query(connection, query):
    """Execute SQL query and return results as DataFrame."""
    try:
        df = pd.read_sql(query, connection)
        return df
    except Error as e:
        st.error(f"Error executing query: {e}")
        return None

def create_table_from_dataframe(connection, table_name, df):
    """Create table from DataFrame and insert data - with dynamic column creation."""
    try:
        cursor = connection.cursor()
        
        
        # Check if table already exists
        table_exists = check_table_exists(connection, table_name)
        
        if table_exists:
            st.info(f"✓ Table '{table_name}' already exists. Skipping table creation.")
            cursor.close()
            return True
     

        # OPTION 1: Try to map to predefined case study schema
        # Create a mapping of possible column name variations
        column_mapping = {
            # Basic Information
            'title': ['Title', 'title', 'case_title', 'Case Title'],
            'client_name': ['Client Name', 'client_name', 'client', 'Client', 'company', 'Company'],
            'date_published': ['Date Published', 'date_published', 'date', 'Date', 'published_date'],
            'authors': ['Author(s)', 'authors', 'Authors', 'author', 'Author', 'created_by'],
            
            # Project/Case Information
            'industry_vertical': ['Industry/Vertical', 'industry_vertical', 'industry', 'Industry', 'vertical', 'sector'],
            'solution_provided': ['Solution Provided', 'solution_provided', 'solution', 'Solution'],
            'problem_statement': ['Problem Statement', 'problem_statement', 'problem', 'Problem', 'challenge'],
            'solution_overview': ['Solution Overview', 'solution_overview', 'overview', 'Overview'],
            'technology_stack': ['Technology Stack', 'technology_stack', 'technologies', 'Technologies', 'tech_stack'],
            'key_features': ['Key Features', 'key_features', 'features', 'Features'],
            'scope_of_work': ['Scope of Work', 'scope_of_work', 'scope', 'Scope'],
            'solution_type': ['Solution Type', 'solution_type', 'type', 'Type'],
            
            # Business Outcomes
            'business_objectives': ['Business Objectives', 'business_objectives', 'objectives', 'Objectives', 'goals'],
            'impact_results': ['Impact/Results', 'impact_results', 'impact', 'Impact', 'results', 'Results'],
            'key_performance_indicators': ['Key Performance Indicators (KPIs)', 'key_performance_indicators', 'kpis', 'KPIs', 'metrics'],
            'client_testimonials': ['Client Testimonials/ Referrals', 'Client Testimonials/Referrals', 'Client Testimonials', 'client_testimonials', 'testimonials', 'Testimonials', 'feedback'],
            
            # Case Study Details
            'project_duration': ['Project Duration', 'project_duration', 'duration', 'Duration', 'timeline'],
            'implementation_approach': ['Implementation Approach', 'implementation_approach', 'approach', 'Approach', 'methodology'],
            'challenges_faced': ['Challenges Faced', 'challenges_faced', 'challenges', 'Challenges', 'obstacles'],
            'lessons_learned': ['Lessons Learned', 'lessons_learned', 'lessons', 'Lessons', 'insights'],
            'project_budget': ['Project Budget (if applicable)', 'Project Budget', 'project_budget', 'budget', 'Budget', 'cost'],
            
            # Tags and Categorization
            'keywords': ['Keywords', 'keywords', 'tags', 'Tags'],
            'use_cases': ['Use Cases', 'use_cases', 'usecase', 'use_case'],
            'region_geography': ['Region/Geography', 'region_geography', 'region', 'Region', 'geography', 'location'],
            'service_type': ['Service Type', 'service_type', 'service', 'Service'],
            
            # Visual and Media
            'images_diagrams_charts': ['Images/Diagrams/Charts', 'images_diagrams_charts', 'images', 'Images', 'visuals'],
            'video_links': ['Video Links', 'video_links', 'videos', 'Videos', 'video'],
            'documentation_reports': ['Documentation/Reports', 'documentation_reports', 'documentation', 'Documentation', 'reports']
        }
        
        # Find matching columns from DataFrame
        df_column_map = {}
        for db_col, possible_names in column_mapping.items():
            for possible_name in possible_names:
                if possible_name in df.columns:
                    df_column_map[db_col] = possible_name
                    break
        
        # OPTION 2: If no matches found, create table dynamically from DataFrame structure
        if len(df_column_map) == 0:
            st.warning("No predefined column matches found. Creating table with your Excel columns dynamically...")
            
            # Map pandas dtypes to MySQL types
            type_mapping = {
                'int64': 'BIGINT',
                'int32': 'INT',
                'float64': 'DOUBLE',
                'float32': 'FLOAT',
                'object': 'TEXT',
                'bool': 'BOOLEAN',
                'datetime64[ns]': 'DATETIME'
            }
            
            # Create table schema from DataFrame
            columns = ['id INT AUTO_INCREMENT PRIMARY KEY']
            clean_column_names = []
            original_to_clean_map = {}  # Map original column names to cleaned names
            
            for idx, col in enumerate(df.columns):
                dtype = str(df[col].dtype)
                mysql_type = type_mapping.get(dtype, 'TEXT')
                
                # Clean column name (remove special characters, spaces)
                clean_col = re.sub(r'[^a-zA-Z0-9_]', '_', str(col))
                clean_col = clean_col.strip('_')  # Remove leading/trailing underscores
                
                # MySQL column name limit is 64 characters
                # Truncate and add index to ensure uniqueness
                if len(clean_col) > 50:  # Leave room for uniqueness suffix
                    clean_col = clean_col[:50]
                
                # Ensure uniqueness by adding index if needed
                base_clean_col = clean_col
                counter = 1
                while clean_col in clean_column_names:
                    clean_col = f"{base_clean_col}_{counter}"
                    if len(clean_col) > 64:
                        # If still too long, truncate further
                        clean_col = f"{base_clean_col[:50]}_{counter}"
                    counter += 1
                
                if not clean_col or clean_col.isdigit():
                    clean_col = f'column_{idx}'
                
                columns.append(f"`{clean_col}` {mysql_type}")
                clean_column_names.append(clean_col)
                original_to_clean_map[col] = clean_col
            
            create_table_query = f"CREATE TABLE {table_name} ({', '.join(columns)})"
            cursor.execute(create_table_query)
            
            st.info(f"✅ Created table with {len(clean_column_names)} columns from your Excel file")
            
            
            # Insert data using cleaned column names
            placeholders = ', '.join(['%s'] * len(clean_column_names))
            insert_query = f"INSERT INTO {table_name} ({', '.join([f'`{col}`' for col in clean_column_names])}) VALUES ({placeholders})"
            
            inserted_count = 0
            skipped_rows = []
            for idx, row in df.iterrows():
                try:
                    values = []
                    for col in df.columns:
                        val = row[col]
                        if pd.isna(val):
                            values.append(None)
                        else:
                            # Convert to string, handling datetime and other types
                            values.append(str(val))
                    cursor.execute(insert_query, tuple(values))
                    inserted_count += 1
                except Exception as row_error:
                    skipped_rows.append((idx, str(row_error)))
                    continue
            
            connection.commit()
            cursor.close()
            
            return True
        
        else:
            # Use predefined schema mapping
            # Define schema based on case study structure
            create_table_query = f"""
            CREATE TABLE {table_name} (
                id INT AUTO_INCREMENT PRIMARY KEY,
                
                -- Basic Information
                title VARCHAR(500),
                client_name VARCHAR(255),
                date_published VARCHAR(255),
                authors TEXT,
                
                -- Project/Case Information
                industry_vertical VARCHAR(255),
                solution_provided TEXT,
                problem_statement TEXT,
                solution_overview TEXT,
                technology_stack TEXT,
                key_features TEXT,
                scope_of_work TEXT,
                solution_type VARCHAR(255),
                
                -- Business Outcomes
                business_objectives TEXT,
                impact_results TEXT,
                key_performance_indicators TEXT,
                client_testimonials TEXT,
                
                -- Case Study Details
                project_duration TEXT,
                implementation_approach TEXT,
                challenges_faced TEXT,
                lessons_learned TEXT,
                project_budget VARCHAR(255),
                
                -- Tags and Categorization
                keywords TEXT,
                use_cases TEXT,
                region_geography VARCHAR(255),
                service_type VARCHAR(255),
                
                -- Visual and Media Elements
                images_diagrams_charts TEXT,
                video_links TEXT,
                documentation_reports TEXT,
                
                -- Metadata
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
            )
            """
            
            cursor.execute(create_table_query)
            

            st.info(f"Created predefined case study schema with {len(df_column_map)} matched columns")
            
            # Prepare insert query with only matched columns
            db_columns = list(df_column_map.keys())
            df_columns = [df_column_map[col] for col in db_columns]
            
            placeholders = ', '.join(['%s'] * len(db_columns))
            insert_query = f"INSERT INTO {table_name} ({', '.join(db_columns)}) VALUES ({placeholders})"
            
            # Insert data row by row
            inserted_count = 0
            for idx, row in df.iterrows():
                try:
                    values = []
                    for df_col in df_columns:
                        val = row[df_col]
                        # Handle NaN/None values
                        if pd.isna(val):
                            values.append(None)
                        else:
                            values.append(str(val))
                    cursor.execute(insert_query, tuple(values))
                    inserted_count += 1
                except Exception as row_error:
                    st.warning(f"Skipped row {idx}: {row_error}")
                    continue
            
            connection.commit()
            cursor.close()
            st.success(f"Successfully inserted {inserted_count} rows into {table_name}")
            return True
            
    except Error as e:
        st.error(f"Error creating table: {e}")
        return False



def find_excel_files_in_data_folder(data_folder="./data"):
    """Find all Excel files in the data folder."""
    if not os.path.exists(data_folder):
        return []
    
    excel_files = []
    excel_files.extend(glob.glob(os.path.join(data_folder, "*.xlsx")))
    excel_files.extend(glob.glob(os.path.join(data_folder, "*.xls")))
    excel_files.extend(glob.glob(os.path.join(data_folder, "*.csv")))
    excel_files.extend(glob.glob(os.path.join(data_folder, "*.txt")))
    
    return excel_files

def load_excel_to_dataframe(file_path):
    """Load Excel or CSV file into DataFrame - UPDATED for new transposed format."""
    try:
        if file_path.endswith('.csv'):
            # Try different encodings for CSV
            try:
                df = pd.read_csv(file_path, encoding='utf-8')
            except UnicodeDecodeError:
                try:
                    df = pd.read_csv(file_path, encoding='latin-1')
                except:
                    df = pd.read_csv(file_path, encoding='cp1252')
            st.info(f"📄 Loaded CSV file: {os.path.basename(file_path)}")
        elif file_path.endswith('.txt'):
            # Handle tab-separated text files
            df = pd.read_csv(file_path, sep='	', encoding='utf-8')
            st.info(f"📄 Loaded TXT file (tab-separated): {os.path.basename(file_path)}")
        else:
            # For Excel files, read first sheet
            df = pd.read_excel(file_path, sheet_name=0)
            st.info(f"📄 Loaded Excel file: {os.path.basename(file_path)}")
        
        # Clean up column names - remove extra spaces
        df.columns = df.columns.str.strip()
        
        # Show info about the loaded data
        st.info(f"📊 Data shape: {len(df)} rows × {len(df.columns)} columns")
        
        return df
    except Exception as e:
        st.error(f"Error loading file {file_path}: {e}")
        return None

def auto_load_data_from_folder(connection, table_name, data_folder="./data"):
    """
    Automatically find and load Excel file from data folder into MySQL table.
    Only loads if table doesn't exist or is empty.
    
    Returns:
        - "loaded": Data was loaded from file
        - "exists": Table already has data
        - "no_files": No Excel files found
        - "error": Error occurred
    """
    try:
        # Check if table exists and has data
        if check_table_exists(connection, table_name):
            df = load_table_to_dataframe(connection, table_name)
            if df is not None and len(df) > 0:
                # st.info(f"✅ Table '{table_name}' already contains {len(df)} records")
                return "exists"
        
        # Table is empty or doesn't exist - look for Excel files
        excel_files = find_excel_files_in_data_folder(data_folder)
        
        if not excel_files:
            st.warning(f"⚠️ No Excel/CSV files found in '{data_folder}' folder")
            st.info(f"💡 Please place your data file (.xlsx, .xls, or .csv) in the '{data_folder}' folder")
            return "no_files"
        
        # Use the first Excel file found
        file_path = excel_files[0]
        st.info(f"🔍 Found data file: {os.path.basename(file_path)}")
        
        if len(excel_files) > 1:
            st.info(f"ℹ️ Multiple files found. Using: {os.path.basename(file_path)}")
            st.caption(f"Other files: {', '.join([os.path.basename(f) for f in excel_files[1:]])}")
        
        # Load the Excel file
        df = load_excel_to_dataframe(file_path)
        
        if df is None or len(df) == 0:
            st.error("❌ File loaded but contains no data")
            return "error"
        
        st.info(f"📊 Loaded {len(df)} rows and {len(df.columns)} columns")
        
        # Show preview
        with st.expander("👀 Preview of loaded data (first 5 rows)"):
            st.dataframe(df.head())
        
        # Create table and load data
        st.info("⏳ Creating table and loading data into MySQL...")
        success = create_table_from_dataframe(connection, table_name, df)
        
        if success:
            st.success(f"✅ Successfully loaded {len(df)} records from {os.path.basename(file_path)} into table '{table_name}'")
            return "loaded"
        else:
            st.error("❌ Failed to create table and load data")
            return "error"
            
    except Exception as e:
        st.error(f"Error in auto-load: {e}")
        return "error"


# -----------------------------
# ----- Helper functions ------
# -----------------------------
"""Compatibility shim for Streamlit caching across versions.
Streamlit <1.18 lacks st.cache_resource. We fallback gracefully:
 - Prefer st.cache_resource when available (resources, no hashing issues)
 - Else use st.experimental_singleton if present
 - Else final fallback to st.cache(allow_output_mutation=True)
"""
if hasattr(st, "cache_resource"):
    _cache_resource = st.cache_resource
elif hasattr(st, "experimental_singleton"):
    _cache_resource = st.experimental_singleton
else:
    # Older legacy cache – allow mutation for model object
    _cache_resource = lambda **kwargs: st.cache(allow_output_mutation=True)

@_cache_resource()
def load_embedding_model():
    """Load the sentence-transformers model (cached).
    Returns the embedding model singleton across reruns.
    """
    return SentenceTransformer(EMBEDDING_MODEL_NAME)

def simple_clean(text: str) -> str:
    """Light cleaning for text chunks."""
    if text is None:
        return ""
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE_WORDS, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Chunk by words (simple, deterministic). Returns list of chunk strings."""
    text = simple_clean(text)
    words = text.split()
    if len(words) <= chunk_size:
        return [" ".join(words)]
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i:i + chunk_size]
        chunks.append(" ".join(chunk))
        i += chunk_size - overlap
    return chunks

def build_documents_from_df(df: pd.DataFrame, company_col: str = None) -> List[Dict]:
    """Create a list of documents with metadata from a DataFrame.
    Optimized for case study data structure."""
    docs = []
    for idx, row in df.iterrows():
        # For case studies, use client_name as the company identifier
        if company_col and company_col in df.columns:
            company = str(row[company_col])
        else:
            # Try to find client_name or similar columns - UPDATED for new format
            if 'Client Name' in df.columns:
                company = str(row['Client Name'])
            elif 'client_name' in df.columns:
                company = str(row['client_name'])
            elif 'company' in df.columns:
                company = str(row['company'])
            elif 'Company' in df.columns:
                company = str(row['Company'])
            else:
                company = "unknown"
                company = "unknown"

        # Build structured text for case study
        text_parts = []
        
        # Basic Information Section
        # Basic Information Section - prioritize Title first
        title_col = 'Title' if 'Title' in df.columns else 'title'
        if title_col in df.columns:
            title = row.get(title_col, '')
        
        # Add all columns with their labels
        for col in df.columns:
            if col == company_col or pd.isna(row[col]):
                continue
            # Format column name for readability
            col_label = col.replace('_', ' ').title()
            text_parts.append(f"{col_label}: {row[col]}")
        
        # Combine all information
        combined = f"CLIENT: {company} || CASE_STUDY_ID:{idx} || " + " | ".join([str(x) for x in text_parts])
        
        # Chunk the text
        chunks = chunk_text(combined)
        for j, chunk in enumerate(chunks):
            docs.append({
                "text": chunk,
                "metadata": {
                    "company": company, 
                    "row_index": int(idx), 
                    "chunk_index": j,
                    "case_study_id": int(idx)
                }
            })
    return docs

# Alias for backward compatibility
def prepare_case_study_docs(df: pd.DataFrame) -> List[Dict]:
    """Convert each row into chunked text documents with metadata. (Alias for build_documents_from_df)"""
    return build_documents_from_df(df)

# -----------------------------
# ----- CHUNKING / RAG --------
# -----------------------------

def build_faiss_index(docs: List[Dict], embedding_model) -> Tuple[faiss.IndexFlatL2, np.ndarray, List[Dict]]:
    """Build FAISS index from docs."""
    texts = [d["text"] for d in docs]
    metadata = [d["metadata"] for d in docs]

    vectors = embedding_model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    dim = vectors.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(vectors)
    return index, vectors, metadata

def save_index(index: faiss.IndexFlatL2, vectors: np.ndarray, metadata: List[Dict]):
    faiss.write_index(index, FAISS_INDEX_FILE)
    np.save(VECTORS_FILE, vectors)
    with open(METADATA_FILE, "wb") as f:
        pickle.dump(metadata, f)

def load_index():
    if not os.path.exists(FAISS_INDEX_FILE) or not os.path.exists(METADATA_FILE):
        return None, None, None
    index = faiss.read_index(FAISS_INDEX_FILE)
    vectors = np.load(VECTORS_FILE)
    with open(METADATA_FILE, "rb") as f:
        metadata = pickle.load(f)
    return index, vectors, metadata

def retrieve_topk(index: faiss.IndexFlatL2, embedding_model, query: str, metadata: List[Dict], k: int = 3) -> List[Dict]:
    """Given a query, returns top-k items."""
    q_vec = embedding_model.encode([query], convert_to_numpy=True)
    D, I = index.search(q_vec, k)
    results = []
    for score, idx in zip(D[0], I[0]):
        if idx == -1:
            continue
        results.append({
            "score": float(score),
            "text": None,
            "metadata": metadata[idx],
            "vector_index": int(idx)
        })
    return results

# -----------------------------
# ----- LLM FUNCTIONS ---------
# -----------------------------
def select_provider(provider_name: str, api_key: str = None):
    """Central function to switch provider."""
    provider_name = provider_name.lower()
    if provider_name == "openai":
        if openai is None:
            st.warning("openai package not installed.")
        if api_key:
            try:
                openai.api_key = api_key
            except Exception:
                pass
        return {"provider": "openai", "has_sdk": openai is not None}
    
    elif provider_name == "gemini":
        if genai is None:
            st.warning("google-generativeai package not installed.")
        if api_key and genai is not None:
            try:
                genai.configure(api_key=api_key)
            except Exception:
                pass
        return {"provider": "gemini", "has_sdk": genai is not None}
    else:
        return {"provider": "none", "has_sdk": False}

SYSTEM_PROMPT_RAG = (
    "You are an assistant that answers questions ONLY using the user's provided CONTEXT sections. "
    "If the answer is not present in the context, say 'I don't know' or ask for more data. Do not hallucinate."
)

def create_text_to_sql_prompt(question: str, schema: str, sample_data: str = None):
    """Create prompt for text-to-SQL conversion."""
    prompt = f"""Convert the following natural language question into a SQL query.

DATABASE SCHEMA:
{schema}

"""
    if sample_data:
        prompt += f"""SAMPLE DATA:
{sample_data}

"""
    
    prompt += f"""QUESTION: {question}

Generate ONLY the SQL query without any explanation. The query should be executable on MySQL.
Return only the SELECT statement, nothing else."""
    
    return prompt

from openai import OpenAI

def call_openai_chat(system_prompt: str, user_prompt: str, api_key: str = None, model: str = "gpt-5"):
    if openai is None:
        return "OpenAI SDK not installed."
    try:
        # Initialize the client
        client = OpenAI(api_key=api_key) if api_key else OpenAI()

        # Combine system + user prompt
        full_prompt = f"{system_prompt}\n\n{user_prompt}"

        # Call the new Responses API
       
        response = client.responses.create(
            model=model,
            reasoning={"effort": "low"},  # optional, can be "medium"/"high"
            instructions=system_prompt,
            input=user_prompt,
            temperature=0.1  # Added for deterministic output
        )

        # Extract text output
        return response.output_text.strip()
    except Exception as e:
        return f"OpenAI call error: {e}"



def call_gemini_chat(system_prompt: str, user_prompt: str, api_key: str = None, model: str = "gemini-2.5-flash", temperature: float = 0.0):
    if genai is None:
        return "Gemini SDK not installed."
    if api_key:
        try:
            genai.configure(api_key=api_key)
        except Exception:
            pass
    try:
        model_instance = genai.GenerativeModel(model)
        prompt_text = f"{system_prompt}\n\n{user_prompt}"
        
        # Configure for deterministic output
        generation_config = {
            "temperature": temperature,
            "top_p": 1,
            "top_k": 1,
        }
        
        response = model_instance.generate_content(
            prompt_text,
            generation_config=generation_config
        )
        
        if hasattr(response, "text"):
            return response.text.strip()
        elif "candidates" in response and len(response["candidates"]) > 0:
            return response["candidates"][0]["content"]["parts"][0]["text"]
        else:
            return str(response)
    except Exception as e:
        return f"Gemini call error: {e}"


def generate_sql_query(question: str, schema: str, sample_data: str, provider_info: dict, api_key: str):
    """Generate SQL query from natural language question."""
    system_prompt = "You are a SQL expert. Convert natural language questions to SQL queries."
    user_prompt = create_text_to_sql_prompt(question, schema, sample_data)
    
    if provider_info["provider"] == "openai" and api_key:
        return call_openai_chat(system_prompt, user_prompt, api_key=api_key)
    elif provider_info["provider"] == "gemini" and api_key:
        return call_gemini_chat(system_prompt, user_prompt, api_key=api_key)
    else:
        return None

def clean_sql_query(sql_text: str) -> str:
    """Clean SQL query from LLM response."""
    # Remove markdown code blocks
    sql_text = re.sub(r'```sql\s*', '', sql_text)
    sql_text = re.sub(r'```\s*', '', sql_text)
    sql_text = sql_text.strip()
    # Remove any trailing semicolon for consistency
    sql_text = sql_text.rstrip(';')
    return sql_text