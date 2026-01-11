# streamlit_ui.py - Simple UI for MySQL RAG System
import streamlit as st
import pandas as pd
import re

# Import all backend functions from your app_enhanced.py
from ver5_app_updated import (
    # MySQL functions
    check_database_exists,
    create_database_if_not_exists,
    create_mysql_connection,
    check_table_exists,
    load_table_to_dataframe,
    get_table_schema,
    get_sample_data,
    execute_sql_query,

    
    # Auto-load functions
    auto_load_data_from_folder,
    
    # RAG functions
    load_embedding_model,
    build_documents_from_df,
    build_faiss_index,
    save_index,
    load_index,
    retrieve_topk,
    
    # LLM functions
    select_provider,
    call_openai_chat,
    call_gemini_chat,
    generate_sql_query,
    clean_sql_query,
    SYSTEM_PROMPT_RAG,
    
    # Constants
    EMBEDDING_MODEL_NAME,
    FAISS_INDEX_FILE,
    METADATA_FILE
)

# Import agent system
from agent_system import (
    run_agent,
    format_agent_trace_for_display,
    TOOLS
)

# -----------------------------
# MySQL Configuration (Change these as needed)
# -----------------------------
MYSQL_HOST = "localhost"
MYSQL_PORT = 3306
MYSQL_USER = "roshtu"
MYSQL_PASSWORD = "Pass@123"
MYSQL_DATABASE = "rag_database"
MYSQL_TABLE = "case_studies"

# Data folder configuration
DATA_FOLDER = "./data"

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(page_title="MySQL RAG System", layout="wide")
st.title("🔍 MySQL RAG System")
st.caption("Simple interface for case study semantic search")

# -----------------------------
# Sidebar: LLM Configuration
# -----------------------------
st.sidebar.header("🤖 LLM Configuration")
st.sidebar.info("Configure your AI provider for answer generation")

provider_choice = st.sidebar.selectbox(
    "Select LLM Provider",
    ("None (Show context only)", "OpenAI", "Gemini"),
    help="Choose which AI provider to use for generating answers"
)

api_key_input = st.sidebar.text_input(
    "API Key",
    type="password",
    help="Enter your API key for the selected provider",
    placeholder="sk-... or your Gemini API key"
)

# Configure provider
if provider_choice == "None (Show context only)":
    provider_info = {"provider": "none", "has_sdk": False}
else:
    provider_info = select_provider(provider_choice, api_key_input)

# Show provider status
if provider_choice != "None (Show context only)":
    if api_key_input:
        st.sidebar.success(f"✅ {provider_choice} configured")
    else:
        st.sidebar.warning(f"⚠️ Please enter {provider_choice} API key")

st.sidebar.markdown("---")
# st.sidebar.caption("💡 Tip: You can use the system without an API key to just view retrieved context")

# Initialize session state
if "mysql_connection" not in st.session_state:
    st.session_state["mysql_connection"] = None
if "faiss_index" not in st.session_state:
    st.session_state["faiss_index"] = None
if "vectors" not in st.session_state:
    st.session_state["vectors"] = None
if "metadata" not in st.session_state:
    st.session_state["metadata"] = None
if "docs" not in st.session_state:
    st.session_state["docs"] = None
if "table_schema" not in st.session_state:
    st.session_state["table_schema"] = None
if "sample_data" not in st.session_state:
    st.session_state["sample_data"] = None
    

# Load embedding model (cached)
embedding_model = load_embedding_model()

# -----------------------------
# STEP 1: Database & Table Status
# -----------------------------
st.header("📊 Step 1: Database & Table Status")
# st.info(f"💡 The system will automatically look for Excel/CSV files in the '{DATA_FOLDER}' folder")

with st.spinner("Checking database and table..."):
    # Check database
    db_status = create_database_if_not_exists(MYSQL_HOST, MYSQL_PORT, MYSQL_USER, MYSQL_PASSWORD, MYSQL_DATABASE)
    
    if db_status == "exists":
        st.success(f"✅ Database '{MYSQL_DATABASE}' already exists and loaded successfully")
    elif db_status == "created":
        st.success(f"✅ Database '{MYSQL_DATABASE}' created successfully")
    else:
        st.error("❌ Failed to create or connect to database")
        st.stop()
    
    # Connect to database
    connection = create_mysql_connection(MYSQL_HOST, MYSQL_PORT, MYSQL_DATABASE, MYSQL_USER, MYSQL_PASSWORD)
    
    if connection:
        st.session_state["mysql_connection"] = connection
        
        # Auto-load data from folder
        st.markdown("### 📁 Data Loading")
        load_status = auto_load_data_from_folder(connection, MYSQL_TABLE, DATA_FOLDER)
        
        if load_status == "exists":
            # Table already has data
            pass  # Success message already shown by function
        elif load_status == "loaded":
            # Data was loaded successfully
            pass  # Success message already shown by function
        elif load_status == "no_files":
            # No files found - show instructions
            st.warning(f"⚠️ Table '{MYSQL_TABLE}' is empty and no data files found")
            with st.expander("📖 How to add data"):
                st.markdown(f"""
                **Steps to load your data:**
                1. Create a folder named `{DATA_FOLDER}` in the same directory as this app
                2. Place your Excel (.xlsx, .xls) or CSV (.csv) file in the folder
                3. Restart this app or refresh the page
                
                **Expected file format:**
                - Rows = Case studies/records
                - Columns = Fields (title, client_name, industry, etc.)
                """)
        elif load_status == "error":
            st.error("❌ Error occurred while loading data")
                
        # Show final table status and LOAD SCHEMA
        st.markdown("---")
        if check_table_exists(connection, MYSQL_TABLE):
            df = load_table_to_dataframe(connection, MYSQL_TABLE)
            if df is not None and len(df) > 0:
                st.success(f"✅ Table '{MYSQL_TABLE}' is ready with {len(df)} records")
                
                # CRITICAL: Load schema and sample data for SQL queries
                try:
                    with st.spinner("Loading table schema..."):
                        schema = get_table_schema(connection, MYSQL_TABLE)
                        sample_df = get_sample_data(connection, MYSQL_TABLE, limit=30)
                        
                        if schema:
                            st.session_state["table_schema"] = schema
                            # Count columns - schema is multi-line, not comma-separated
                            schema_lines = schema.split('\n')
                            # Count lines that have " - " (these are column definitions)
                            col_count = len([line for line in schema_lines if ' - ' in line or '  -' in line])
                            st.success(f"✅ Schema loaded: {col_count} columns available for SQL queries")
                            
                            # # DISPLAY THE ACTUAL SCHEMA
                            # with st.expander("📋 View Loaded Schema (Click to expand)", expanded=False):
                            #     st.code(schema, language="text")
                            #     st.caption("This is the schema being used for SQL query generation")

                        
                        else:
                            st.error("❌ Could not load table schema - SQL queries will not work")
                            st.session_state["table_schema"] = None
                        
                        if sample_df is not None and len(sample_df) > 0:
                            st.session_state["sample_data"] = sample_df.to_string()
                            st.info(f"✅ Sample data loaded ({len(sample_df)} rows)")
                            
                            # # DISPLAY SAMPLE DATA
                            # with st.expander("📊 View Sample Data (Click to expand)", expanded=False):
                            #     st.dataframe(sample_df, use_container_width=True)
                            #     st.caption("This sample data helps generate accurate SQL queries")
        
                        else:
                            st.session_state["sample_data"] = ""
                            
                except Exception as e:
                    st.error(f"❌ Error loading schema: {str(e)}")
                    st.warning("SQL queries will not be available. Use RAG search instead.")
                    st.session_state["table_schema"] = None
                    st.session_state["sample_data"] = ""
            else:
                st.warning(f"⚠️ Table '{MYSQL_TABLE}' exists but is empty")
                st.session_state["table_schema"] = None
                st.session_state["sample_data"] = ""
        else:
            st.warning(f"⚠️ Table '{MYSQL_TABLE}' does not exist")
            st.session_state["table_schema"] = None
            st.session_state["sample_data"] = ""
    else:
        st.error("❌ Failed to connect to database")
        st.stop()

st.markdown("---")
        

# -----------------------------
# STEP 2: Build/Rebuild RAG Index
# -----------------------------
st.header("🔨 Step 2: Build RAG Index")

# Try to load existing index first
if st.session_state["faiss_index"] is None:
    with st.spinner("🔍 Checking for existing RAG index..."):
        try:
            index, vectors, metadata = load_index()
            if index is not None:
                st.session_state["faiss_index"] = index
                st.session_state["vectors"] = vectors
                st.session_state["metadata"] = metadata
                
                # Try to load docs as well
                if st.session_state["mysql_connection"]:
                    df = load_table_to_dataframe(st.session_state["mysql_connection"], MYSQL_TABLE)
                    if df is not None and len(df) > 0:
                        docs = build_documents_from_df(df, company_col="client_name")
                        st.session_state["docs"] = docs
                
                st.success(f"✅ RAG index loaded from disk! ({len(metadata)} chunks ready)")
                st.info("💡 Index is ready to use. Rebuild only if you've updated the data.")
            else:
                st.info("ℹ️ No existing index found. Please build the index below.")
        except Exception as e:
            st.warning(f"⚠️ Could not load existing index: {e}")
            st.info("Please build a new index below.")

# Show current index status
if st.session_state["faiss_index"] is not None:
    st.success(f"✅ RAG Index Status: Active ({len(st.session_state['metadata'])} chunks)")
else:
    st.warning("⚠️ RAG Index Status: Not built yet")

# st.info("Build or rebuild the semantic search index from your MySQL table data")

build_btn = st.button("🔄 Build / Rebuild RAG Index", type="primary", use_container_width=True)


if build_btn:
    if st.session_state["mysql_connection"] is None:
        st.error("❌ No database connection. Please check Step 1.")
    else:
        with st.spinner("Building RAG index... This may take a moment..."):
            try:
                # Load data from table
                df = load_table_to_dataframe(st.session_state["mysql_connection"], MYSQL_TABLE)
                
                if df is not None and len(df) > 0:
                    # Build documents
                    docs = build_documents_from_df(df, company_col="client_name")
                    
                    if len(docs) == 0:
                        st.error("❌ No documents could be extracted from the table")
                    else:
                        st.info(f"📝 Extracted {len(docs)} text chunks from {len(df)} records")
                        
                        # Build FAISS index
                        index, vectors, metadata = build_faiss_index(docs, embedding_model)
                        save_index(index, vectors, metadata)
                        
                        # Save to session state
                        st.session_state["faiss_index"] = index
                        st.session_state["vectors"] = vectors
                        st.session_state["metadata"] = metadata
                        st.session_state["docs"] = docs
                        
                        st.success("✅ RAG index built successfully!")
                        st.balloons()
                else:
                    st.error("❌ Could not load data from table")
            except Exception as e:
                st.error(f"❌ Error building index: {e}")

st.markdown("---")


#  for checking





# # Debug: Show session state for schema
# if st.session_state.get("table_schema"):
#     schema_lines = st.session_state["table_schema"].split('\n')
#     # Count lines with column definitions (contain " - ")
#     col_count = len([line for line in schema_lines if ' - ' in line or '  -' in line])
#     st.success(f"✅ Schema in memory: {col_count} columns ready for SQL queries")
    
#     # Show the schema in expander
#     with st.expander("🔍 Debug: View Schema in Memory", expanded=False):
#         st.code(st.session_state["table_schema"], language="text")
#         st.caption("This is what the agent will use for SQL query generation")
# else:
#     st.error("❌ No schema in memory - SQL queries will NOT work!")
#     st.warning("Please check Step 1 above. Schema must be loaded before asking questions.")







# -----------------------------
# STEP 3: Ask Questions (AI Agent Only)
# -----------------------------


st.header("💬 Step 3: Ask Questions with AI Agent")

if st.session_state["faiss_index"] is None:
    st.warning("⚠️ No RAG index available. Please build the index in Step 2 first.")
else:
    if provider_info["provider"] != "none" and api_key_input:
        st.info(f"🎯 AI Agent ready with {len(st.session_state['metadata'])} chunks | 🤖 Using {provider_choice}")
    else:
        st.warning("⚠️ Please configure LLM provider in sidebar to use AI Agent")
    
    # Query input
    query = st.text_area(
        "Ask your question",
        placeholder="Examples:\n• 'Show me insurance case studies' (retrieval)\n• 'Suggest a storyline for insurance presentation' (creative)\n• 'Find healthcare projects and create a comparison' (hybrid)",
        height=100
    )
    
    ask_btn = st.button("🚀 Ask AI Agent", type="primary", use_container_width=True)


# -----------------------------
# AGENT MODE
# -----------------------------
    if ask_btn and query.strip():
        if provider_info["provider"] == "none" or not api_key_input:
            st.error("❌ AI Agent requires an LLM provider. Please select OpenAI or Gemini in the sidebar and provide an API key.")
        else:
            with st.spinner("🤖 AI Agent is thinking and working..."):
                try:
                    def rag_search_wrapper(query_text: str, k: int = 15):
                        """Wrapper for RAG search tool - extracts ONLY client names, returns full text"""
                        index = st.session_state["faiss_index"]
                        metadata = st.session_state["metadata"]
                        docs = st.session_state["docs"]
                        
                        hits = retrieve_topk(index, embedding_model, query_text, metadata, k=k)
                        
                        results = []
                        unique_clients = set()
                        
                        for hit in hits:
                            idx = hit["vector_index"]
                            doc = docs[idx]
                            text = doc["text"]
                            case_id = doc["metadata"].get("case_study_id", "N/A")
                            score = hit["score"]
                            
                            # ONLY extract client name - nothing else!
                            client_name = None
                            
                            # Strategy 1: "Client Name" field
                            client_match = re.search(r'Client Name\s+([^\t\n]+?)(?:\t|\n|$)', text, re.IGNORECASE)
                            if client_match:
                                full_client = client_match.group(1).strip()
                                
                                name_only = re.match(r'^([^\(]+)', full_client)
                                if name_only:
                                    client_name = name_only.group(1).strip()
                            
                            # Strategy 2: "Subsection" field
                            if not client_name:
                                subsection_match = re.search(r'Subsection\s+([^\t\n–-]+)', text, re.IGNORECASE)
                                if subsection_match:
                                    client_name = subsection_match.group(1).strip()
                            
                            # Strategy 3: CLIENT: field (for other formats)
                            if not client_name:
                                client_fallback = re.search(r'CLIENT:\s*([^|\n]+)', text)
                                if client_fallback:
                                    extracted = client_fallback.group(1).strip()
                                    if extracted and extracted.lower() != "unknown":
                                        client_name = extracted
                            
                            # Strategy 4: Metadata fallback
                            if not client_name:
                                meta_company = doc["metadata"].get("company", "")
                                if meta_company and meta_company.lower() != "unknown":
                                    client_name = meta_company
                            
                            # # Last resort
                            # if not client_name:
                            #     client_name = "Unknown Client"
                            
                            unique_clients.add(client_name)
                            
                            # Return client name + FULL RAW TEXT (let LLM extract what's needed)
                            results.append({
                                "company": client_name,
                                "case_study_id": case_id,
                                "text": text,  # FULL text - LLM will extract what user asks for
                                "score": score
                            })
                        
                        # Add summary
                        if results:
                            results[0]["_summary"] = f"Found {len(results)} case studies covering {len(unique_clients)} unique clients"
                        
                        return results
                    
                    
                    # def sql_query_wrapper(question: str):
                    #     """Wrapper for SQL query tool"""
                    #     if not st.session_state.get("table_schema"):
                    #         return "Error: Table schema not available"
                        
                    #     # Generate SQL
                    #     sql_query = generate_sql_query(
                    #         question,
                    #         st.session_state["table_schema"],
                    #         st.session_state.get("sample_data", ""),
                    #         provider_info,
                    #         api_key_input
                    #     )
                        
                    #     if not sql_query:
                    #         return "Error: Could not generate SQL query"
                        
                    #     sql_query = clean_sql_query(sql_query)
                        
                    #     # Execute SQL
                    #     result_df = execute_sql_query(st.session_state["mysql_connection"], sql_query)
                        
                    #     if result_df is None:
                    #         return "Error: SQL query execution failed"
                        
                    #     return f"Query returned {len(result_df)} rows:\n{result_df.to_string()}"
                    
                    
                    
                    def sql_query_wrapper(question: str):
                        """Wrapper for SQL query tool"""
                        # Check if schema is available
                        if "table_schema" not in st.session_state or not st.session_state.get("table_schema"):
                            return "Error: Table schema not available. Schema must be loaded in Step 1 first. Please check Step 1 for schema loading status."
                        
                        schema = st.session_state["table_schema"]
                        sample_data = st.session_state.get("sample_data", "")
                        
                        # Generate SQL query
                        sql_query = generate_sql_query(
                            question,
                            schema,
                            sample_data,
                            provider_info,
                            api_key_input
                        )
                        
                        if not sql_query:
                            return "Error: Could not generate SQL query from the question"
                        
                        sql_query = clean_sql_query(sql_query)
                        
                        # Execute SQL
                        try:
                            result_df = execute_sql_query(st.session_state["mysql_connection"], sql_query)
                            
                            if result_df is None:
                                return "Error: SQL query execution failed"
                            
                            if len(result_df) == 0:
                                return "Query executed successfully but returned no results"
                            
                            return f"Query returned {len(result_df)} rows:\n\n{result_df.to_string()}"
                        except Exception as e:
                            return f"Error executing SQL query: {str(e)}"
                    
                    
                    
                    
                    def creative_gen_wrapper(task: str, context: str = ""):
                        """Wrapper for creative generation tool - MUST use context provided"""
                        
                        if not context or context.strip() == "":
                            return "Error: Creative generation requires context from database. Search database first to get context, then call this tool with that context."
                        
                        prompt = f"""You are creating NEW content based STRICTLY on the provided database context.

                                    TASK: {task}

                                    DATABASE CONTEXT (YOU MUST USE THIS):
                                    {context}

                                    CRITICAL INSTRUCTIONS:
                                    1. Base your response ONLY on the context provided above
                                    2. Do NOT make up information not in the context
                                    3. Do NOT use generic industry knowledge - use OUR data
                                    4. Create NEW content by combining/synthesizing patterns from the context
                                    5. If the context doesn't contain relevant info, say so clearly
                                    6. Include actual client names and details from the context
                                    7. Format your response with clear structure: bullet points, sections, numbered lists
                                    8. DO NOT write long paragraphs - use structured formatting

                                    REMEMBER: Creative means "CREATE BASED ON OUR DATA", not "MAKE UP GENERIC CONTENT"

                                    Now create the requested content:"""
                        
                        if provider_info["provider"] == "openai":
                            return call_openai_chat(
                                "You are a content creator who ONLY uses provided context and never makes up information.", 
                                prompt, 
                                api_key=api_key_input,
                                temperature=0.3  # Slight creativity but controlled
                            )
                        elif provider_info["provider"] == "gemini":
                            return call_gemini_chat(
                                "You are a content creator who ONLY uses provided context and never makes up information.", 
                                prompt, 
                                api_key=api_key_input,
                                temperature=0.3  # Slight creativity but controlled
                            )
                        else:
                            return "Error: No LLM configured"
                    
                    def llm_call_wrapper(system_prompt: str, user_prompt: str):
                        """Wrapper for LLM calls with deterministic output"""
                        if provider_info["provider"] == "openai":
                            return call_openai_chat(system_prompt, user_prompt, api_key=api_key_input, temperature=0.0)
                        elif provider_info["provider"] == "gemini":
                            return call_gemini_chat(system_prompt, user_prompt, api_key=api_key_input, temperature=0.0)
                        else:
                            return "Error: No LLM configured"
                    
                    # Run the agent
                    final_answer, agent_trace = run_agent(
                        user_query=query,
                        rag_search_fn=rag_search_wrapper,
                        sql_query_fn=sql_query_wrapper,
                        creative_gen_fn=creative_gen_wrapper,
                        llm_call_fn=llm_call_wrapper,
                        max_iterations=30
                    )
                    
                    # Display results
                    st.markdown("---")
                    st.markdown("### 🤖 AI Agent Response")
                    
                    # Show final answer prominently
                    st.success("**Answer:**")
                    
                    formatted_answer = final_answer.replace('\\n\\n', '\n\n').replace('\\n', '\n')
                    
                    st.markdown(formatted_answer)
                    
                    # Show agent's thinking process in expander
                    with st.expander("🧠 View Agent's Thinking Process", expanded=False):
                        formatted_trace = format_agent_trace_for_display(agent_trace)
                        st.markdown(formatted_trace)
                
                except Exception as e:
                    st.error(f"❌ Error running agent: {e}")
                    import traceback
                    with st.expander("Error Details"):
                        st.code(traceback.format_exc())
    
    elif ask_btn and not query.strip():
        st.warning("⚠️ Please enter a question")

# Footer
st.markdown("---")
st.caption("🤖 AI Agent RAG System | Powered by Sentence Transformers, FAISS & LLM")