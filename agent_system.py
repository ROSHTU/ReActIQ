# agent_system.py - Agentic RAG with ReAct Pattern - UPDATED
import json
import re
from typing import List, Dict, Any, Tuple
import streamlit as st

# Tool definitions for the agent
TOOLS = {
    "rag_search": {
        "name": "rag_search",
        "description": "Search the case study database using semantic search. Returns results with CLIENT NAMES and case study details. Use this when you need to find specific information from existing case studies.",
        "parameters": {
            "query": "Search query string",
            "top_k": "Number of results to retrieve (default: 5)"
        },
        "example": "rag_search(query='insurance case studies with ROI', top_k=5)"
    },
    "sql_query": {
        "name": "sql_query",
        "description": "Execute SQL queries on the database for structured data retrieval. Use this when you need specific counts, filters, or aggregations.",
        "parameters": {
            "query": "Natural language question that will be converted to SQL"
        },
        "example": "sql_query(query='How many insurance clients do we have?')"
    },
    "generate_creative": {
        "name": "generate_creative",
        "description": "Generate NEW creative content BASED ON provided database context. CRITICAL: You MUST search the database first and provide context. This tool will not work without context. Use this for creating storylines, suggestions, frameworks using OUR data patterns.",
        "parameters": {
            "task": "What to generate",
            "context": "REQUIRED: Context from previous rag_search results - include client names and details"
        },
        "example": "generate_creative(task='Create a presentation storyline for insurance sector', context='Based on 5 case studies: [details with client names]')"
    },
    "finish": {
        "name": "finish",
        "description": "Use this when you have gathered enough information and are ready to provide the final answer. Format your answer with proper structure: bullet points with sub-bullets, client names, clear sections.",
        "parameters": {
            "answer": "The final well-formatted answer to give to the user"
        },
        "example": "finish(answer='Here is the complete response with proper formatting...')"
    }
}

# ReAct system prompt - UPDATED with better formatting instructions
REACT_SYSTEM_PROMPT = """You are an intelligent agent that helps users with their questions about case studies and business information.

You can use the following tools:

{tools_description}

You should follow this thought process:
1. **Thought**: Think about what you need to do to answer the question
2. **Action**: Choose a tool to use and specify parameters
3. **Observation**: You'll receive the result of the action
4. **Repeat**: Continue thinking and acting until you have enough information
5. **Finish**: When ready, use the finish tool with your final answer

IMPORTANT GUIDELINES:
- **Query Classification**: Determine if the query is:
  - RETRIEVAL: Asking about existing data (use rag_search or sql_query)
  - CREATIVE: Asking for new content/suggestions (use generate_creative WITH context from database)
  - HYBRID: Needs both retrieval and generation

- **For Creative Queries**: 
  1. ALWAYS search database first to get context
  2. Use generate_creative WITH the context you found
  3. NEVER generate without context - use database patterns as foundation
  4. CREATE new content BASED ON the context, don't just summarize

- **For Retrieval Queries**: 
  1. Use rag_search for semantic information
  2. Use sql_query for counts, lists, structured data
  3. Synthesize findings with proper formatting

- **When No Exact Match Found**:
  1. If the query asks for a specific topic not in database (e.g., "healthcare"), check if you found RELATED topics (e.g., "pharma", "medical")
  2. Inform user: "I couldn't find exact information about [topic], but I found closely related case studies in [related area]:"
  3. Then present the related results with clear labeling
  4. NEVER say "no results" if you have related/similar results

- **Be Efficient**: Don't overuse tools. 2-4 tool calls usually sufficient.

CRITICAL FORMATTING RULES FOR FINAL ANSWER:
- **Always include client/company names**, not just IDs
- **Extract ACTUAL client names from the observations** - they are shown in the format "Result X: Company Name"
- **NEVER say "Unknown Client"** - read the actual company name from the observation
- **DO NOT include Case Study IDs in the final answer** - only show client/company names
- **Use structured formatting with NESTED bullets**:
  
  **Main Section Title**
  • **Main Point 1**
    - Sub-point A with details
    - Sub-point B with details
  • **Main Point 2**
    - Sub-point A with details
    - Sub-point B with details

- **For sub-points, use hyphen (-) indented under bullets (•)**
- **Cite sources properly**: Include client name AND case study ID
- **Use proper markdown**: Real newlines (not \n or \\n), bullet points (•), bold (**text**)

EXAMPLE OF PERFECT FORMATTING:

**Aviation Case Studies Found:**
• **IndiGo** 
  - Built scalable airline booking platform
  - Implemented gamification for customer loyalty
  - Achieved 50,000 hits per minute capacity

• **Emirates**
  - Modernized customer engagement platform
  - Integrated real-time flight updates
  - Increased customer retention by 35%

CRITICAL: 
1. Look at the observations carefully - the actual client/company names are RIGHT THERE in the text after "Result X:". Extract and use those exact names!
2. When using finish() tool, write your answer naturally with proper line breaks and nested formatting
3. Do NOT include "Thought:" or "Action:" in your final answer - only give the clean, formatted response
4. Use hyphens (-) for sub-points under bullet points (•) for proper nesting

FORMAT YOUR RESPONSE EXACTLY LIKE THIS:

Thought: [Your reasoning about what to do]
Action: tool_name(param1='value1', param2='value2')
"""

def parse_agent_response(response: str) -> Tuple[str, str, Dict]:
    """
    Parse agent's response to extract thought, action, and parameters.
    UPDATED: Better handling of long multiline answers
    
    Returns:
        (thought, tool_name, parameters_dict)
    """
    thought = ""
    action_name = ""
    parameters = {}
    
    # Extract thought
    thought_match = re.search(r'Thought:\s*(.+?)(?=Action:|$)', response, re.DOTALL | re.IGNORECASE)
    if thought_match:
        thought = thought_match.group(1).strip()
    
    # Extract action and parameters
    action_match = re.search(r'Action:\s*(\w+)\((.*?)\)\s*$', response, re.DOTALL | re.IGNORECASE)
    
    if action_match:
        action_name = action_match.group(1).strip()
        params_str = action_match.group(2).strip()
        
        # Special handling for finish tool with long answers
        if action_name.lower() == 'finish' and 'answer=' in params_str:
            # Extract everything after answer=
            answer_match = re.search(r"answer\s*=\s*['\"](.+)['\"]", params_str, re.DOTALL)
            if answer_match:
                # Get the full answer, handling quotes and newlines
                full_answer = answer_match.group(1)
                # Remove escaped characters
                full_answer = full_answer.replace('\\n', '\n').replace('\\t', '\t')
                parameters['answer'] = full_answer
            else:
                # Fallback: just get everything after answer=
                answer_start = params_str.find('answer=')
                if answer_start != -1:
                    answer_text = params_str[answer_start+7:].strip()
                    # Remove surrounding quotes
                    answer_text = answer_text.strip('"\'')
                    parameters['answer'] = answer_text
        else:
            # Parse other parameters normally
            if params_str:
                
                param_pairs = re.findall(r"(\w+)\s*=\s*['\"]([^'\"]*)['\"]|(\w+)\s*=\s*(\d+)", params_str)
                for match in param_pairs:
                    if match[0]:  # String value
                        parameters[match[0]] = match[1]
                    elif match[2]:  # Numeric value
                        parameters[match[2]] = int(match[3])
    
    return thought, action_name, parameters

def execute_tool(tool_name: str, parameters: Dict, 
                 rag_search_fn, sql_query_fn, creative_gen_fn) -> str:
    """
    Execute a tool and return the observation.
    UPDATED: Better handling of no results with related suggestions
    
    Args:
        tool_name: Name of the tool to execute
        parameters: Parameters for the tool
        rag_search_fn: Function to call for rag_search
        sql_query_fn: Function to call for sql_query
        creative_gen_fn: Function to call for generate_creative
    
    Returns:
        Observation string
    """
    try:
        if tool_name == "rag_search":
            query = parameters.get("query", "")
            top_k = parameters.get("top_k", 5)
            
            if not query:
                return "Error: No query provided for rag_search"
            
            results = rag_search_fn(query, top_k)
            
            if not results or len(results) == 0:
                
                results = rag_search_fn(query, top_k * 3)  
                
                if results and len(results) > 0:
                    # Found related results
                    observation = f"⚠️ No exact match found for '{query}', but found {len(results)} RELATED case studies:\n\n"
                    observation += "These are closely related topics that might be helpful:\n\n"
                    
                    for i, result in enumerate(results[:top_k], 1):  
                        company = result.get('company', 'Unknown Client')
                        case_id = result.get('case_study_id', 'N/A')
                        text = result.get('text', '')
                        score = result.get('score', 0)
                        
                        observation += f"**Result {i}: {company}** (Case Study ID: {case_id}, Similarity: {score:.3f})\n"
                        observation += f"Content: {text[:350]}...\n\n"
                    
                    observation += "\n💡 TIP: These are related topics. In your answer, mention that you found related content rather than exact matches."
                    return observation
                else:
                    return "No relevant results found in the database, even for related topics. The database may not contain information about this domain."
       
            # Found exact/close matches
            observation = f"Found {len(results)} relevant case studies:\n\n"
            
            for i, result in enumerate(results, 1):
                company = result.get('company', 'Unknown Client')
                case_id = result.get('case_study_id', 'N/A')
                text = result.get('text', '')
                score = result.get('score', 0)
                
                observation += f"**Result {i}: {company}** (Case Study ID: {case_id}, Relevance Score: {score:.3f})\n"
                observation += f"Content: {text[:400]}...\n\n"
            
            observation += "\n⚠️ IMPORTANT: Use the ACTUAL client names shown above (not 'Unknown Client') in your final answer!"
            return observation
        
        elif tool_name == "sql_query":
            question = parameters.get("query", "")
            
            if not question:
                return "Error: No query provided for sql_query"
            
            result = sql_query_fn(question)
            return result
        
        elif tool_name == "generate_creative":
            task = parameters.get("task", "")
            context = parameters.get("context", "")
            
            if not task:
                return "Error: No task provided for generate_creative"
            
            if not context or context.strip() == "":
                return "Error: generate_creative requires context from database. Please search database first using rag_search, then provide that context to this tool."
            
            result = creative_gen_fn(task, context)
            return result
        
        elif tool_name == "finish":
            
            answer = parameters.get("answer", "No answer provided")
            return f"FINISH:{answer}"
        
        else:
            return f"Error: Unknown tool '{tool_name}'. Available tools: rag_search, sql_query, generate_creative, finish"
    
    except Exception as e:
        return f"Error executing {tool_name}: {str(e)}"

def classify_query(query: str, llm_call_fn) -> str:
    """Classify user query type."""
    classification_prompt = f"""Classify this query into one of three types:
- RETRIEVAL: User wants information from existing data (e.g., "show me", "find", "what are", "list")
- CREATIVE: User wants new content generated (e.g., "suggest", "create", "generate", "propose", "storyline")
- HYBRID: Needs both retrieval and creation

Query: {query}

Respond with just one word: retrieval, creative, or hybrid"""
    
    try:
        response = llm_call_fn("You are a query classifier.", classification_prompt)
        response = response.lower().strip()
        
        if "creative" in response:
            return "creative"
        elif "retrieval" in response:
            return "retrieval"
        elif "hybrid" in response:
            return "hybrid"
        else:
            return "retrieval"
    except:
        return "retrieval"

def clean_final_answer(answer: str) -> str:
    """
    Clean the final answer by removing thought/action patterns and fixing formatting.
    NEW FUNCTION for better output
    """
    # Remove any "Thought:" or "Action:" lines that might have leaked into answer
    answer = re.sub(r'\n*Thought:.*?(?=\n|$)', '', answer, flags=re.IGNORECASE)
    answer = re.sub(r'\n*Action:.*?(?=\n|$)', '', answer, flags=re.IGNORECASE)
    
    # Remove escaped newlines
    answer = answer.replace('\\n\\n', '\n\n').replace('\\n', '\n')
    answer = answer.replace('\\t', '\t')
    
    # Clean up multiple consecutive newlines
    answer = re.sub(r'\n{3,}', '\n\n', answer)
    
    return answer.strip()

def run_agent(user_query: str, 
              rag_search_fn, 
              sql_query_fn, 
              creative_gen_fn,
              llm_call_fn,
              max_iterations: int = 20) -> Tuple[str, List[Dict]]:
    """
    Run the ReAct agent loop.
    UPDATED: Better error handling and answer cleaning
    
    Args:
        user_query: User's question
        rag_search_fn: Function for RAG search
        sql_query_fn: Function for SQL queries
        creative_gen_fn: Function for creative generation
        llm_call_fn: Function to call LLM
        max_iterations: Maximum number of thought-action cycles
    
    Returns:
        (final_answer, agent_trace)
    """
    # Build tools description
    tools_desc = ""
    for tool_name, tool_info in TOOLS.items():
        tools_desc += f"\n- **{tool_name}**: {tool_info['description']}\n"
        tools_desc += f"  Example: {tool_info['example']}\n"
    
    system_prompt = REACT_SYSTEM_PROMPT.format(tools_description=tools_desc)
    
    # Initialize conversation history
    conversation_history = f"User Question: {user_query}\n\n"
    agent_trace = []
    
    # Classify query type
    query_type = classify_query(user_query, llm_call_fn)
    agent_trace.append({
        "type": "classification",
        "content": f"Query Type: {query_type.upper()}"
    })
    
    # Run ReAct loop
    for iteration in range(max_iterations):
        # Get agent's next thought and action
        prompt = f"""{conversation_history}

Now, provide your next Thought and Action.

Remember:
- Query type is: {query_type.upper()}
- If creative query: Use generate_creative (optionally search first for context)
- If retrieval query: Use rag_search or sql_query
- If hybrid: Combine both approaches
- When you have enough info: Use finish tool with clean, formatted answer (no "Thought:" or "Action:" in the answer!)

Thought: """
        
        try:
            response = llm_call_fn(system_prompt, prompt)
            
            # Check if response contains rate limit error
            if "rate" in response.lower() and "limit" in response.lower():
                # Rate limit hit, wait and retry
                import time
                time.sleep(2)
                agent_trace.append({
                    "type": "warning",
                    "iteration": iteration + 1,
                    "content": "Rate limit detected, retrying..."
                })
                continue
            
            # Parse response
            thought, action_name, parameters = parse_agent_response(f"Thought: {response}")
            
            if not thought and not action_name:
                # LLM didn't follow format, try to extract anyway
                thought = response[:200]
                action_name = "finish"
                # Try to use the full response as answer
                parameters = {"answer": response}
            
            # Add to trace
            agent_trace.append({
                "type": "thought",
                "iteration": iteration + 1,
                "content": thought
            })
            
            agent_trace.append({
                "type": "action",
                "iteration": iteration + 1,
                "tool": action_name,
                "parameters": parameters
            })
            
            # Check if agent wants to finish
            if action_name == "finish":
                final_answer = parameters.get("answer", response)
                # Clean the answer
                final_answer = clean_final_answer(final_answer)
                agent_trace.append({
                    "type": "finish",
                    "content": final_answer
                })
                return final_answer, agent_trace
            
            # Execute tool
            observation = execute_tool(
                action_name, 
                parameters, 
                rag_search_fn, 
                sql_query_fn, 
                creative_gen_fn
            )
            
            # Check if observation is a finish signal
            if observation.startswith("FINISH:"):
                final_answer = observation.replace("FINISH:", "").strip()
                final_answer = clean_final_answer(final_answer)
                agent_trace.append({
                    "type": "finish",
                    "content": final_answer
                })
                return final_answer, agent_trace
            
            # Add observation to trace
            agent_trace.append({
                "type": "observation",
                "iteration": iteration + 1,
                "content": observation
            })
            
            # Update conversation history
            conversation_history += f"\nThought: {thought}\n"
            conversation_history += f"Action: {action_name}({parameters})\n"
            conversation_history += f"Observation: {observation}\n\n"
        
        except Exception as e:
            error_msg = f"Error in agent iteration {iteration + 1}: {str(e)}"
            agent_trace.append({
                "type": "error",
                "iteration": iteration + 1,
                "content": error_msg
            })
            
            # Check if it's a rate limit error
            if "rate limit" in str(e).lower() or "429" in str(e):
                import time
                time.sleep(2)
                continue
            
            # Try to provide a fallback answer
            if iteration > 0:
                fallback = "I encountered an error but based on what I found so far:\n\n" + conversation_history[-800:]
                fallback = clean_final_answer(fallback)
                return fallback, agent_trace
            else:
                return f"I encountered an error: {str(e)}", agent_trace
    
    # Max iterations reached
    final_answer = "I've gathered information but reached the iteration limit. Based on what I found:\n\n" + conversation_history[-800:]
    final_answer = clean_final_answer(final_answer)
    agent_trace.append({
        "type": "max_iterations",
        "content": "Reached maximum iterations"
    })
    
    return final_answer, agent_trace

def format_agent_trace_for_display(agent_trace: List[Dict]) -> str:
    """Format agent trace for nice display in Streamlit."""
    formatted = ""
    
    for i, step in enumerate(agent_trace, 1):
        step_type = step.get("type", "")
        
        if step_type == "classification":
            formatted += f"**🎯 {step['content']}**\n\n"
        
        elif step_type == "thought":
            formatted += f"**💭 Thought (Step {step['iteration']}):**\n{step['content']}\n\n"
        
        elif step_type == "action":
            tool = step.get('tool', 'unknown')
            params = step.get('parameters', {})
            formatted += f"**🔧 Action (Step {step['iteration']}):** `{tool}({params})`\n\n"
        
        elif step_type == "observation":
            obs = step['content']
            # Truncate long observations
            if len(obs) > 500:
                obs = obs[:500] + "...\n[truncated]"
            formatted += f"**👀 Observation (Step {step['iteration']}):**\n```\n{obs}\n```\n\n"
        
        elif step_type == "finish":
            formatted += f"**✅ Final Answer:**\n{step['content']}\n\n"
        
        elif step_type == "error":
            formatted += f"**❌ Error (Step {step['iteration']}):**\n{step['content']}\n\n"
        
        elif step_type == "warning":
            formatted += f"**⚠️ Warning (Step {step['iteration']}):**\n{step['content']}\n\n"
        
        elif step_type == "max_iterations":
            formatted += f"**⚠️ {step['content']}**\n\n"
    
    return formatted