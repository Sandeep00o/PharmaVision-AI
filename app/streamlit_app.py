"""
Streamlit Web Interface for PharmaVision AI.

Run with: streamlit run app/streamlit_app.py
"""

import os
import sys
from pathlib import Path
import streamlit as st
import shutil
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# 1. PAGE CONFIGURATION (MUST BE FIRST)
st.set_page_config(
    page_title="PharmaVision AI",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 2. ADD PROJECT ROOT TO PATH
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Constants
CACHE_DIR = project_root / "data" / "vector_store_cache"

# 3. RENDER BASIC UI IMMEDIATELY
st.title("💊 PharmaVision AI")
st.markdown("**Production-Grade Drug-Drug Interaction Intelligence Platform**")
st.markdown("---")

# 4. INITIALIZE CACHED RESOURCES

@st.cache_resource(show_spinner="Loading Dataset...")
def load_cached_data():
    """Load and cache the dataset."""
    try:
        from ingestion.load_data import load_ddi_dataset
        data_file = project_root / "data" / "cleaned" / "combined_ddi_dataset.csv"
        if not data_file.exists():
            st.error(f"❌ Sample dataset not found at: {data_file}")
            return None
        return load_ddi_dataset(data_file, source_name="web_dataset")
    except Exception as e:
        st.error(f"❌ Error loading data: {e}")
        return None

@st.cache_resource(show_spinner="Building Knowledge Graph...")
def build_cached_graph(_interactions):
    """Build and cache the Knowledge Graph."""
    if _interactions is None:
        return None
    try:
        from graph.build_graph import build_ddi_graph
        return build_ddi_graph(_interactions)
    except Exception as e:
        st.error(f"❌ Error building graph: {e}")
        return None

@st.cache_resource(show_spinner="Loading Knowledge Base...")
def load_or_build_vector_store(_graph, force_rebuild=False):
    """
    Load Vector Store from disk if available, otherwise build from scratch.
    
    Args:
        _graph: The Knowledge Graph (needed for build).
        force_rebuild: If True, ignores disk cache and rebuilds.
        
    Returns:
        VectorStore instance.
    """
    if _graph is None:
        return None
    
    try:
        from rag.retrieval import build_vector_store, VectorStore
        
        # 1. Try to load from disk
        if not force_rebuild and CACHE_DIR.exists() and (CACHE_DIR / "chunks.pkl").exists():
            try:
                # st.info("Loading Knowledge Base from disk...")
                return VectorStore.load(CACHE_DIR)
            except Exception as e:
                st.warning(f"⚠️ Failed to load cached Vector Store: {e}. Rebuilding...")
        
        # 2. Build from scratch
        # st.info("Building Knowledge Base (this may take a minute)...")
        store = build_vector_store(_graph)
        
        # 3. Save to disk
        if store:
            store.save(CACHE_DIR)
            # st.success("✅ Knowledge Base saved to disk for faster future loads.")
            
        return store
        
    except Exception as e:
        st.error(f"❌ Error initializing Knowledge Base: {e}")
        return None

@st.cache_resource(show_spinner="Initializing LLM...")
def load_cached_llm(api_key, provider="openai", model_name="gpt-3.5-turbo"):
    """Initialize and cache the LLM Reasoner."""
    if not api_key:
        return None
    try:
        from llm.reasoning import LLMReasoner
        return LLMReasoner(model_name=model_name, temperature=0.3, api_key=api_key, provider=provider)
    except Exception as e:
        st.warning(f"⚠️ LLM not available: {e}")
        return None

@st.cache_resource
def load_cached_guardrails():
    """Initialize and cache Guardrails."""
    # Force reload of module to pick up class changes
    try:
        import guardrails.safety
        import guardrails.integration
        import importlib
        importlib.reload(guardrails.safety)
        importlib.reload(guardrails.integration)
        from guardrails.safety import SafetyGuardrails
        return SafetyGuardrails()
    except Exception as e:
        st.error(f"❌ Error initializing guardrails: {e}")
        return None

def initialize_session_state(force_rebuild=False):
    """Ensure session state is populated from cached resources."""
    
    # CLEAR CACHES on first run after update (Hack for hot-reloading)
    if "v2_update_cleared" not in st.session_state:
        load_cached_llm.clear()
        load_cached_guardrails.clear()
        st.session_state.v2_update_cleared = True
    
    # 1. Load Data
    if "data" not in st.session_state or force_rebuild:
        st.session_state.data = load_cached_data()

    # 2. Build Graph
    if "graph" not in st.session_state or force_rebuild:
        st.session_state.graph = build_cached_graph(st.session_state.data)

    # 3. Build Vector Store (Persistent)
    if "vector_store" not in st.session_state or force_rebuild:
        # Clear st.cache_resource for this specific function if forcing rebuild
        if force_rebuild:
            load_or_build_vector_store.clear()
            
        st.session_state.vector_store = load_or_build_vector_store(
            st.session_state.graph, 
            force_rebuild=force_rebuild
        )

    # 4. Initialize Guardrails
    if "guardrails" not in st.session_state:
        st.session_state.guardrails = load_cached_guardrails()
    
    # 5. Initialize LLM (only if key is present)
    # This is now handled dynamically in the sidebar based on selection
    if "llm_reasoner" not in st.session_state:
        st.session_state.llm_reasoner = None

    st.session_state.initialized = True

# Run initialization
if "force_rebuild" not in st.session_state:
    st.session_state.force_rebuild = False

initialize_session_state(force_rebuild=st.session_state.force_rebuild)
# Reset force flag
st.session_state.force_rebuild = False


# 5. SIDEBAR
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/pill.png", width=60)
    st.title("PharmaVision")
    
    st.subheader("AI Configuration")
    
    # Provider Selection
    provider = st.selectbox(
        "Model Provider", 
        ["OpenAI (GPT-3.5)", "Google Gemini (1.5 Flash)"],
        index=0
    )
    
    api_key = None
    
    if "OpenAI" in provider:
        api_key_env = os.getenv("OPENAI_API_KEY")
        if not api_key_env:
            api_key = st.text_input("OpenAI API Key", type="password", help="Sk-...")
        else:
            api_key = api_key_env
            st.caption("✅ Key loaded from environment")
            
        # Initialize/Update LLM
        if api_key:
             os.environ["OPENAI_API_KEY"] = api_key
             st.session_state.llm_reasoner = load_cached_llm(api_key, "openai", "gpt-3.5-turbo")

    elif "Gemini" in provider:
        api_key_env = os.getenv("GOOGLE_API_KEY")
        if not api_key_env:
            api_key = st.text_input("Google Gemini API Key", type="password", help="AIzam...")
        else:
            api_key = api_key_env
            st.caption("✅ Key loaded from environment")
            
        # Allow custom model name
        model_name = st.text_input("Gemini Model Name", value="gemini-2.0-flash", help="e.g., gemini-2.0-flash, gemini-1.5-pro")
            
        # Initialize/Update LLM
        if api_key:
             os.environ["GOOGLE_API_KEY"] = api_key
             st.session_state.llm_reasoner = load_cached_llm(api_key, "google", model_name)

    if st.session_state.llm_reasoner:
        st.success("🤖 AI Reasoner Active")
    else:
        st.warning("⚠️ LLM Key Missing")

    st.markdown("---")
    
    # Advanced Options (Hidden by default to keep UI clean)
    with st.expander("⚙️ Advanced Settings"):
        st.caption("System Management")
        if st.button("🔄 Rebuild Knowledge Base"):
            st.session_state.force_rebuild = True
            load_cached_llm.clear()
            load_cached_guardrails.clear()
            st.rerun()
            
        if st.session_state.initialized:
             if st.session_state.vector_store:
                 n_chunks = len(st.session_state.vector_store.chunks)
                 st.info(f"📚 {n_chunks} chunks loaded")
                 if n_chunks == 0:
                     st.error("⚠️ Store is empty!")
             else:
                 st.error("❌ Vector Store is None")
                 
             if st.session_state.graph:
                 st.caption(f"🕸Graph: {len(st.session_state.graph.graph.nodes)} nodes")
             else:
                 st.error("❌ Graph is None")
                 
             # Debug Search
             test_query = st.text_input("Test Knowledge Base", placeholder="Type a drug name...")
             if test_query and st.session_state.vector_store:
                 try:
                     results = st.session_state.vector_store.search(test_query, k=1)
                     if results:
                         st.success(f"✅ Found: {results[0][0].text[:50]}...")
                     else:
                         st.error("❌ No results found for test query")
                 except Exception as e:
                     st.error(f"❌ Search Error: {e}")
                     
        else:
            st.warning("System initializing...")

    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #666;'>
        <small>PharmaVision AI v2.0</small>
        </div>
        """, 
        unsafe_allow_html=True
    )

# 7. MAIN INTERFACE
tab1, tab2 = st.tabs(["🔍 Interaction Check", "❓ Clinical Query"])

# --- TAB 1: DRUG INTERACTION ANALYSIS ---
with tab1:
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Patient Input")
        drugs_input = st.text_area(
            "Medication List",
            placeholder="e.g., Warfarin, Aspirin, Ibuprofen\n(Enter one per line or comma separated)",
            height=150,
            help="List all drugs the patient is currently taking."
        )
        symptoms_input = st.text_area(
            "Current Symptoms (Optional)", 
            placeholder="e.g., Bleeding gums, dizziness",
            height=100
        )
        
        analyze_btn = st.button("🚀 Analyze Risks", type="primary", use_container_width=True)

    with col2:
        if analyze_btn:
             if not st.session_state.initialized:
                  st.info("⏳ System is starting up, please wait...")
             elif not drugs_input:
                st.warning("👉 Please enter at least two medications to check for interactions.")
             else:
                try:
                    # Manual Inline Logic for clarity in single file
                    from guardrails.integration import safe_explain_drug_interaction
                    
                    # Parse drugs
                    drugs_list = [d.strip() for d in drugs_input.replace("\n", ",").split(",") if d.strip()]
                    
                    if len(drugs_list) < 2:
                        st.warning("⚠️ Please enter at least two drugs.")
                    else:
                        with st.spinner("🔍 Scanning Knowledge Graph & Clinical Literature..."):
                            import itertools
                            
                            # 1. Identify all pairs
                            pairs = list(itertools.combinations(drugs_list, 2))
                            ranked_results = []
                            
                            # 2. Fast Graph Scan
                            for d1, d2 in pairs:
                                severity = "Unknown"
                                interaction_type = "Potential"
                                
                                d1_san, d2_san = " ".join(d1.upper().split()), " ".join(d2.upper().split())
                                if st.session_state.graph and st.session_state.graph.graph.has_edge(d1_san, d2_san):
                                    edge = st.session_state.graph.graph.get_edge_data(d1_san, d2_san)
                                    severity = edge.get("severity", "Unknown")
                                    interaction_type = edge.get("interaction_type", "Unknown")
                                
                                # Priority Score
                                score = 0
                                if severity.upper() == "CONTRAINDICATED": score = 5
                                elif severity.upper() == "MAJOR": score = 4
                                elif severity.upper() == "MODERATE": score = 3
                                elif severity.upper() == "MINOR": score = 2
                                
                                ranked_results.append({
                                    "d1": d1, "d2": d2, 
                                    "sev": severity, "type": interaction_type, 
                                    "score": score
                                })
                            
                            # Sort by risk
                            ranked_results.sort(key=lambda x: x["score"], reverse=True)
                            
                            if not ranked_results:
                                st.success(f"✅ No known interactions found between {', '.join(drugs_list)}.")
                            else:
                                # Show Top Risk
                                top = ranked_results[0]
                                st.subheader(f"⚠️ Primary Alert: {top['d1']} + {top['d2']}")
                                
                                # AI Explanation
                                if st.session_state.llm_reasoner:
                                    # --- DEBUG & EXPLANATION ---
                                    # We need to define explanation here
                                    try:
                                        normalized_symptoms = symptoms_input.strip() if symptoms_input and symptoms_input.strip() else "None reported"
                                        explanation = safe_explain_drug_interaction(
                                            top['d1'], top['d2'],
                                            st.session_state.vector_store,
                                            st.session_state.llm_reasoner,
                                            graph=st.session_state.graph,
                                            symptoms=normalized_symptoms,
                                            guardrails=st.session_state.guardrails
                                        )
                                    except Exception as e:
                                        st.error(f"Explanation Error: {e}")
                                        explanation = None

                                    if explanation:
                                        if explanation.recommendation:
                                            st.info(f"**Recommendation:** {explanation.recommendation}")
                                        
                                        st.markdown(explanation.explanation_text)
                                        
                                        # NEW: Duration (Safe Access)
                                        est_duration = getattr(explanation, "estimated_duration", None)
                                        if est_duration:
                                            st.info(f"**⏱ Estimated Duration:** {est_duration}")
                                        
                                        if explanation.clinical_effect:
                                            st.warning(f"**Potential Effect:** {explanation.clinical_effect}")

                                else:
                                    st.error("AI Reasoner unavailable. Showing raw database entry.")
                                    st.write(top)

                                # Show Secondary Risks
                                if len(ranked_results) > 1:
                                    st.divider()
                                    st.markdown("#### 📉 Other Interactions")
                                    for item in ranked_results[1:]:
                                        with st.expander(f"{item['d1']} + {item['d2']} - {item['sev']}"):
                                            st.write(f"**Type:** {item['type']}")

                except Exception as e:
                    st.error(f"Analysis Failed: {e}")
        else:
             # Idle state
             st.info("👈 Enter medications and click 'Analyze Risks' to begin.")

# --- TAB 2: GENERAL QUERY ---
with tab2:
    st.subheader("Ask the Clinical Assistant")
    query = st.text_input("Question", placeholder="e.g., 'What are the side effects of mixing alcohol and antibiotics?'")
    
    if st.button("Ask AI", type="primary"):
        if not st.session_state.initialized:
            st.warning("System initializing...")
        elif not query:
            st.warning("Please enter a question.")
        else:
            try:
                from guardrails.integration import safe_generate_ddi_explanation
                with st.spinner("Searching medical database..."):
                    if st.session_state.llm_reasoner:
                        res = safe_generate_ddi_explanation(
                            query,
                            st.session_state.vector_store,
                            st.session_state.llm_reasoner,
                            st.session_state.guardrails
                        )
                        st.markdown("### Answer")
                        st.markdown(res.explanation_text)
                        
                        if res.source_trace.get("num_sources", 0) > 0:
                            with st.expander("📚 Source References"):
                                for src in res.source_trace["sources"]:
                                    st.caption(f"- {src.get('source', 'Unknown Local Source')}")
                    else:
                        st.error("LLM Service Unavailable. Please check API Key.")
            except Exception as e:
                st.error(f"Error: {e}")


