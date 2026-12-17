from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.api.routes import router as api_router
import logging
from contextlib import asynccontextmanager
from pathlib import Path
import os
from dotenv import load_dotenv

# Import Project Modules
from ingestion.load_data import load_ddi_dataset
from graph.build_graph import build_ddi_graph
from rag.retrieval import build_vector_store, VectorStore
from llm.reasoning import LLMReasoner
from guardrails.safety import SafetyGuardrails

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load Resources
    logger.info("Initializing PharmaVision AI Backend...")
    
    project_root = Path(__file__).resolve().parent.parent
    
    # 1. Load Data
    data_file = project_root / "data" / "cleaned" / "combined_ddi_dataset.csv"
    if not data_file.exists():
        logger.warning(f"Dataset not found at {data_file}. Using synthesized fallback if available.")
        # Fallback logic or empty list
        interactions = []
    else:
        interactions = load_ddi_dataset(data_file, source_name="backend_dataset")
        logger.info(f"Loaded {len(interactions)} interactions")

    app.state.data = interactions

    # 2. Build Graph
    app.state.graph = build_ddi_graph(interactions) if interactions else None
    logger.info("Graph built")

    # 3. Vector Store
    cache_dir = project_root / "data" / "vector_store_cache"
    if cache_dir.exists() and (cache_dir / "chunks.pkl").exists():
        try:
             app.state.vector_store = VectorStore.load(cache_dir)
             logger.info("Vector Store loaded from disk")
        except Exception as e:
             logger.error(f"Failed to load vector store: {e}")
             app.state.vector_store = None
    else:
        if app.state.graph:
             app.state.vector_store = build_vector_store(app.state.graph)
             # Optionally save
        else:
             app.state.vector_store = None

    # 4. Guardrails
    app.state.guardrails = SafetyGuardrails()

    # 5. LLM
    # Try getting key from env
    completion_model = "gpt-3.5-turbo"
    provider = "openai"
    api_key = os.getenv("OPENAI_API_KEY")
    
    if not api_key:
         api_key = os.getenv("GOOGLE_API_KEY")
         provider = "google"
         completion_model = "gemini-2.0-flash"
    
    if api_key:
        try:
            app.state.llm_reasoner = LLMReasoner(
                model_name=completion_model, 
                temperature=0.3, 
                api_key=api_key, 
                provider=provider
            )
            logger.info(f"LLM initialized with provider: {provider}")
        except Exception as e:
            logger.error(f"LLM initialization failed: {e}")
            app.state.llm_reasoner = None
    else:
        logger.warning("No API Key found. LLM features disabled.")
        app.state.llm_reasoner = None
        
    yield
    
    # Shutdown logic (if any)
    logger.info("Shutting down...")

app = FastAPI(
    title="PharmaVision AI API",
    description="Backend API for PharmaVision AI Drug Interaction Analysis",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS
origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(api_router, prefix="/api")

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "PharmaVision AI Backend"}
