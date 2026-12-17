
import logging
import os
from typing import List, Dict, Any, Optional
from neo4j import GraphDatabase, Driver

logger = logging.getLogger(__name__)

class Neo4jClient:
    """
    Client for interacting with Neo4j database.
    """
    
    def __init__(self, uri: str, auth: tuple):
        """
        Initialize Neo4j connection.
        
        Args:
           uri: Connection URI (e.g. bolt://localhost:7687)
           auth: Tuple of (username, password)
        """
        self.driver: Driver = GraphDatabase.driver(uri, auth=auth)
        self.verify_connection()
        
    def close(self):
        """Close the driver connection."""
        if self.driver:
            self.driver.close()
            
    def verify_connection(self):
        """Verify connectivity to the database."""
        try:
            self.driver.verify_connectivity()
            logger.info("Successfully connected to Neo4j")
        except Exception as e:
            logger.error(f"Failed to connect to Neo4j: {e}")
            raise

    def query(self, query: str, parameters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Execute a Cypher query and return results as a list of dictionaries.
        
        Args:
            query: Cypher query string.
            parameters: Dictionary of query parameters.
            
        Returns:
            List of dictionaries representing the records.
        """
        with self.driver.session() as session:
            result = session.run(query, parameters or {})
            return [record.data() for record in result]

    def simple_query(self, query: str, parameters: Optional[Dict[str, Any]] = None):
         """Execute a query without expecting a return value (e.g. constraints)."""
         with self.driver.session() as session:
             session.run(query, parameters or {})

    def bulk_ingest_interactions(self, interactions: List[Any], batch_size: int = 1000):
        """
        Ingest a list of DrugInteraction objects into Neo4j efficiently.
        
        Args:
            interactions: List of DrugInteraction objects.
            batch_size: Number of records per transaction.
        """
        logger.info(f"Starting bulk ingestion of {len(interactions)} interactions into Neo4j...")
        
        # 1. Create Constraints (Idempotent)
        self.simple_query("CREATE CONSTRAINT IF NOT EXISTS FOR (d:Drug) REQUIRE d.name IS UNIQUE")
        
        # 2. Prepare Data for Batching
        # Convert objects to dictionaries
        data = [
            {
                "drug1": i.drug1_name.upper().strip(), 
                "drug2": i.drug2_name.upper().strip(), 
                "severity": str(i.severity),
                "interaction_type": str(i.interaction_type),
                "mechanism": i.mechanism or "",
                "clinical_effect": i.clinical_effect or "",
                "recommendation": i.recommendation or "",
                "source": i.source or ""
            } 
            for i in interactions
        ]
        
        # 3. Batch Insert
        query = """
        UNWIND $batch AS row
        MERGE (d1:Drug {name: row.drug1})
        MERGE (d2:Drug {name: row.drug2})
        MERGE (d1)-[r:INTERACTS_WITH]->(d2)
        SET r.severity = row.severity,
            r.interaction_type = row.interaction_type,
            r.mechanism = row.mechanism,
            r.clinical_effect = row.clinical_effect,
            r.recommendation = row.recommendation,
            r.source = row.source
        """
        
        total = len(data)
        for i in range(0, total, batch_size):
            batch = data[i : i + batch_size]
            with self.driver.session() as session:
                session.run(query, batch=batch)
            logger.info(f"Ingested batch {i // batch_size + 1}/{total // batch_size + 1}")
            
        logger.info("Bulk ingestion complete.")

    def get_neighbors(self, drug_name: str) -> List[Dict]:
        """Get all interacting drugs for a given drug."""
        query = """
        MATCH (d:Drug {name: $name})-[r:INTERACTS_WITH]-(neighbor)
        RETURN neighbor.name as drug2, 
               properties(r) as edge_data
        """
        # We process this to match the format expected by the app (flattened dict)
        records = self.query(query, {"name": drug_name.upper().strip()})
        
        results = []
        for rec in records:
            data = rec["edge_data"]
            data["drug1"] = drug_name.upper().strip()
            data["drug2"] = rec["drug2"]
            results.append(data)
            
        return results

    def get_interaction(self, drug1: str, drug2: str) -> Optional[Dict]:
        """Get interaction between two drugs."""
        query = """
        MATCH (d1:Drug {name: $drug1})-[r:INTERACTS_WITH]-(d2:Drug {name: $drug2})
        RETURN properties(r) as edge_data
        LIMIT 1
        """
        records = self.query(query, {
            "drug1": drug1.upper().strip(),
            "drug2": drug2.upper().strip()
        })
        
        if not records:
            return None
            
        data = records[0]["edge_data"]
        data["drug1"] = drug1.upper().strip()
        data["drug2"] = drug2.upper().strip()
        return data

    def count_nodes(self) -> int:
        return self.query("MATCH (n:Drug) RETURN count(n) as count")[0]["count"]

    def count_edges(self) -> int:
        return self.query("MATCH ()-[r:INTERACTS_WITH]-() RETURN count(r) as count")[0]["count"] // 2 # Undirected assumption
