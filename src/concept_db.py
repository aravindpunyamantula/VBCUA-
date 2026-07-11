import os
import json
import logging

logger = logging.getLogger(__name__)

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "concepts.json")

def load_db() -> dict:
    """Loads the concepts database from file."""
    if not os.path.exists(DB_PATH):
        # Fallback empty database
        os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
        with open(DB_PATH, "w") as f:
            json.dump({}, f)
        return {}
        
    try:
        with open(DB_PATH, "r") as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Error loading concepts database: {str(e)}")
        return {}

def save_db(db_data: dict) -> bool:
    """Saves the database to the JSON file."""
    try:
        os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
        with open(DB_PATH, "w") as f:
            json.dump(db_data, f, indent=2)
        return True
    except Exception as e:
        logger.error(f"Error saving concepts database: {str(e)}")
        return False

def get_all_concepts() -> dict:
    """
    Returns:
        dict: A mapping of {concept_id: concept_display_name}
    """
    db = load_db()
    return {k: v.get("concept_name", k) for k, v in db.items()}

def get_concept_details(concept_key: str) -> dict:
    """
    Returns the reference explanation and key points list for a concept.
    """
    db = load_db()
    return db.get(concept_key, {})

def add_new_concept(concept_name: str, reference_text: str, key_points: list) -> bool:
    """
    Adds a new concept dynamically to the database.
    """
    # Create key by lowercasing and replacing spaces with underscores
    concept_key = concept_name.lower().strip().replace(" ", "_")
    
    db = load_db()
    db[concept_key] = {
        "concept_name": concept_name,
        "reference_text": reference_text,
        "key_points": [p.strip() for p in key_points if p.strip()]
    }
    
    return save_db(db)
