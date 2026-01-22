import faiss
import numpy as np
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
from dataclasses import dataclass

from InventoryDataLoader import InventoryItem, load_inventory


# Asset type to category mapping (copied from PlayMakerAPI/utils/assettypes.py)
ASSET_TYPES = [
    {"readableName": "Activation Fund", "value": "activationFund", "category": "other"},
    {"readableName": "Alumni Player Appearances", "value": "alumniPlayerAppearances", "category": "propertyRightsExposure"},
    {"readableName": "Digital Signage", "value": "digitalSignage", "category": "signage"},
    {"readableName": "Helmet Sticker", "value": "helmetSticker", "category": "propertyRightsExposure"},
    {"readableName": "In-Game Activation", "value": "inGameActivation", "category": "venueEvents"},
    {"readableName": "Jersey Patch", "value": "jerseyPatch", "category": "propertyRightsExposure"},
    {"readableName": "Merchandise Fund", "value": "merchandiseFund", "category": "other"},
    {"readableName": "Newsletter Inclusion", "value": "newsletterInclusion", "category": "digitalMedia"},
    {"readableName": "Player Appearances", "value": "playerAppearances", "category": "propertyRightsExposure"},
    {"readableName": "Premium Hospitality", "value": "premiumHospitality", "category": "venueEvents"},
    {"readableName": "Presenting Sponsor", "value": "presentingSponsor", "category": "propertyRightsExposure"},
    {"readableName": "Promotions / Sweepstakes Sponsor", "value": "promotionsSweepstakesSponsor", "category": "propertyRightsExposure"},
    {"readableName": "Radio Spot", "value": "radioSpot", "category": "broadcastOtherMedia"},
    {"readableName": "Signed Merchandise", "value": "signedMerch", "category": "propertyRightsExposure"},
    {"readableName": "Signage", "value": "signage", "category": "signage"},
    {"readableName": "Social Posts", "value": "socialPosts", "category": "socialMedia"},
    {"readableName": "Stadium Use for Company Event", "value": "stadiumUsage", "category": "venueEvents"},
    {"readableName": "Static Signage", "value": "staticSignage", "category": "signage"},
    {"readableName": "Streaming Audio / Podcasts", "value": "streamingAudioPodcasts", "category": "digitalMedia"},
    {"readableName": "Tailgate Space", "value": "tailgateSpace", "category": "venueEvents"},
    {"readableName": "Ticket Bank", "value": "ticketBank", "category": "venueEvents"},
    {"readableName": "Tickets", "value": "tickets", "category": "venueEvents"},
    {"readableName": "Website Inclusion", "value": "websiteInclusion", "category": "digitalMedia"},
    {"readableName": "Booth", "value": "booth", "category": "venueEvents"},
    {"readableName": "Other", "value": "other", "category": "other"},
]


def asset_type_to_category(asset_type: str) -> str:
    """Convert asset type to category."""
    result = next((asset['category'] for asset in ASSET_TYPES if asset['value'] == asset_type), None)
    return result if result else "other"


@dataclass
class MatchResult:
    """Result of matching an asset to an inventory item."""
    inventory_item: InventoryItem
    total_score: float
    type_match: float
    name_similarity: float
    description_similarity: float


def score_type_match(asset_category: str, inventory_category: str) -> float:
    """Score type match: 1.0 if categories match, 0.0 otherwise."""
    return 1.0 if asset_category == inventory_category else 0.0


def score_name_similarity(asset_name: str, inventory_name: str) -> float:
    """Score name similarity using fuzzy matching."""
    return fuzz.token_sort_ratio(asset_name, inventory_name) / 100.0


def score_description_similarity(asset_embedding: np.ndarray, inventory_embedding: np.ndarray) -> float:
    """Score description similarity using cosine similarity."""
    # Normalize vectors
    asset_norm = asset_embedding / (np.linalg.norm(asset_embedding) + 1e-8)
    inv_norm = inventory_embedding / (np.linalg.norm(inventory_embedding) + 1e-8)
    # Cosine similarity
    return float(np.dot(asset_norm, inv_norm))


class InventoryMatcher:
    """Matches extracted contract assets to inventory items using hybrid scoring."""
    
    def __init__(self, inventory_path: str, embedding_model: str = "all-MiniLM-L6-v2"):
        """
        Initialize the matcher.
        
        Args:
            inventory_path: Path to inventory JSON file
            embedding_model: Name of sentence-transformer model to use
        """
        # Load inventory
        self.inventory_items = load_inventory(inventory_path)
        
        # Initialize embedding model
        self.embedding_model = SentenceTransformer(embedding_model)
        
        # Generate embeddings for inventory items
        texts = [f"{item.name}: {item.notes}" for item in self.inventory_items]
        self.inventory_embeddings = self.embedding_model.encode(texts, convert_to_numpy=True)
        
        # Build FAISS index
        dimension = self.inventory_embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(self.inventory_embeddings.astype('float32'))
        
        # Scoring weights
        self.weights = {
            "type_match": 0.30,
            "name_similarity": 0.30,
            "description_similarity": 0.40
        }
        
        # Minimum score threshold (below this, return None/empty)
        self.min_score_threshold = 0.5
    
    def match(self, asset: Dict[str, Any], top_k: int = 10, min_score: float = None) -> List[MatchResult]:
        """
        Match an asset to inventory items.
        
        Args:
            asset: Asset dict with keys: name, description, type, quantity
            top_k: Number of top matches to return
            min_score: Minimum score threshold (defaults to self.min_score_threshold)
                       Matches below this score will be filtered out
            
        Returns:
            List of MatchResult objects sorted by total_score (descending)
            Returns empty list if no matches meet the threshold
        """
        asset_name = asset.get("name", "")
        asset_description = asset.get("description", "")
        asset_type = asset.get("type", "")
        
        # Convert asset type to category
        asset_category = asset_type_to_category(asset_type)
        
        # Embed asset (name + description for consistency with inventory)
        asset_text = f"{asset_name}: {asset_description}"
        asset_embedding = self.embedding_model.encode([asset_text], convert_to_numpy=True)[0]
        
        # Search FAISS index for similar items
        k = min(top_k * 2, len(self.inventory_items))  # Get more candidates to filter
        distances, indices = self.index.search(
            asset_embedding.reshape(1, -1).astype('float32'),
            k
        )
        
        # Score each candidate
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            inventory_item = self.inventory_items[idx]
            inventory_embedding = self.inventory_embeddings[idx]
            
            # Calculate individual scores
            type_score = score_type_match(asset_category, inventory_item.category)
            name_score = score_name_similarity(asset_name, inventory_item.name)
            
            # Compute cosine similarity for description
            desc_score = score_description_similarity(asset_embedding, inventory_embedding)
            
            # Compute weighted total score
            total_score = (
                type_score * self.weights["type_match"] +
                name_score * self.weights["name_similarity"] +
                desc_score * self.weights["description_similarity"]
            )
            
            results.append(MatchResult(
                inventory_item=inventory_item,
                total_score=total_score,
                type_match=type_score,
                name_similarity=name_score,
                description_similarity=desc_score
            ))
        
        # Sort by total score (descending)
        results.sort(key=lambda x: x.total_score, reverse=True)
        
        # Apply minimum score threshold
        threshold = min_score if min_score is not None else self.min_score_threshold
        filtered_results = [r for r in results if r.total_score >= threshold]
        
        # Return top_k matches that meet threshold
        return filtered_results[:top_k]
