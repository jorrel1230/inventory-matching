# Inventory Matching POC

A proof-of-concept system for matching extracted contract assets to inventory items using hybrid scoring that combines exact type matching, fuzzy string similarity, and semantic vector embeddings.

## Overview

This POC suggests matching inventory items for each extracted asset using a hybrid scoring approach that considers:

- **Type Match**: Asset type must align with inventory category (e.g., tickets vs signage)
- **Name Similarity**: Fuzzy string matching to handle typos, abbreviations, and word order variations
- **Description Similarity**: Semantic vector embeddings to capture meaning (e.g., "VIP Suite" = "Executive Lounge")

## Architecture

The matching system uses a hybrid scoring algorithm with three components:

1. **Type Match (Weight: 0.3)**: Exact category matching - assets must match inventory category
2. **Name Similarity (Weight: 0.3)**: Fuzzy string matching using RapidFuzz `token_sort_ratio`
3. **Description Similarity (Weight: 0.4)**: Semantic embeddings using sentence-transformers and FAISS vector search

### Scoring Formula

```
total_score = (
    type_match_score × 0.3 +
    name_similarity × 0.3 +
    description_similarity × 0.4
)
```

Matches below a configurable threshold (default: 0.5) are filtered out to avoid low-confidence suggestions.

## Installation

**Dependencies:**
- `faiss-cpu`: Vector similarity search (this might need conda)
- `sentence-transformers`: Semantic embeddings (uses `all-MiniLM-L6-v2` by default)
- `rapidfuzz`: Fuzzy string matching
- `numpy`: Numerical operations

## Usage

```bash
# Test with sample data
python test_matcher.py inventories/sample-1.json assets/sample_assets.json

# Stress test with larger datasets
python test_matcher.py inventories/sample-4.json assets/sample-4.json
```

## Notes

- This is a proof-of-concept implementation
- Designed to be fast and lightweight (no LLM calls during matching)
- Semantic embeddings allow matching even with different terminology. Might be worthwhile to increase this weight
- Type matching ensures category alignment
- Fuzzy name matching handles variations in naming conventions

## Next Steps

Transferring this implementation to production requires a couple different methods of implementation:

- Vector store is AlloyDB + pgvector.
- Inventory Items stored in Firebase. Thus, PlayMakerAPI (backend repo) will contain basic CRUD operations for vectors, which the frontend can handle calling.
- Matching occurs during contract upload flow.

