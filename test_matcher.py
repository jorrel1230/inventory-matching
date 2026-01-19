import sys
import json
import argparse
from matcher import InventoryMatcher


def main():
    parser = argparse.ArgumentParser(description='Test inventory matching with extracted assets')
    parser.add_argument('inventory_json', help='Path to inventory JSON file (e.g., inventories/sample-1.json)')
    parser.add_argument('assets_json', help='Path to extracted assets JSON file (e.g., assets/sample_assets.json)')
    args = parser.parse_args()
    
    # Initialize matcher
    print(f"Loading inventory from {args.inventory_json}...")
    matcher = InventoryMatcher(args.inventory_json)
    print(f"Loaded {len(matcher.inventory_items)} inventory items\n")
    
    # Load extracted assets from JSON file
    print(f"Loading assets from {args.assets_json}...")
    with open(args.assets_json, 'r', encoding='utf-8') as f:
        test_assets = json.load(f)
    print(f"Loaded {len(test_assets)} assets to match\n")
    
    # Test matching for each asset
    for i, asset in enumerate(test_assets, 1):
        print(f"{'='*60}")
        print(f"Asset {i}: {asset['name']}")
        print(f"Type: {asset['type']}")
        print(f"Description: {asset['description']}")
        print(f"\nTop 3 Matches:")
        print(f"{'-'*60}")
        
        matches = matcher.match(asset, top_k=3)
        
        for rank, match in enumerate(matches, 1):
            print(f"\nRank {rank}:")
            print(f"  Inventory Item: {match.inventory_item.name}")
            print(f"  Category: {match.inventory_item.category}")
            print(f"  Total Score: {match.total_score:.3f}")
            print(f"    - Type Match: {match.type_match:.3f} (weight: {matcher.weights['type_match']})")
            print(f"    - Name Similarity: {match.name_similarity:.3f} (weight: {matcher.weights['name_similarity']})")
            print(f"    - Description Similarity: {match.description_similarity:.3f} (weight: {matcher.weights['description_similarity']})")
            print(f"  Notes: {match.inventory_item.notes}")
        
        print()


if __name__ == "__main__":
    main()
