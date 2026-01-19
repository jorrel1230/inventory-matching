import json
from dataclasses import dataclass
from typing import List


@dataclass
class InventoryItem:
    """Represents a single inventory item."""
    name: str
    cost: float
    notes: str
    quantity: int
    category: str


def load_inventory(file_path: str) -> List[InventoryItem]:
    """
    Load inventory items from a JSON file.
    
    Args:
        file_path: Path to the JSON file containing inventory data
        
    Returns:
        List of InventoryItem objects
        
    Raises:
        FileNotFoundError: If the file doesn't exist
        json.JSONDecodeError: If the file contains invalid JSON
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    inventory_items = []
    for item_data in data:
        inventory_item = InventoryItem(
            name=item_data.get('name', ''),
            cost=float(item_data.get('cost', 0)),
            notes=item_data.get('notes', ''),
            quantity=int(item_data.get('quantity', 0)),
            category=item_data.get('category', '')
        )
        inventory_items.append(inventory_item)
    
    return inventory_items
