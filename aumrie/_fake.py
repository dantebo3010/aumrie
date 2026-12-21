"""Canned VLM replies for ``--fake`` runs and tests. Not model output."""

FAKE_STORAGE_REPLY = """{
  "kind": "storage",
  "inventory": {
    "location": "fridge",
    "shelves": [
      {"name": "top shelf", "items": [
        {"name": "yoghurt", "quantity": 4, "unit": "pots", "shelf_life_days": 10,
         "cost": {"amount": 2.0, "currency": "GBP"},
         "bbox": {"x0": 70, "y0": 220, "x1": 220, "y1": 310}, "confidence": 0.8}
      ]},
      {"name": "door", "items": [
        {"name": "eggs", "quantity": 3, "shelf_life_days": 21,
         "cost": {"amount": 0.9, "currency": "GBP"},
         "bbox": {"x0": 580, "y0": 160, "x1": 740, "y1": 210}, "confidence": 0.9},
        {"name": "orange juice", "quantity": 2, "unit": "bottle", "shelf_life_days": 7,
         "cost": {"amount": 3.0, "currency": "GBP"}}
      ]}
    ]
  }
}"""

FAKE_CLIP_REPLY = """{"action": "take", "item": "orange juice", "shelf": "door",
"quantity": 1, "confidence": 0.7, "evidence_frame": 1}"""
