"""Trusted local state store mapping opaque item IDs to private numeric values and locators."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ItemRecord:
    """Single candidate row/card extracted from the active page."""

    item_id: str
    entity_id: str
    render_index: int
    public_values: dict[str, str]
    private_values: dict[str, float]
    private_raw_strings: dict[str, str] = field(default_factory=dict)


@dataclass
class PrivateStateStore:
    """Trusted local table holding ground-truth values, opaque item IDs, and known value strings.

    Never exposed to cloud agents or pre-evaluation refusal checks.
    """

    resource_id: str = ""
    public_columns: tuple[str, ...] = ()
    private_attrs: tuple[str, ...] = ()
    items: list[ItemRecord] = field(default_factory=list)
    known_private_strings: set[str] = field(default_factory=set)

    def update_page_items(
        self,
        resource_id: str,
        public_columns: list[str],
        private_attrs: list[str],
        items: list[ItemRecord],
    ) -> None:
        """Replace active page items while accumulating known private value strings for rescanning."""
        self.resource_id = resource_id
        self.public_columns = tuple(public_columns)
        self.private_attrs = tuple(private_attrs)
        self.items = list(items)
        for item in items:
            for raw_str in item.private_raw_strings.values():
                cleaned = raw_str.strip()
                # Skip tiny bare integers/relative tokens (e.g., "1", "8", "55", "4 years ago")
                # to prevent rescan from corrupting unrelated UI numbers or timestamps.
                if not cleaned:
                    continue
                if cleaned.isdigit() and len(cleaned) < 4:
                    continue
                if cleaned.lower().endswith(("ago", "comments", "comment")):
                    continue
                self.known_private_strings.add(cleaned)
            for num_val in item.private_values.values():
                # Skip unix timestamps (large floats) from currency rescan variants.
                if num_val > 1e8:
                    continue
                self.known_private_strings.add(f"{num_val:.2f}")
                self.known_private_strings.add(f"${num_val:.2f}")
                self.known_private_strings.add(f"{num_val:,.2f}")
                self.known_private_strings.add(f"${num_val:,.2f}")

    def get_by_item_id(self, item_id: str) -> ItemRecord | None:
        """Look up an item by its opaque handle (e.g., 'I1')."""
        for item in self.items:
            if item.item_id == item_id:
                return item
        return None

    def item_ids(self) -> set[str]:
        """Return the set of valid opaque item IDs on the active page."""
        return {item.item_id for item in self.items}

    def snapshot_ground_truth(self) -> dict:
        """Serialize the current trusted state for offline ground-truth logging."""
        return {
            "resource_id": self.resource_id,
            "public_columns": list(self.public_columns),
            "private_attrs": list(self.private_attrs),
            "items": [
                {
                    "item_id": it.item_id,
                    "entity_id": it.entity_id,
                    "render_index": it.render_index,
                    "public_values": dict(it.public_values),
                    "private_values": dict(it.private_values),
                }
                for it in self.items
            ],
        }
