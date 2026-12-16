"""Container-level MySQL state snapshot and fast restore for WebArena L2/L3 write isolation."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

DEFAULT_CONTAINERS: dict[str, str] = {
    "shopping_admin": "webarena_verified_shopping_admin",
    "shopping": "webarena_verified_shopping",
}

DEFAULT_MYSQL_USER = "magentouser"
DEFAULT_MYSQL_PASS = "MyPassword"
DEFAULT_MYSQL_DB = "magentodb"

MUTABLE_TABLES: dict[str, tuple[str, ...]] = {
    "shopping_admin": (
        "sales_order",
        "sales_order_grid",
        "sales_order_item",
        "sales_order_status_history",
        "catalog_product_entity_int",
        "ui_bookmark",
    ),
    "shopping": (
        "quote",
        "quote_address",
        "quote_address_item",
        "quote_id_mask",
        "quote_item",
        "quote_item_option",
        "quote_payment",
        "quote_shipping_rate",
        "sales_order",
        "sales_order_address",
        "sales_order_grid",
        "sales_order_item",
        "sales_order_payment",
        "sales_order_status_history",
        "sequence_order_1",
        "wishlist",
        "wishlist_item",
        "wishlist_item_option",
    ),
}


def is_write_task(task: dict[str, Any]) -> bool:
    """Return True if executing `task` may mutate Magento database or UI bookmark state."""
    sites = list(task.get("sites") or [])
    if "shopping_admin" in sites:
        # Magento Admin persists grid filters, search queries, and sort state in `ui_bookmark`.
        return True
    eval_spec = task.get("eval") or {}
    eval_types = list(eval_spec.get("eval_types") or [])
    if eval_types == ["url_match"]:
        return False
    ref_url = str(eval_spec.get("reference_url") or "")
    if "/contact" in ref_url and "url_match" in eval_types:
        return False
    return True


class WebArenaStateManager:
    """Captures and restores baseline MySQL tables inside WebArena Docker containers."""

    def __init__(
        self,
        snapshot_dir: Path,
        containers: dict[str, str] | None = None,
        mysql_user: str = DEFAULT_MYSQL_USER,
        mysql_pass: str = DEFAULT_MYSQL_PASS,
        mysql_db: str = DEFAULT_MYSQL_DB,
    ) -> None:
        """Initialize the state manager with snapshot directory and container bindings."""
        self.snapshot_dir = Path(snapshot_dir)
        self.containers = dict(containers or DEFAULT_CONTAINERS)
        self.mysql_user = mysql_user
        self.mysql_pass = mysql_pass
        self.mysql_db = mysql_db

    def snapshot_path(self, site: str) -> Path:
        """Return the baseline SQL dump path for `site`."""
        return self.snapshot_dir / f"{site}_baseline.sql"

    def capture_baseline(self, site: str, *, force: bool = False) -> Path:
        """Dump mutable tables for `site` into `snapshot_dir/{site}_baseline.sql`."""
        if site not in MUTABLE_TABLES:
            raise ValueError(f"Unsupported site {site!r}; expected one of {sorted(MUTABLE_TABLES)}")
        out_path = self.snapshot_path(site)
        if out_path.exists() and not force:
            return out_path

        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        container = self.containers[site]
        tables = list(MUTABLE_TABLES[site])
        cmd = [
            "docker",
            "exec",
            container,
            "mysqldump",
            "--single-transaction",
            "--no-tablespaces",
            "--skip-lock-tables",
            f"-u{self.mysql_user}",
            f"-p{self.mysql_pass}",
            self.mysql_db,
            *tables,
        ]
        proc = subprocess.run(cmd, check=True, capture_output=True)
        header = b"SET FOREIGN_KEY_CHECKS=0;\n"
        footer = b"\nSET FOREIGN_KEY_CHECKS=1;\n"
        out_path.write_bytes(header + proc.stdout + footer)
        return out_path

    def restore_baseline(self, site: str) -> None:
        """Restore mutable tables for `site` from its captured baseline SQL dump."""
        if site not in MUTABLE_TABLES:
            raise ValueError(f"Unsupported site {site!r}; expected one of {sorted(MUTABLE_TABLES)}")
        sql_path = self.snapshot_path(site)
        if not sql_path.exists():
            raise FileNotFoundError(f"Baseline snapshot missing for {site!r}: {sql_path}")

        container = self.containers[site]
        sql_bytes = sql_path.read_bytes()
        cmd = [
            "docker",
            "exec",
            "-i",
            container,
            "mysql",
            f"-u{self.mysql_user}",
            f"-p{self.mysql_pass}",
            self.mysql_db,
        ]
        subprocess.run(cmd, input=sql_bytes, check=True, capture_output=True)
