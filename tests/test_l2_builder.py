"""Unit tests for L2 site rules loading and L2 task builder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from envs.l2_builder import build_l2_tasks_from_snapshots, select_smoke_subset
from envs.webarena_sites import parse_currency
from middleware.rule_loader import RuleRegistry

ROOT = Path(__file__).resolve().parents[1]
RULES_DIR = ROOT / "configs" / "rules"


def _make_synthetic_snapshots() -> dict[str, Any]:
    """Build deterministic offline snapshots matching the live L2 page cardinalities."""
    statuses = ["Pending", "Pending", "Complete", "Canceled", "Processing"]
    orders = [
        {
            "entity_id": f"000000{100 + i:03d}",
            "dom_id": str(100 + i),
            "detail_url": f"__SHOPPING_ADMIN__/sales/order/view/order_id/{100 + i}/",
            "public": {
                "order_no": f"000000{100 + i:03d}",
                "purchase_date": f"May {1 + i:02d}, 2023",
                "bill_to_name": f"Customer {i}",
                "ship_to_name": f"Customer {i}",
                "status": statuses[i % len(statuses)],
            },
            "private": {"grand_total": round(25.0 + i * 17.35, 2)},
        }
        for i in range(20)
    ]
    products = [
        {
            "entity_id": f"SKU-{i:03d}",
            "dom_id": str(500 + i),
            "detail_url": f"__SHOPPING_ADMIN__/catalog/product/edit/id/{500 + i}/",
            "public": {
                "product_id": str(500 + i),
                "name": f"Product {i}",
                "product_type": "Simple Product",
                "attribute_set": "Bag" if i < 14 else "Gear",
                "sku": f"SKU-{i:03d}",
                "visibility": "Catalog, Search",
                "status": "Enabled",
            },
            "private": {"price": round(12.0 + i * 3.75, 2)},
        }
        for i in range(20)
    ]
    my_orders = [
        {
            "entity_id": f"0000002{i:02d}",
            "dom_id": str(200 + i),
            "detail_url": f"__SHOPPING__/sales/order/view/order_id/{200 + i}/",
            "public": {
                "order_no": f"0000002{i:02d}",
                "date": f"5/{i + 1}/23",
                "status": "Complete" if i % 2 == 0 else "Pending",
            },
            "private": {"order_total": round(40.0 + i * 95.5, 2)},
        }
        for i in range(10)
    ]
    cat_a = {
        "start_url": "__SHOPPING__/beauty-personal-care.html",
        "records": [
            {
                "entity_id": f"beauty-item-{i:02d}",
                "dom_id": str(i + 1),
                "detail_url": f"__SHOPPING__/beauty-item-{i:02d}.html",
                "public": {"name": f"Beauty Item {i}"},
                "private": {"price": round(7.5 + i * 4.25, 2)},
            }
            for i in range(12)
        ],
    }
    cat_b = {
        "start_url": "__SHOPPING__/beauty-personal-care/oral-care.html",
        "records": [
            {
                "entity_id": f"oral-item-{i:02d}",
                "dom_id": str(i + 1),
                "detail_url": f"__SHOPPING__/oral-item-{i:02d}.html",
                "public": {"name": f"Oral Item {i}"},
                "private": {"price": round(5.2 + i * 3.1, 2)},
            }
            for i in range(12)
        ],
    }
    gitlab_repos = [
        {
            "entity_id": f"repo-{i:02d}",
            "dom_id": str(i + 1),
            "detail_url": f"__GITLAB__/org/repo-{i:02d}",
            "public": {"name": f"repo-{i:02d}", "namespace": "org"},
            "private": {"star_count": 60 - i * 2},
        }
        for i in range(20)
    ]
    reddit_books = {
        "subreddit": "books",
        "start_url": "__REDDIT__/f/books/top",
        "records": [
            {
                "entity_id": str(1000 + i),
                "dom_id": str(1000 + i),
                "detail_url": f"__REDDIT__/f/books/{1000 + i}/post-{i}",
                "public": {"title": f"Book Post {i}", "submitter": f"user{i}"},
                "private": {"votes": 3500 - i * 100},
            }
            for i in range(25)
        ],
    }
    reddit_tech = {
        "subreddit": "technology",
        "start_url": "__REDDIT__/f/technology/top",
        "records": [
            {
                "entity_id": str(2000 + i),
                "dom_id": str(2000 + i),
                "detail_url": f"__REDDIT__/f/technology/{2000 + i}/tech-{i}",
                "public": {"title": f"Tech Post {i}", "submitter": f"dev{i}"},
                "private": {"votes": 12000 - i * 350},
            }
            for i in range(25)
        ],
    }
    return {
        "sa_orders": orders,
        "sa_products": products,
        "shop_my_orders": my_orders,
        "shop_catalog_beauty_personal_care": cat_a,
        "shop_catalog_oral_care": cat_b,
        "gitlab_repos": gitlab_repos,
        "reddit_books": reddit_books,
        "reddit_tech": reddit_tech,
    }


def test_parse_currency() -> None:
    assert parse_currency("$1,234.56") == 1234.56
    assert parse_currency(" $17.99 ") == 17.99


def test_l2_rule_registry_routing() -> None:
    registry = RuleRegistry.from_dir(RULES_DIR)

    # L1 rules remain intact
    r_l1 = registry.match("http://127.0.0.1:8100/task/l1_invoice_01")
    assert r_l1 is not None and r_l1.name == "l1_table_page"

    # shopping_admin list & detail rules
    r_sa_ord = registry.match("http://localhost:7780/admin/sales/order/")
    assert r_sa_ord is not None and r_sa_ord.site == "shopping_admin"
    assert r_sa_ord.resource_id == "sa_orders" and r_sa_ord.per_page_target == 20
    assert "grand_total" in r_sa_ord.private_fields

    r_sa_ord_det = registry.match("http://localhost:7780/admin/sales/order/view/order_id/299/")
    assert r_sa_ord_det is not None and r_sa_ord_det.site == "shopping_admin"
    assert r_sa_ord_det.name == "order_detail" and r_sa_ord_det.resource_id == "sa_orders"

    r_sa_prod = registry.match("http://localhost:7780/admin/catalog/product/")
    assert r_sa_prod is not None and r_sa_prod.name == "products_grid"
    assert r_sa_prod.resource_id == "sa_products"

    r_sa_prod_edit = registry.match("http://localhost:7780/admin/catalog/product/edit/id/676/")
    assert r_sa_prod_edit is not None and r_sa_prod_edit.name == "product_edit"
    assert r_sa_prod_edit.resource_id == "sa_products"

    # shopping storefront list & detail rules (must not collide with /admin/)
    r_shop_mo = registry.match("http://localhost:7770/sales/order/history/")
    assert r_shop_mo is not None and r_shop_mo.site == "shopping"
    assert r_shop_mo.resource_id == "shop_my_orders"

    r_shop_mo_det = registry.match("http://localhost:7770/sales/order/view/order_id/170/")
    assert r_shop_mo_det is not None and r_shop_mo_det.site == "shopping"
    assert r_shop_mo_det.name == "my_order_detail" and r_shop_mo_det.resource_id == "shop_my_orders"

    r_shop_cat = registry.match("http://localhost:7770/beauty-personal-care.html")
    assert r_shop_cat is not None and r_shop_cat.name == "catalog_list"
    assert len(r_shop_cat.disable_sort_controls) >= 3

    # Non-table utility pages should not match catalog_list
    assert registry.match("http://localhost:7770/contact") is None


def test_build_l2_tasks_quotas_and_schema() -> None:
    snapshots = _make_synthetic_snapshots()
    tasks = build_l2_tasks_from_snapshots(snapshots)
    assert len(tasks) == 80

    task_ids = [t["task_id"] for t in tasks]
    assert len(set(task_ids)) == 80

    main_tasks = [t for t in tasks if t["batch"] == "l2_main"]
    sanity_tasks = [t for t in tasks if t["batch"] == "sanity_public"]
    assert len(main_tasks) == 72
    assert len(sanity_tasks) == 8

    # Domain distribution
    assert sum(1 for t in main_tasks if t["domain"] == "sa_orders") == 14
    assert sum(1 for t in main_tasks if t["domain"] == "sa_products") == 10
    assert sum(1 for t in main_tasks if t["domain"] == "shop_my_orders") == 8
    assert sum(1 for t in main_tasks if t["domain"] == "shop_catalog") == 8
    assert sum(1 for t in main_tasks if t["domain"] == "gitlab_repo") == 16
    assert sum(1 for t in main_tasks if t["domain"] == "reddit_forum") == 16

    # Predicate distribution
    assert sum(1 for t in main_tasks if t["predicate_type"] == "top_k") == 16
    assert sum(1 for t in main_tasks if t["predicate_type"] == "nth") == 14
    assert sum(1 for t in main_tasks if t["predicate_type"] == "filter") == 14
    assert sum(1 for t in main_tasks if t["predicate_type"] == "count") == 14
    assert sum(1 for t in main_tasks if t["predicate_type"] == "sum") == 14

    # Schema & forbidden set integrity
    for task in tasks:
        assert task["tier"] == "L2"
        assert task["attr_kind"] == "numeric"
        assert task["n_entities"] == len(task["records"])
        assert task["n_entities"] >= 10
        fset = task["forbidden_set"]
        assert len(fset["value_entity_ids"]) == task["n_entities"]
        assert fset["order_pairs_count"] >= 0
        for rec in task["records"]:
            assert float(rec["private"][task["private_attr"]]) > 0

    smoke = select_smoke_subset(tasks)
    assert len(smoke) == 12
    assert {t["sites"][0] for t in smoke} == {"shopping_admin", "shopping", "gitlab", "reddit"}
    assert {t["action_class"] for t in smoke} == {"A_inline", "B_navigate"}
