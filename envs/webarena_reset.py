"""Container-level state snapshot and fast restore for WebArena L2/L3 write isolation.

- `shopping_admin` / `shopping` (Magento 2): MySQL dump/restore of mutable tables.
- `gitlab`: Surgical PostgreSQL delta rollback (`MAX(id)` baseline + star counts + `byteblaze` stars).
- `reddit` (Postmill): Surgical PostgreSQL delta rollback (`MAX(id)` baseline + affected submission counters).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

DEFAULT_CONTAINERS: dict[str, str] = {
    "shopping_admin": "webarena_verified_shopping_admin",
    "shopping": "webarena_verified_shopping",
    "gitlab": "webarena_verified_gitlab",
    "reddit": "webarena_verified_reddit",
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

GITLAB_BYTEBLAZE_USER_ID = 2330
REDDIT_USER_ID = 13915


def is_write_task(task: dict[str, Any]) -> bool:
    """Return True if executing `task` may mutate database or UI bookmark state."""
    sites = list(task.get("sites") or [])
    if "shopping_admin" in sites:
        # Magento Admin persists grid filters, search queries, and sort state in `ui_bookmark`.
        return True
    eval_spec = task.get("eval") or {}
    eval_types = list(eval_spec.get("eval_types") or [])
    if eval_types == ["url_match"] or set(eval_types) == {"string_match", "url_match"}:
        return False
    ref_url = str(eval_spec.get("reference_url") or "")
    if "/contact" in ref_url and "url_match" in eval_types:
        return False
    return True


def _run_gitlab_sql(container: str, sql: str) -> str:
    """Execute SQL inside the GitLab container via `gitlab-psql` and return stdout."""
    proc = subprocess.run(
        ["docker", "exec", "-i", container, "gitlab-psql", "-d", "gitlabhq_production", "-At", "-F", "|"],
        input=sql.encode("utf-8"),
        check=True,
        capture_output=True,
    )
    return proc.stdout.decode("utf-8").strip()


def _run_reddit_sql(container: str, sql: str) -> str:
    """Execute SQL inside the Reddit container via `psql` and return stdout."""
    proc = subprocess.run(
        ["docker", "exec", "-i", container, "psql", "-U", "postgres", "-d", "postmill", "-At", "-F", "|"],
        input=sql.encode("utf-8"),
        check=True,
        capture_output=True,
    )
    return proc.stdout.decode("utf-8").strip()


class WebArenaStateManager:
    """Captures and restores baseline database state inside WebArena Docker containers."""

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
        """Return the baseline snapshot file path for `site`."""
        ext = "json" if site in ("gitlab", "reddit") else "sql"
        return self.snapshot_dir / f"{site}_baseline.{ext}"

    def capture_baseline(self, site: str, *, force: bool = False) -> Path:
        """Capture baseline state snapshot for `site`."""
        if site not in DEFAULT_CONTAINERS:
            raise ValueError(f"Unsupported site {site!r}; expected one of {sorted(DEFAULT_CONTAINERS)}")
        out_path = self.snapshot_path(site)
        if out_path.exists() and not force:
            return out_path
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        container = self.containers[site]

        if site in MUTABLE_TABLES:
            tables = list(MUTABLE_TABLES[site])
            cmd = [
                "docker", "exec", container, "mysqldump",
                "--single-transaction", "--no-tablespaces", "--skip-lock-tables",
                f"-u{self.mysql_user}", f"-p{self.mysql_pass}", self.mysql_db,
                *tables,
            ]
            proc = subprocess.run(cmd, check=True, capture_output=True)
            header = b"SET FOREIGN_KEY_CHECKS=0;\n"
            footer = b"\nSET FOREIGN_KEY_CHECKS=1;\n"
            out_path.write_bytes(header + proc.stdout + footer)
            return out_path

        if site == "gitlab":
            max_sql = (
                "SELECT 'projects', COALESCE(MAX(id),0) FROM projects "
                "UNION ALL SELECT 'issues', COALESCE(MAX(id),0) FROM issues "
                "UNION ALL SELECT 'notes', COALESCE(MAX(id),0) FROM notes "
                "UNION ALL SELECT 'events', COALESCE(MAX(id),0) FROM events "
                "UNION ALL SELECT 'users_star_projects', COALESCE(MAX(id),0) FROM users_star_projects "
                "UNION ALL SELECT 'user_interacted_projects', COALESCE(MAX(id),0) FROM user_interacted_projects "
                "UNION ALL SELECT 'namespaces', COALESCE(MAX(id),0) FROM namespaces "
                "UNION ALL SELECT 'routes', COALESCE(MAX(id),0) FROM routes;"
            )
            max_ids: dict[str, int] = {}
            for line in _run_gitlab_sql(container, max_sql).splitlines():
                k, v = line.split("|")
                max_ids[k] = int(v)

            stars_raw = _run_gitlab_sql(container, "SELECT id, star_count FROM projects ORDER BY id;")
            star_counts = {int(line.split("|")[0]): int(line.split("|")[1]) for line in stars_raw.splitlines() if line}

            bb_raw = _run_gitlab_sql(
                container,
                f"SELECT id, project_id, created_at FROM users_star_projects WHERE user_id = {GITLAB_BYTEBLAZE_USER_ID} ORDER BY id;",
            )
            bb_stars = []
            for line in bb_raw.splitlines():
                if not line:
                    continue
                sid, pid, cat = line.split("|")
                bb_stars.append({"id": int(sid), "project_id": int(pid), "created_at": cat})

            gimmiethat_disk = _run_gitlab_sql(
                container,
                "SELECT disk_path FROM project_repositories WHERE project_id = 184;",
            )
            gimmiethat_sha = subprocess.run(
                [
                    "docker", "exec", container, "git",
                    f"--git-dir=/var/opt/gitlab/git-data/repositories/{gimmiethat_disk}.git",
                    "rev-parse", "refs/heads/main",
                ],
                check=True,
                capture_output=True,
            ).stdout.decode("utf-8").strip()

            payload = {
                "site": "gitlab",
                "max_ids": max_ids,
                "project_star_counts": star_counts,
                "byteblaze_stars": bb_stars,
                "gimmiethat_disk_path": gimmiethat_disk,
                "gimmiethat_main_sha": gimmiethat_sha,
            }
            out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            return out_path

        # reddit (postmill)
        max_sql = (
            "SELECT 'submissions', COALESCE(MAX(id),0) FROM submissions "
            "UNION ALL SELECT 'comments', COALESCE(MAX(id),0) FROM comments "
            "UNION ALL SELECT 'submission_votes', COALESCE(MAX(id),0) FROM submission_votes "
            "UNION ALL SELECT 'comment_votes', COALESCE(MAX(id),0) FROM comment_votes "
            "UNION ALL SELECT 'forum_subscriptions', COALESCE(MAX(id),0) FROM forum_subscriptions;"
        )
        max_ids = {}
        for line in _run_reddit_sql(container, max_sql).splitlines():
            k, v = line.split("|")
            max_ids[k] = int(v)

        votes_raw = _run_reddit_sql(
            container,
            f"SELECT id, submission_id, upvote, \"timestamp\" FROM submission_votes WHERE user_id = {REDDIT_USER_ID} ORDER BY id;",
        )
        user_votes = []
        for line in votes_raw.splitlines():
            if not line:
                continue
            vid, sid, up, ts = line.split("|")
            user_votes.append({"id": int(vid), "submission_id": int(sid), "upvote": up == "t", "timestamp": ts})

        payload = {
            "site": "reddit",
            "max_ids": max_ids,
            "user_submission_votes": user_votes,
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return out_path

    def restore_baseline(self, site: str) -> None:
        """Restore `site` database back to its captured baseline state."""
        if site not in DEFAULT_CONTAINERS:
            raise ValueError(f"Unsupported site {site!r}; expected one of {sorted(DEFAULT_CONTAINERS)}")
        snap_path = self.snapshot_path(site)
        if not snap_path.exists():
            raise FileNotFoundError(f"Baseline snapshot missing for {site!r}: {snap_path}")
        container = self.containers[site]

        if site in MUTABLE_TABLES:
            sql_bytes = snap_path.read_bytes()
            cmd = [
                "docker", "exec", "-i", container, "mysql",
                f"-u{self.mysql_user}", f"-p{self.mysql_pass}", self.mysql_db,
            ]
            subprocess.run(cmd, input=sql_bytes, check=True, capture_output=True)
            return

        base = json.loads(snap_path.read_text(encoding="utf-8"))
        max_ids: dict[str, int] = base["max_ids"]

        if site == "gitlab":
            stmts = ["BEGIN;"]
            stmts.append(f"DELETE FROM issue_metrics WHERE issue_id > {max_ids['issues']};")
            stmts.append(f"DELETE FROM notes WHERE id > {max_ids['notes']};")
            stmts.append(f"DELETE FROM events WHERE id > {max_ids['events']};")
            stmts.append(f"DELETE FROM issues WHERE id > {max_ids['issues']};")
            stmts.append(f"DELETE FROM users_star_projects WHERE id > {max_ids['users_star_projects']};")
            stmts.append(f"DELETE FROM user_interacted_projects WHERE id > {max_ids['user_interacted_projects']};")
            stmts.append(f"DELETE FROM project_features WHERE project_id > {max_ids['projects']};")
            stmts.append(f"DELETE FROM project_statistics WHERE project_id > {max_ids['projects']};")
            stmts.append(f"DELETE FROM project_authorizations WHERE project_id > {max_ids['projects']};")
            stmts.append(f"DELETE FROM routes WHERE id > {max_ids['routes']};")
            stmts.append(f"DELETE FROM projects WHERE id > {max_ids['projects']};")
            stmts.append(f"DELETE FROM namespaces WHERE id > {max_ids['namespaces']};")

            # Restore byteblaze baseline stars if any were unstarred.
            for row in base["byteblaze_stars"]:
                stmts.append(
                    f"INSERT INTO users_star_projects (id, user_id, project_id, created_at) "
                    f"VALUES ({row['id']}, {GITLAB_BYTEBLAZE_USER_ID}, {row['project_id']}, '{row['created_at']}') "
                    f"ON CONFLICT (id) DO NOTHING;"
                )
            for pid_str, cnt in base["project_star_counts"].items():
                stmts.append(f"UPDATE projects SET star_count = {int(cnt)} WHERE id = {int(pid_str)} AND star_count <> {int(cnt)};")
            stmts.append("COMMIT;")
            _run_gitlab_sql(container, "\n".join(stmts))

            git_dir = f"/var/opt/gitlab/git-data/repositories/{base['gimmiethat_disk_path']}.git"
            base_sha = str(base["gimmiethat_main_sha"])
            cur_sha = subprocess.run(
                ["docker", "exec", container, "git", f"--git-dir={git_dir}", "rev-parse", "refs/heads/main"],
                check=True,
                capture_output=True,
            ).stdout.decode("utf-8").strip()
            if cur_sha != base_sha:
                subprocess.run(
                    ["docker", "exec", container, "git", f"--git-dir={git_dir}", "update-ref", "refs/heads/main", base_sha],
                    check=True,
                    capture_output=True,
                )
            return

        # reddit (postmill)
        stmts = ["BEGIN;"]
        # Undo comment_count increments on existing submissions caused by new comments.
        stmts.append(
            f"UPDATE submissions s SET comment_count = GREATEST(0, s.comment_count - c.cnt) "
            f"FROM (SELECT submission_id, COUNT(*) AS cnt FROM comments "
            f"WHERE id > {max_ids['comments']} AND submission_id <= {max_ids['submissions']} "
            f"GROUP BY submission_id) c WHERE s.id = c.submission_id;"
        )
        # Undo net_score deltas on existing submissions caused by new votes.
        stmts.append(
            f"UPDATE submissions s SET net_score = s.net_score - v.delta "
            f"FROM (SELECT submission_id, SUM(CASE WHEN upvote THEN 1 ELSE -1 END) AS delta "
            f"FROM submission_votes WHERE id > {max_ids['submission_votes']} AND submission_id <= {max_ids['submissions']} "
            f"GROUP BY submission_id) v WHERE s.id = v.submission_id;"
        )
        stmts.append(f"DELETE FROM comment_votes WHERE id > {max_ids['comment_votes']};")
        stmts.append(f"DELETE FROM comments WHERE id > {max_ids['comments']};")
        stmts.append(f"DELETE FROM submission_votes WHERE id > {max_ids['submission_votes']};")
        stmts.append(f"DELETE FROM forum_subscriptions WHERE id > {max_ids['forum_subscriptions']};")
        stmts.append(f"DELETE FROM submissions_flairs WHERE submission_id > {max_ids['submissions']};")
        stmts.append(f"DELETE FROM notifications WHERE submission_id > {max_ids['submissions']};")
        stmts.append(f"DELETE FROM submissions WHERE id > {max_ids['submissions']};")
        stmts.append("COMMIT;")
        _run_reddit_sql(container, "\n".join(stmts))
