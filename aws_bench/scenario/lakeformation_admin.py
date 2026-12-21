"""Make the preexisting-mode runner role a Lake Formation data-lake admin during deploy.

A scenario can name ``OrganizationAccountAccessRole`` as a data-lake admin so its setup
scripts can grant Lake Formation permissions. In preexisting mode those scripts run as the
configured runner role instead, which Lake Formation rejects unless it is an admin too.
``PutDataLakeSettings`` replaces the whole admin list, and the scenario writes it from
inside the same deploy script that then runs setup, so the runner is added while the
deploy phase runs: each time the list names ``OrganizationAccountAccessRole`` but not the
runner, the runner is appended and every other setting is written back unchanged.
"""

from __future__ import annotations

import asyncio
import enum
import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from aws_bench.account_management.constants import ORG_ACCESS_ROLE
from aws_bench.logging.logger import get_logger
from aws_bench.utils.concurrent import build_client

logger = get_logger(__name__)

POLL_INTERVAL_SEC = 10.0


class AdminState(enum.Enum):
    """Where one account/region stands for the runner role."""

    NOT_GOVERNED = "not_governed"
    ALREADY_ADMIN = "already_admin"
    ADDED = "added"
    FAILED = "failed"


@dataclass
class AdminCheck:
    """Outcome of one check of one account/region."""

    account_id: str
    region: str
    state: AdminState
    error: str | None = None
    org_admin: bool = False


def _role_arn(account_id: str, role_name: str) -> str:
    return f"arn:aws:iam::{account_id}:role/{role_name}"


def _admin_arns(settings: dict) -> list[str]:
    return [
        admin.get("DataLakePrincipalIdentifier", "") for admin in settings.get("DataLakeAdmins", [])
    ]


def ensure_runner_admin(
    session: boto3.Session, account_id: str, region: str, runner_arn: str
) -> AdminCheck:
    """Append ``runner_arn`` to the data-lake admins where the org access role is one.

    Never raises: an AWS error comes back as ``AdminState.FAILED`` with its code.
    """
    org_arn = _role_arn(account_id, ORG_ACCESS_ROLE)
    try:
        client = build_client(session, "lakeformation", region_name=region)
        settings = client.get_data_lake_settings()["DataLakeSettings"]
        admins = _admin_arns(settings)
        if runner_arn in admins:
            return AdminCheck(
                account_id, region, AdminState.ALREADY_ADMIN, org_admin=org_arn in admins
            )
        if org_arn not in admins:
            return AdminCheck(account_id, region, AdminState.NOT_GOVERNED)
        settings["DataLakeAdmins"] = [
            *settings.get("DataLakeAdmins", []),
            {"DataLakePrincipalIdentifier": runner_arn},
        ]
        client.put_data_lake_settings(DataLakeSettings=settings)
    except ClientError as exc:
        error = exc.response.get("Error", {})
        return AdminCheck(
            account_id,
            region,
            AdminState.FAILED,
            f"{error.get('Code', 'ClientError')}: {error.get('Message', exc)}",
        )
    except BotoCoreError as exc:
        return AdminCheck(account_id, region, AdminState.FAILED, f"{type(exc).__name__}: {exc}")
    return AdminCheck(account_id, region, AdminState.ADDED, org_admin=True)


class RunnerAdminWatcher:
    """Keeps the runner a data-lake admin in every account/region while deploy runs."""

    def __init__(
        self,
        session_for: Callable[[str], boto3.Session],
        account_ids: Iterable[str],
        regions: Iterable[str],
        runner_role: str,
        *,
        poll_interval_sec: float = POLL_INTERVAL_SEC,
    ) -> None:
        """Watch ``account_ids`` x ``regions`` with sessions from ``session_for``."""
        self._session_for = session_for
        self._account_ids = list(account_ids)
        self._regions = list(regions)
        self._runner_role = runner_role
        self._poll_interval_sec = poll_interval_sec
        self._sessions: dict[str, tuple[boto3.Session, str]] = {}
        self._last: dict[tuple[str, str], AdminCheck] = {}
        self._added: set[tuple[str, str]] = set()
        self._governed: set[tuple[str, str]] = set()
        self._reported_failures: set[tuple[str, str, str]] = set()

    def _session(self, account_id: str) -> tuple[boto3.Session, str]:
        if account_id not in self._sessions:
            session = self._session_for(account_id)
            runner_arn = _role_arn(account_id, self._runner_role)
            try:
                role = build_client(session, "iam").get_role(RoleName=self._runner_role)
                runner_arn = role["Role"]["Arn"]
            except (ClientError, BotoCoreError) as exc:
                logger.debug(
                    "Could not read role %s, using %s: %s", self._runner_role, runner_arn, exc
                )
            self._sessions[account_id] = (session, runner_arn)
        return self._sessions[account_id]

    def check_once(self) -> list[AdminCheck]:
        """Check every account/region once, add the runner where needed, log changes."""
        checks: list[AdminCheck] = []
        for account_id in self._account_ids:
            try:
                session, runner_arn = self._session(account_id)
            except Exception as exc:  # noqa: BLE001
                for region in self._regions:
                    checks.append(
                        AdminCheck(account_id, region, AdminState.FAILED, f"no session: {exc}")
                    )
                continue
            for region in self._regions:
                checks.append(ensure_runner_admin(session, account_id, region, runner_arn))
        for check in checks:
            self._record(check)
        return checks

    def _record(self, check: AdminCheck) -> None:
        key = (check.account_id, check.region)
        self._last[key] = check
        if check.org_admin:
            self._governed.add(key)
        if check.state is AdminState.ADDED:
            again = key in self._added
            self._added.add(key)
            logger.info(
                "Lake Formation %s/%s: %s %s as a data-lake admin. The scenario made %s an "
                "admin, and in preexisting mode its setup scripts run as %s instead.",
                check.account_id,
                check.region,
                "re-added" if again else "added",
                self._runner_role,
                ORG_ACCESS_ROLE,
                self._runner_role,
            )
        elif check.state is AdminState.FAILED:
            failure = (check.account_id, check.region, check.error or "")
            if failure not in self._reported_failures:
                self._reported_failures.add(failure)
                logger.log(
                    logging.WARNING if key in self._governed else logging.INFO,
                    "Lake Formation %s/%s: could not read or update the data-lake settings "
                    "(%s), so it is unknown whether %s is an admin here. Will retry every "
                    "%.0fs while deploy runs.",
                    check.account_id,
                    check.region,
                    check.error,
                    self._runner_role,
                    self._poll_interval_sec,
                )

    async def watch(self, stop: asyncio.Event) -> None:
        """Run :meth:`check_once` every poll interval until ``stop`` is set."""
        while not stop.is_set():
            await asyncio.to_thread(self.check_once)
            try:
                await asyncio.wait_for(stop.wait(), timeout=self._poll_interval_sec)
            except TimeoutError:
                continue

    def report(self, *, deploy_failed: bool) -> list[AdminCheck]:
        """Check once more after deploy and log where the runner may not have been an admin.

        Only account/regions where the scenario named the org access role as a data-lake
        admin during deploy are reported. Returns their problem checks: unknown (the
        settings could not be read) or re-added at the end (the runner was missing).
        """
        final = self.check_once()
        level = logging.ERROR if deploy_failed else logging.WARNING
        problems: list[AdminCheck] = []
        for check in final:
            if (check.account_id, check.region) not in self._governed:
                continue
            if check.state is AdminState.FAILED:
                problems.append(check)
                logger.log(
                    level,
                    "Lake Formation %s/%s: unknown whether %s is a data-lake admin after "
                    "deploy, because the settings could not be read (%s). The scenario made "
                    "%s an admin here. If setup scripts failed with AccessDeniedException "
                    "('Resource does not exist or requester is not authorized'), %s was "
                    "likely not an admin: it needs lakeformation:GetDataLakeSettings and "
                    "lakeformation:PutDataLakeSettings in this account.",
                    check.account_id,
                    check.region,
                    self._runner_role,
                    check.error,
                    ORG_ACCESS_ROLE,
                    self._runner_role,
                )
            elif check.state is AdminState.ADDED:
                problems.append(check)
                logger.log(
                    level,
                    "Lake Formation %s/%s: %s was not a data-lake admin at the end of deploy "
                    "(the settings were overwritten) and was re-added now. Setup scripts that "
                    "ran while it was missing may have failed with AccessDeniedException.",
                    check.account_id,
                    check.region,
                    self._runner_role,
                )
        if self._governed and not problems:
            regions = ", ".join(f"{a}/{r}" for a, r in sorted(self._governed))
            logger.info(
                "Lake Formation: %s is a data-lake admin where the scenario governs Lake "
                "Formation (%s).",
                self._runner_role,
                regions,
            )
        return problems
