"""Tests for aws_bench.scenario.lakeformation_admin."""

from __future__ import annotations

import asyncio
import logging
from unittest.mock import MagicMock, patch

import boto3
import pytest
from botocore.exceptions import ClientError
from moto import mock_aws

from aws_bench.scenario.lakeformation_admin import (
    AdminState,
    RunnerAdminWatcher,
    ensure_runner_admin,
)

ACCOUNT = "123456789012"
REGION = "us-east-1"
RUNNER = "AWSBenchRunner"
RUNNER_ARN = f"arn:aws:iam::{ACCOUNT}:role/{RUNNER}"
ORG_ARN = f"arn:aws:iam::{ACCOUNT}:role/OrganizationAccountAccessRole"
CDK_ARN = f"arn:aws:iam::{ACCOUNT}:role/cdk-hnb659fds-cfn-exec-role-{ACCOUNT}-{REGION}"
MODULE = "aws_bench.scenario.lakeformation_admin"


@pytest.fixture
def session():
    with mock_aws():
        yield boto3.Session(region_name=REGION)


def _write_admins(session: boto3.Session, *arns: str, region: str = REGION) -> None:
    session.client("lakeformation", region_name=region).put_data_lake_settings(
        DataLakeSettings={
            "DataLakeAdmins": [{"DataLakePrincipalIdentifier": arn} for arn in arns],
            "CreateDatabaseDefaultPermissions": [],
            "CreateTableDefaultPermissions": [],
        }
    )


def _admins(session: boto3.Session, region: str = REGION) -> list[str]:
    settings = session.client("lakeformation", region_name=region).get_data_lake_settings()
    admins = settings["DataLakeSettings"]["DataLakeAdmins"]
    return [a["DataLakePrincipalIdentifier"] for a in admins]


def _access_denied(operation: str) -> ClientError:
    return ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "not authorized"}}, operation
    )


def test_adds_runner_where_org_access_role_is_admin_and_keeps_the_rest(session):
    _write_admins(session, CDK_ARN, ORG_ARN)

    check = ensure_runner_admin(session, ACCOUNT, REGION, RUNNER_ARN)

    assert check.state is AdminState.ADDED
    assert _admins(session) == [CDK_ARN, ORG_ARN, RUNNER_ARN]
    settings = session.client("lakeformation").get_data_lake_settings()["DataLakeSettings"]
    assert settings["CreateDatabaseDefaultPermissions"] == []
    assert settings["CreateTableDefaultPermissions"] == []


def test_leaves_an_account_alone_when_the_scenario_does_not_name_the_org_access_role(session):
    _write_admins(session, CDK_ARN)

    check = ensure_runner_admin(session, ACCOUNT, REGION, RUNNER_ARN)

    assert check.state is AdminState.NOT_GOVERNED
    assert _admins(session) == [CDK_ARN]


def test_no_write_when_runner_is_already_admin(session):
    _write_admins(session, ORG_ARN, RUNNER_ARN)
    client = MagicMock()
    client.get_data_lake_settings.return_value = {
        "DataLakeSettings": {
            "DataLakeAdmins": [
                {"DataLakePrincipalIdentifier": ORG_ARN},
                {"DataLakePrincipalIdentifier": RUNNER_ARN},
            ]
        }
    }

    with patch(f"{MODULE}.build_client", return_value=client):
        check = ensure_runner_admin(session, ACCOUNT, REGION, RUNNER_ARN)

    assert check.state is AdminState.ALREADY_ADMIN
    client.put_data_lake_settings.assert_not_called()


def test_aws_error_comes_back_as_failed_with_its_code():
    client = MagicMock()
    client.get_data_lake_settings.return_value = {
        "DataLakeSettings": {"DataLakeAdmins": [{"DataLakePrincipalIdentifier": ORG_ARN}]}
    }
    client.put_data_lake_settings.side_effect = _access_denied("PutDataLakeSettings")

    with patch(f"{MODULE}.build_client", return_value=client):
        check = ensure_runner_admin(MagicMock(), ACCOUNT, REGION, RUNNER_ARN)

    assert check.state is AdminState.FAILED
    assert check.error == "AccessDeniedException: not authorized"


def _watcher(session: boto3.Session, regions=(REGION,)) -> RunnerAdminWatcher:
    return RunnerAdminWatcher(lambda _account: session, [ACCOUNT], regions, RUNNER)


def test_watcher_uses_the_role_arn_with_its_path(session):
    session.client("iam").create_role(
        RoleName=RUNNER, Path="/bench/", AssumeRolePolicyDocument="{}"
    )
    _write_admins(session, ORG_ARN)

    _watcher(session).check_once()

    assert _admins(session) == [ORG_ARN, f"arn:aws:iam::{ACCOUNT}:role/bench/{RUNNER}"]


def test_watcher_adds_once_the_scenario_writes_the_list_and_again_after_an_overwrite(
    session, caplog
):
    watcher = _watcher(session)
    caplog.set_level(logging.INFO, logger=MODULE)

    assert [c.state for c in watcher.check_once()] == [AdminState.NOT_GOVERNED]
    _write_admins(session, CDK_ARN, ORG_ARN)
    assert [c.state for c in watcher.check_once()] == [AdminState.ADDED]
    assert [c.state for c in watcher.check_once()] == [AdminState.ALREADY_ADMIN]
    _write_admins(session, CDK_ARN, ORG_ARN)
    assert [c.state for c in watcher.check_once()] == [AdminState.ADDED]

    messages = [r.getMessage() for r in caplog.records]
    assert any(f"added {RUNNER} as a data-lake admin" in m for m in messages)
    assert any(f"re-added {RUNNER} as a data-lake admin" in m for m in messages)
    assert _admins(session) == [CDK_ARN, ORG_ARN, RUNNER_ARN]


def test_watcher_checks_every_region(session):
    _write_admins(session, ORG_ARN, region="us-east-1")
    _write_admins(session, CDK_ARN, region="eu-west-1")

    checks = _watcher(session, regions=("us-east-1", "eu-west-1")).check_once()

    assert {c.region: c.state for c in checks} == {
        "us-east-1": AdminState.ADDED,
        "eu-west-1": AdminState.NOT_GOVERNED,
    }


def test_watcher_turns_a_session_failure_into_failed_checks():
    def no_session(_account: str):
        raise RuntimeError("cannot assume runner")

    watcher = RunnerAdminWatcher(no_session, [ACCOUNT], [REGION, "eu-west-1"], RUNNER)

    checks = watcher.check_once()

    assert [c.state for c in checks] == [AdminState.FAILED, AdminState.FAILED]
    assert checks[0].error == "no session: cannot assume runner"


def test_report_after_failed_deploy_calls_an_unreadable_governed_region_unknown(caplog):
    client = MagicMock()
    client.get_data_lake_settings.side_effect = [
        {"DataLakeSettings": {"DataLakeAdmins": [{"DataLakePrincipalIdentifier": ORG_ARN}]}},
        _access_denied("GetDataLakeSettings"),
    ]
    caplog.set_level(logging.INFO, logger=MODULE)

    with patch(f"{MODULE}.build_client", return_value=client):
        watcher = RunnerAdminWatcher(lambda _a: MagicMock(), [ACCOUNT], [REGION], RUNNER)
        watcher.check_once()
        problems = watcher.report(deploy_failed=True)

    assert [(c.region, c.state) for c in problems] == [(REGION, AdminState.FAILED)]
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    text = errors[0].getMessage()
    assert f"{ACCOUNT}/{REGION}: unknown whether {RUNNER} is a data-lake admin" in text
    assert "AccessDeniedException" in text
    assert "lakeformation:PutDataLakeSettings" in text


def test_report_ignores_failures_in_regions_the_scenario_does_not_govern(caplog):
    client = MagicMock()
    client.get_data_lake_settings.side_effect = ClientError(
        {"Error": {"Code": "ThrottlingException", "Message": "slow down"}}, "GetDataLakeSettings"
    )
    caplog.set_level(logging.INFO, logger=MODULE)

    with patch(f"{MODULE}.build_client", return_value=client):
        watcher = RunnerAdminWatcher(lambda _a: MagicMock(), [ACCOUNT], ["eu-west-1"], RUNNER)
        watcher.check_once()
        problems = watcher.report(deploy_failed=True)

    assert problems == []
    assert all(r.levelno == logging.INFO for r in caplog.records)
    assert "unknown whether" in caplog.records[0].getMessage()


def test_report_flags_a_governed_region_where_the_runner_was_missing_at_the_end(session, caplog):
    _write_admins(session, ORG_ARN)
    watcher = _watcher(session)
    watcher.check_once()
    _write_admins(session, ORG_ARN)
    caplog.set_level(logging.INFO, logger=MODULE)

    problems = watcher.report(deploy_failed=False)

    assert [c.state for c in problems] == [AdminState.ADDED]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "was not a data-lake admin at the end of deploy" in warnings[0]
    assert _admins(session) == [ORG_ARN, RUNNER_ARN]


def test_report_after_successful_deploy_summarises_where_the_runner_was_added(session, caplog):
    _write_admins(session, ORG_ARN)
    watcher = _watcher(session)
    watcher.check_once()
    caplog.set_level(logging.INFO, logger=MODULE)

    missing = watcher.report(deploy_failed=False)

    assert missing == []
    assert any(
        f"{RUNNER} is a data-lake admin where the scenario governs Lake Formation" in r.getMessage()
        for r in caplog.records
    )


def test_report_is_silent_when_no_region_names_the_org_access_role(session, caplog):
    caplog.set_level(logging.INFO, logger=MODULE)

    assert _watcher(session).report(deploy_failed=True) == []
    assert caplog.records == []


def test_watch_polls_until_stopped():
    watcher = RunnerAdminWatcher(lambda _a: MagicMock(), [ACCOUNT], [REGION], RUNNER)
    calls: list[int] = []

    async def run() -> None:
        stop = asyncio.Event()

        def check_once():
            calls.append(1)
            if len(calls) == 3:
                stop.set()
            return []

        watcher._poll_interval_sec = 0.01
        with patch.object(watcher, "check_once", side_effect=check_once):
            await asyncio.wait_for(watcher.watch(stop), timeout=2)

    asyncio.run(run())

    assert len(calls) == 3
