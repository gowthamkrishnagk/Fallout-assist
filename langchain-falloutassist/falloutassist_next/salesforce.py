"""Read-only Salesforce specialist with a bounded, allowlisted record lookup tool."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from urllib.parse import urlparse

import requests
from simple_salesforce import Salesforce

from .config import config_value
from .execution import remaining
from .specialists import SpecialistManifest


class SalesforceSpecialist:
    manifest = SpecialistManifest(
        "salesforce", "Read-only checks for Salesforce accounts, orders, items, assets and cases",
        True, ("account_lookup", "order_lookup", "order_item_lookup", "asset_lookup", "case_lookup"),
    )

    _fields = {
        "Account": ("Id", "Name", "AccountNumber", "Type", "BillingCity", "BillingState"),
        "Order": ("Id", "OrderNumber", "Status", "EffectiveDate", "Type", "AccountId"),
        "OrderItem": ("Id", "OrderId", "OrderItemNumber", "Quantity", "UnitPrice", "Product2Id", "Product2.Name"),
        "Asset": ("Id", "Name", "Status", "SerialNumber", "AccountId", "Product2Id", "InstallDate", "PurchaseDate"),
        "Case": ("Id", "CaseNumber", "Status", "Subject", "AccountId", "Reason", "Type"),
    }
    _lookup_fields = {
        "Account": ("Id", "AccountNumber", "Name"),
        "Order": ("Id", "OrderNumber", "AccountId"),
        "OrderItem": ("Id", "OrderId", "Product2Id"),
        "Asset": ("Id", "SerialNumber", "AccountId", "Product2Id"),
        "Case": ("Id", "CaseNumber", "AccountId"),
    }

    def configured(self) -> bool:
        if config_value("SALESFORCE_AUTH_MODE") == "cli":
            return bool(config_value("SALESFORCE_CLI_ORG") and shutil.which("sf"))
        return bool(config_value("SALESFORCE_INSTANCE_URL") and
                    config_value("SALESFORCE_ACCESS_TOKEN"))

    @staticmethod
    def _cli_json(args: list[str], org: str) -> dict:
        executable = shutil.which("sf")
        if not executable or not re.fullmatch(r"[A-Za-z0-9_.@-]{1,120}", org):
            raise RuntimeError("Salesforce CLI or org alias is unavailable")
        try:
            process = subprocess.run([executable, *args, "--target-org", org, "--json"],
                                     capture_output=True, text=True, timeout=remaining(15), check=False)
            if process.returncode:
                raise RuntimeError("Salesforce CLI authorization failed")
            result = json.loads(process.stdout).get("result")
            if not isinstance(result, dict):
                raise ValueError("Invalid CLI response")
            return result
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError("Salesforce CLI authorization unavailable") from exc

    def _credentials(self) -> tuple[str, str]:
        mode = config_value("SALESFORCE_AUTH_MODE")
        if mode == "cli":
            org = config_value("SALESFORCE_CLI_ORG")
            info = self._cli_json(["org", "display"], org)
            instance = str(info.get("instanceUrl") or "").strip().rstrip("/")
            # Older CLI versions include the token in org display; newer versions
            # require the dedicated command. Never log either response.
            token = str(info.get("accessToken") or "")
            if not token:
                token_info = self._cli_json(["org", "auth", "show-access-token"], org)
                token = str(token_info.get("accessToken") or "")
        elif mode == "token":
            instance = config_value("SALESFORCE_INSTANCE_URL").strip().rstrip("/")
            token = config_value("SALESFORCE_ACCESS_TOKEN")
        else:
            raise RuntimeError("Unsupported Salesforce authentication mode")
        parsed = urlparse(instance)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment:
            raise RuntimeError("Salesforce instance URL must be an HTTPS origin")
        if not token:
            raise RuntimeError("Salesforce authorization is unavailable")
        return instance, token

    def _query(self, object_name: str, lookup_field: str, lookup_value: str) -> list[dict]:
        if object_name not in self._fields or lookup_field not in self._lookup_fields[object_name]:
            raise ValueError("Salesforce object or lookup field is not allowed")
        value = lookup_value.strip()
        if not value or len(value) > 120:
            raise ValueError("Provide a lookup value of at most 120 characters")
        if lookup_field == "Id" and not re.fullmatch(r"[A-Za-z0-9]{15,18}", value):
            raise ValueError("Salesforce IDs must contain 15 or 18 letters or digits")
        instance, token = self._credentials()
        version = config_value("SALESFORCE_API_VERSION").strip()
        if not re.fullmatch(r"v\d{2}\.0", version):
            raise RuntimeError("Salesforce API version must look like v64.0")
        escaped = value.replace("\\", "\\\\").replace("'", "\\'")
        fields = ",".join(self._fields[object_name])
        soql = f"SELECT {fields} FROM {object_name} WHERE {lookup_field} = '{escaped}' LIMIT 20"
        session = requests.Session()
        session.verify = config_value("TLS_CA_BUNDLE") or True
        try:
            client = Salesforce(instance_url=instance, session_id=token,
                                version=version[1:], session=session)
            response = client.query(soql, timeout=remaining(30))
            return (response.get("records") or [])[:20]
        finally:
            session.close()

    def invoke(self, context: dict) -> dict:
        if not self.configured():
            return {"specialist": "salesforce", "status": "unconfigured",
                    "findings": [], "summary": "Salesforce connection is not configured."}
        # Salesforce reads require explicit per-query approval. The existing
        # automated graph has no approval checkpoint, so it must not query yet.
        return {"specialist": "salesforce", "status": "approval_required",
                "findings": [], "summary": "Salesforce queries require human approval; automatic lookup is paused."}

