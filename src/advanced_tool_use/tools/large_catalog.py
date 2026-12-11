"""A large, realistic tool catalog (200+ tools across 35 services) for benchmarking.

Real agents connect many services at once (GitHub, Slack, Jira, a CRM, a cloud provider...),
and every tool definition costs input tokens on every request when it is loaded up front.
This module generates that situation so you can measure what tool search saves.

Every tool here is **deferred** (found through tool search in advanced mode) and has a
deterministic stub handler, so the benchmark spends nothing outside the Claude API.
Tools that change data (create, update, delete, send...) are marked ``requires_approval``.

To use real systems, replace the stub handlers; keep names, descriptions and schemas stable
so the prompt cache stays valid.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass

from ..registry import JSON, ToolSpec


@dataclass(frozen=True)
class Resource:
    noun: str  # singular, snake_case: "ticket"
    label: str  # human wording: "support ticket"
    id_prefix: str  # "ZD-"
    fields: tuple[tuple[str, str], ...]  # (field, description) used in create/update
    statuses: tuple[str, ...] = ("open", "closed")


@dataclass(frozen=True)
class Service:
    key: str  # tool-name prefix: "zendesk"
    title: str  # "Zendesk"
    category: str  # registry category
    resources: tuple[Resource, ...]


def _r(
    noun: str,
    label: str,
    prefix: str,
    fields: tuple[tuple[str, str], ...],
    statuses: tuple[str, ...] = ("open", "closed"),
) -> Resource:
    return Resource(noun, label, prefix, fields, statuses)


_NAME = ("name", "Display name.")
_TITLE = ("title", "Short title, under 120 characters.")
_DESC = ("description", "Longer free-text description. Markdown is allowed.")
_OWNER = ("owner_email", "Email address of the person responsible.")
_AMOUNT = ("amount", "Amount in the currency's major unit, for example 149.99.")
_CUR = ("currency", "ISO 4217 currency code such as USD, EUR or INR.")
_EMAIL = ("email", "Email address.")

SERVICES: tuple[Service, ...] = (
    Service(
        "jira",
        "Jira",
        "project_management",
        (
            _r(
                "issue",
                "issue",
                "PROJ-",
                (
                    _TITLE,
                    _DESC,
                    ("assignee_email", "Assignee's email."),
                    ("priority", "One of highest, high, medium, low."),
                ),
                ("to_do", "in_progress", "done"),
            ),
            _r(
                "sprint",
                "sprint",
                "SPR-",
                (_NAME, ("goal", "What the sprint should achieve.")),
                ("future", "active", "closed"),
            ),
        ),
    ),
    Service(
        "zendesk",
        "Zendesk",
        "support",
        (
            _r(
                "ticket",
                "support ticket",
                "ZD-",
                (("subject", "One-line summary."), _DESC, ("requester_email", "Customer's email.")),
                ("new", "open", "pending", "solved"),
            ),
            _r(
                "macro",
                "reply macro",
                "MAC-",
                (_TITLE, ("body", "Reply text inserted by the macro.")),
            ),
        ),
    ),
    Service(
        "salesforce",
        "Salesforce",
        "crm",
        (
            _r("account", "account", "001", (_NAME, ("industry", "Industry name."), _OWNER)),
            _r(
                "opportunity",
                "sales opportunity",
                "006",
                (_NAME, _AMOUNT, ("stage", "Sales stage.")),
                ("prospecting", "negotiation", "closed_won", "closed_lost"),
            ),
        ),
    ),
    Service(
        "hubspot",
        "HubSpot",
        "crm",
        (
            _r("contact", "contact", "HSC-", (_NAME, _EMAIL, ("company", "Company name."))),
            _r(
                "deal",
                "deal",
                "HSD-",
                (_NAME, _AMOUNT, ("pipeline", "Pipeline name.")),
                ("open", "won", "lost"),
            ),
        ),
    ),
    Service(
        "stripe",
        "Stripe",
        "payments",
        (
            _r(
                "invoice",
                "invoice",
                "in_",
                (("customer_id", "Stripe customer id (cus_...)."), _AMOUNT, _CUR),
                ("draft", "open", "paid", "void"),
            ),
            _r(
                "refund",
                "refund",
                "re_",
                (
                    ("charge_id", "Charge to refund (ch_...)."),
                    _AMOUNT,
                    ("reason", "duplicate, fraudulent or requested_by_customer."),
                ),
                ("pending", "succeeded", "failed"),
            ),
        ),
    ),
    Service(
        "shopify",
        "Shopify",
        "commerce",
        (
            _r(
                "order",
                "order",
                "#",
                (
                    ("customer_email", "Buyer's email."),
                    ("line_items", "Comma-separated SKU:quantity pairs."),
                ),
                ("unfulfilled", "fulfilled", "cancelled"),
            ),
            _r(
                "product",
                "product",
                "gid-",
                (_TITLE, ("price", "Unit price."), ("sku", "Stock unit.")),
            ),
        ),
    ),
    Service(
        "aws_ec2",
        "AWS EC2",
        "cloud",
        (
            _r(
                "instance",
                "EC2 instance",
                "i-",
                (
                    ("instance_type", "For example t3.medium."),
                    ("ami_id", "Machine image id (ami-...)."),
                ),
                ("running", "stopped", "terminated"),
            ),
            _r("security_group", "security group", "sg-", (_NAME, _DESC)),
        ),
    ),
    Service(
        "aws_s3",
        "AWS S3",
        "cloud",
        (
            _r(
                "bucket",
                "S3 bucket",
                "s3-",
                (_NAME, ("region", "AWS region, for example us-east-1.")),
            ),
            _r(
                "object",
                "S3 object",
                "obj-",
                (("key", "Object key (path)."), ("bucket", "Bucket name.")),
            ),
        ),
    ),
    Service(
        "gcp_storage",
        "Google Cloud Storage",
        "cloud",
        (
            _r(
                "bucket",
                "Cloud Storage bucket",
                "gs-",
                (_NAME, ("location", "Location, for example US.")),
            ),
        ),
    ),
    Service(
        "datadog",
        "Datadog",
        "observability",
        (
            _r(
                "monitor",
                "monitor",
                "MON-",
                (_NAME, ("query", "Monitor query."), ("message", "Notification text.")),
                ("ok", "warn", "alert", "no_data"),
            ),
            _r("dashboard", "dashboard", "DSH-", (_TITLE, _DESC)),
        ),
    ),
    Service(
        "pagerduty",
        "PagerDuty",
        "incident",
        (
            _r(
                "incident",
                "incident",
                "PD-",
                (_TITLE, ("service_id", "PagerDuty service id."), ("urgency", "high or low.")),
                ("triggered", "acknowledged", "resolved"),
            ),
            _r("schedule", "on-call schedule", "SCH-", (_NAME, ("time_zone", "IANA time zone."))),
        ),
    ),
    Service(
        "sentry",
        "Sentry",
        "observability",
        (
            _r(
                "issue",
                "error issue",
                "SEN-",
                (_TITLE, ("project", "Sentry project slug.")),
                ("unresolved", "resolved", "ignored"),
            ),
        ),
    ),
    Service(
        "okta",
        "Okta",
        "identity",
        (
            _r(
                "user",
                "Okta user",
                "00u",
                (_NAME, _EMAIL, ("department", "Department.")),
                ("active", "suspended", "deprovisioned"),
            ),
            _r("group", "Okta group", "00g", (_NAME, _DESC)),
        ),
    ),
    Service(
        "workday",
        "Workday",
        "hr",
        (
            _r("worker", "worker record", "WD-", (_NAME, _EMAIL, ("job_title", "Job title."))),
            _r(
                "time_off_request",
                "time-off request",
                "TOR-",
                (
                    ("worker_id", "Workday worker id."),
                    ("start_date", "YYYY-MM-DD."),
                    ("end_date", "YYYY-MM-DD."),
                ),
                ("submitted", "approved", "denied"),
            ),
        ),
    ),
    Service(
        "greenhouse",
        "Greenhouse",
        "recruiting",
        (
            _r(
                "candidate",
                "candidate",
                "GH-",
                (_NAME, _EMAIL, ("job_id", "Job the candidate applied to.")),
            ),
            _r(
                "job",
                "job posting",
                "JOB-",
                (_TITLE, ("department", "Hiring department.")),
                ("open", "closed", "draft"),
            ),
        ),
    ),
    Service(
        "notion",
        "Notion",
        "docs",
        (
            _r("page", "Notion page", "NP-", (_TITLE, ("content", "Page body in Markdown."))),
            _r("database", "Notion database", "NDB-", (_TITLE, _DESC)),
        ),
    ),
    Service(
        "confluence",
        "Confluence",
        "docs",
        (
            _r(
                "page",
                "Confluence page",
                "CP-",
                (
                    _TITLE,
                    ("space_key", "Space key, for example ENG."),
                    ("body", "Page body in storage format."),
                ),
            ),
        ),
    ),
    Service(
        "gdrive",
        "Google Drive",
        "files",
        (
            _r("file", "Drive file", "GD-", (_NAME, ("mime_type", "MIME type of the file."))),
            _r("folder", "Drive folder", "GDF-", (_NAME,)),
        ),
    ),
    Service(
        "dropbox",
        "Dropbox",
        "files",
        (_r("file", "Dropbox file", "DB-", (("path", "Full path, starting with /."),)),),
    ),
    Service(
        "zoom",
        "Zoom",
        "meetings",
        (
            _r(
                "meeting",
                "Zoom meeting",
                "ZM-",
                (
                    ("topic", "Meeting topic."),
                    ("start_time", "ISO 8601 start time."),
                    ("duration_minutes", "Length in minutes."),
                ),
                ("scheduled", "started", "ended"),
            ),
            _r("recording", "cloud recording", "ZR-", (("meeting_id", "Zoom meeting id."),)),
        ),
    ),
    Service(
        "twilio",
        "Twilio",
        "messaging",
        (
            _r(
                "sms_message",
                "SMS message",
                "SM",
                (
                    ("to", "Destination phone number in E.164."),
                    ("body", "Message text, under 1600 characters."),
                ),
                ("queued", "sent", "failed"),
            ),
        ),
    ),
    Service(
        "sendgrid",
        "SendGrid",
        "messaging",
        (
            _r(
                "email",
                "transactional email",
                "SG-",
                (("to", "Recipient email."), ("subject", "Subject line."), ("html", "HTML body.")),
                ("queued", "delivered", "bounced"),
            ),
            _r("template", "email template", "TPL-", (_NAME, ("html", "Template HTML."))),
        ),
    ),
    Service(
        "mailchimp",
        "Mailchimp",
        "marketing",
        (
            _r(
                "campaign",
                "email campaign",
                "MC-",
                (_TITLE, ("list_id", "Audience id."), ("subject", "Subject line.")),
                ("draft", "scheduled", "sent"),
            ),
            _r("audience_member", "audience member", "MCM-", (_EMAIL, ("list_id", "Audience id."))),
        ),
    ),
    Service(
        "intercom",
        "Intercom",
        "support",
        (
            _r(
                "conversation",
                "customer conversation",
                "IC-",
                (("user_email", "Customer's email."), ("body", "First message text.")),
                ("open", "snoozed", "closed"),
            ),
        ),
    ),
    Service(
        "asana",
        "Asana",
        "project_management",
        (
            _r(
                "task",
                "Asana task",
                "AS-",
                (_NAME, ("notes", "Task notes."), ("due_on", "YYYY-MM-DD.")),
                ("incomplete", "complete"),
            ),
            _r("project", "Asana project", "ASP-", (_NAME, _OWNER)),
        ),
    ),
    Service(
        "linear",
        "Linear",
        "project_management",
        (
            _r(
                "issue",
                "Linear issue",
                "LIN-",
                (_TITLE, _DESC, ("team_key", "Team key, for example ENG.")),
                ("backlog", "todo", "in_progress", "done"),
            ),
        ),
    ),
    Service(
        "trello",
        "Trello",
        "project_management",
        (
            _r(
                "card",
                "Trello card",
                "TC-",
                (_NAME, _DESC, ("list_id", "List the card belongs to.")),
            ),
        ),
    ),
    Service(
        "quickbooks",
        "QuickBooks",
        "accounting",
        (
            _r(
                "bill",
                "vendor bill",
                "QB-",
                (("vendor_name", "Vendor."), _AMOUNT, ("due_date", "YYYY-MM-DD.")),
                ("unpaid", "paid", "overdue"),
            ),
            _r("vendor", "vendor", "QBV-", (_NAME, _EMAIL)),
        ),
    ),
    Service(
        "snowflake",
        "Snowflake",
        "data",
        (
            _r("query", "saved query", "SFQ-", (_NAME, ("sql", "SQL text."))),
            _r(
                "warehouse",
                "virtual warehouse",
                "WH-",
                (_NAME, ("size", "XSMALL to 6XLARGE.")),
                ("started", "suspended"),
            ),
        ),
    ),
    Service(
        "kubernetes",
        "Kubernetes",
        "infrastructure",
        (
            _r(
                "deployment",
                "Kubernetes deployment",
                "deploy-",
                (
                    _NAME,
                    ("namespace", "Namespace."),
                    ("image", "Container image."),
                    ("replicas", "Desired replica count."),
                ),
            ),
            _r(
                "pod",
                "pod",
                "pod-",
                (_NAME, ("namespace", "Namespace.")),
                ("running", "pending", "failed"),
            ),
        ),
    ),
    Service(
        "vercel",
        "Vercel",
        "infrastructure",
        (
            _r(
                "deployment",
                "Vercel deployment",
                "dpl_",
                (("project", "Project name."), ("git_ref", "Branch or commit SHA.")),
                ("building", "ready", "error"),
            ),
        ),
    ),
    Service(
        "cloudflare",
        "Cloudflare",
        "infrastructure",
        (
            _r(
                "dns_record",
                "DNS record",
                "CF-",
                (_NAME, ("type", "A, AAAA, CNAME, TXT or MX."), ("content", "Record value.")),
            ),
        ),
    ),
    Service(
        "gitlab",
        "GitLab",
        "code",
        (
            _r(
                "merge_request",
                "merge request",
                "MR-",
                (_TITLE, ("source_branch", "Source branch."), ("target_branch", "Target branch.")),
                ("opened", "merged", "closed"),
            ),
            _r(
                "pipeline",
                "CI pipeline",
                "PL-",
                (("ref", "Branch or tag."),),
                ("running", "success", "failed"),
            ),
        ),
    ),
    Service(
        "circleci",
        "CircleCI",
        "code",
        (
            _r(
                "workflow",
                "CircleCI workflow",
                "WF-",
                (("project_slug", "gh/org/repo."), ("branch", "Branch name.")),
                ("running", "success", "failed"),
            ),
        ),
    ),
    Service(
        "docusign",
        "DocuSign",
        "legal",
        (
            _r(
                "envelope",
                "signature envelope",
                "ENV-",
                (("subject", "Email subject."), ("signer_email", "Signer's email.")),
                ("sent", "delivered", "completed", "voided"),
            ),
        ),
    ),
)


def plural(word: str) -> str:
    if word.endswith("y") and not word.endswith(("ay", "ey", "oy", "uy")):
        return word[:-1] + "ies"
    if word.endswith(("s", "x", "sh", "ch")):
        return word + "es"
    return word + "s"


def _h(*parts: str, mod: int = 10_000) -> int:
    return int(hashlib.sha256(":".join(parts).encode()).hexdigest()[:8], 16) % mod


def _fake_item(svc: Service, res: Resource, item_id: str) -> JSON:
    status = res.statuses[_h(svc.key, item_id, mod=len(res.statuses))]
    item: JSON = {"id": item_id, "status": status, "service": svc.title}
    for field, _ in res.fields:
        item[field] = f"{field.replace('_', ' ')} for {item_id}"
    item["updated_at"] = f"2026-{1 + _h(item_id, mod=12):02d}-{1 + _h(item_id, 'd', mod=28):02d}"
    return item


def _id(res: Resource, n: int) -> str:
    return f"{res.id_prefix}{n}"


def _list_handler(svc: Service, res: Resource) -> Callable[[JSON], JSON]:
    def handler(args: JSON) -> JSON:
        limit = int(args.get("limit", 20))
        offset = int(args.get("cursor") or 0)
        items = [_fake_item(svc, res, _id(res, 1000 + offset + i)) for i in range(limit)]
        if status := args.get("status"):
            items = [i for i in items if i["status"] == status]
        return {"items": items, "next_cursor": str(offset + limit)}

    return handler


def _search_handler(svc: Service, res: Resource) -> Callable[[JSON], JSON]:
    def handler(args: JSON) -> JSON:
        n = 1 + _h(svc.key, args["query"], mod=5)
        hits = [_fake_item(svc, res, _id(res, 2000 + _h(args["query"], str(i)))) for i in range(n)]
        for hit in hits:
            hit["matched"] = args["query"]
        return {"items": hits[: int(args.get("limit", 10))]}

    return handler


def _get_handler(svc: Service, res: Resource) -> Callable[[JSON], JSON]:
    return lambda args: _fake_item(svc, res, args["id"])


def _write_handler(svc: Service, res: Resource, verb: str) -> Callable[[JSON], JSON]:
    def handler(args: JSON) -> JSON:
        item_id = args.get("id") or _id(res, 5000 + _h(repr(sorted(args.items()))))
        return {"id": item_id, "result": verb, "service": svc.title, "input": args}

    return handler


def _field_props(res: Resource) -> JSON:
    return {f: {"type": "string", "description": d} for f, d in res.fields}


def _tools_for(svc: Service, res: Resource) -> list[ToolSpec]:
    key, noun, nouns = svc.key, res.noun, plural(res.noun)
    labels = plural(res.label)
    id_prop = {
        "type": "string",
        "description": f"The {svc.title} {res.label} id, for example {_id(res, 1042)}.",
    }
    list_schema: JSON = {
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "enum": list(res.statuses),
                "description": "Only return items in this status.",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 100,
                "default": 20,
                "description": "Page size.",
            },
            "cursor": {"type": "string", "description": "next_cursor from the previous page."},
        },
        "additionalProperties": False,
    }
    return [
        ToolSpec(
            f"{key}_list_{nouns}",
            f"List {svc.title} {labels}, newest first, optionally filtered by status. "
            f"Returns {{items: [{{id, status, updated_at, ...fields}}], next_cursor}}. "
            f"Use the cursor to page; stop when items is empty.",
            list_schema,
            _list_handler(svc, res),
            category=svc.category,
            defer_loading=True,
        ),
        ToolSpec(
            f"{key}_search_{nouns}",
            f"Full-text search over {svc.title} {labels} by any field (names, titles, emails, "
            f"ids). Returns {{items: [...]}} ordered by relevance; each item has the same shape "
            f"as {key}_get_{noun}.",
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 1, "description": "Search text."},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            _search_handler(svc, res),
            category=svc.category,
            defer_loading=True,
        ),
        ToolSpec(
            f"{key}_get_{noun}",
            f"Get one {svc.title} {res.label} by id, with every field and its current status.",
            {
                "type": "object",
                "properties": {"id": id_prop},
                "required": ["id"],
                "additionalProperties": False,
            },
            _get_handler(svc, res),
            category=svc.category,
            defer_loading=True,
        ),
        ToolSpec(
            f"{key}_create_{noun}",
            f"Create a {svc.title} {res.label}. Returns the new id. This changes data in "
            f"{svc.title}, so it asks for approval first.",
            {
                "type": "object",
                "properties": _field_props(res),
                "required": [res.fields[0][0]],
                "additionalProperties": False,
            },
            _write_handler(svc, res, "created"),
            requires_approval=True,
            category=svc.category,
            defer_loading=True,
        ),
        ToolSpec(
            f"{key}_update_{noun}",
            f"Change fields or the status of an existing {svc.title} {res.label}. Only the "
            f"fields you pass change.",
            {
                "type": "object",
                "properties": {
                    "id": id_prop,
                    "status": {"type": "string", "enum": list(res.statuses)},
                    **_field_props(res),
                },
                "required": ["id"],
                "additionalProperties": False,
            },
            _write_handler(svc, res, "updated"),
            requires_approval=True,
            category=svc.category,
            defer_loading=True,
        ),
        ToolSpec(
            f"{key}_delete_{noun}",
            f"Permanently delete a {svc.title} {res.label}. Cannot be undone.",
            {
                "type": "object",
                "properties": {
                    "id": id_prop,
                    "reason": {"type": "string", "description": "Why it is being deleted."},
                },
                "required": ["id", "reason"],
                "additionalProperties": False,
            },
            _write_handler(svc, res, "deleted"),
            requires_approval=True,
            category=svc.category,
            defer_loading=True,
        ),
    ]


def large_catalog_tools() -> list[ToolSpec]:
    """Every generated tool: six per resource (list, search, get, create, update, delete)."""
    return [t for svc in SERVICES for res in svc.resources for t in _tools_for(svc, res)]
