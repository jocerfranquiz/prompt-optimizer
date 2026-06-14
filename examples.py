"""
Shared dataset: customer support ticket triage.

All three optimizer scripts (from_scratch.py, with_dspy.py, with_textgrad.py)
use this dataset so results are directly comparable.

Schema for each expected answer:
    category:             billing | auth | performance | data_loss
                        | integration | feature_request | other
    severity:             P0 (outage)  | P1 (major)
                        | P2 (significant) | P3 (minor)
    is_paying_customer:   bool
    requires_engineering: bool (true if it needs code or infra change)
"""

import json
import random


# (ticket_text, expected_json_string) tuples
EXAMPLES = [
    ("URGENT - production is down. We're on the Enterprise plan ($40k/yr) and "
     "our entire checkout flow is returning 500s since the 3.2.1 deploy. "
     "Losing ~$8k/hr in revenue. Need someone on this NOW.",
     '{"category": "performance", "severity": "P0", "is_paying_customer": true, "requires_engineering": true}'),

    ("hey so i forgot my password again lol, can u reset it? email is "
     "j.chen@gmail.com, free account",
     '{"category": "auth", "severity": "P3", "is_paying_customer": false, "requires_engineering": false}'),

    ("We migrated 2.3M records from Salesforce yesterday and ~40k of them are "
     "missing the custom_fields object entirely. This is for our Pro tier "
     "deployment going live Monday. Can someone from eng look at the import logs?",
     '{"category": "data_loss", "severity": "P1", "is_paying_customer": true, "requires_engineering": true}'),

    ("Would be GREAT if your product actually let me export to CSV like every "
     "other tool on the planet. I pay $99/mo for this btw.",
     '{"category": "feature_request", "severity": "P3", "is_paying_customer": true, "requires_engineering": true}'),

    ("Webhooks to our Stripe endpoint stopped firing around 14:00 UTC. Retries "
     "show 200s on your end but nothing arriving. Team plan customer, this is "
     "blocking our billing reconciliation job.",
     '{"category": "integration", "severity": "P1", "is_paying_customer": true, "requires_engineering": true}'),

    ("the dashbord is slow",
     '{"category": "performance", "severity": "P2", "is_paying_customer": false, "requires_engineering": true}'),

    ("Hi team - getting 'invalid_grant' on OAuth refresh for about 12% of our "
     "users since this morning. Started ~9am PT. We're on Scale tier. Happy to "
     "share request IDs.",
     '{"category": "auth", "severity": "P1", "is_paying_customer": true, "requires_engineering": true}'),

    ("Hola, me cobraron dos veces este mes en mi plan Pro. Necesito reembolso "
     "del cargo duplicado del 15/11. Gracias.",
     '{"category": "billing", "severity": "P2", "is_paying_customer": true, "requires_engineering": false}'),

    ("Question - does your API support batch operations? Evaluating for a "
     "potential migration from Segment. Currently on free trial.",
     '{"category": "other", "severity": "P3", "is_paying_customer": false, "requires_engineering": false}'),

    ("All our scheduled reports failed overnight. Cron logs show timeouts after "
     "30s on what used to be 4s queries. Nothing changed on our end. Business "
     "tier, ~200 reports affected, exec team expects these in their inbox at 8am.",
     '{"category": "performance", "severity": "P1", "is_paying_customer": true, "requires_engineering": true}'),

    ("love the new UI!! one small thing - the dark mode toggle doesn't persist "
     "across sessions. minor but annoying. (free user, not urgent)",
     '{"category": "feature_request", "severity": "P3", "is_paying_customer": false, "requires_engineering": true}'),

    ("Our entire org (450 seats, Enterprise) cannot log in. SSO via Okta is "
     "returning SAML errors. Started 6 minutes ago. Phone number for on-call?",
     '{"category": "auth", "severity": "P0", "is_paying_customer": true, "requires_engineering": true}'),
]


def expected_to_dict(expected_str):
    """Parse the expected-answer JSON string into a dict."""
    return json.loads(expected_str)


def split(seed=0, train_size=8):
    """Deterministic train/test split. Returns (trainset, testset) as lists of tuples."""
    rng = random.Random(seed)
    shuffled = EXAMPLES.copy()
    rng.shuffle(shuffled)
    return shuffled[:train_size], shuffled[train_size:]
