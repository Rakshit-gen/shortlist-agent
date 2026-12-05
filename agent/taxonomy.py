"""Skill and city vocabulary the agent uses to read briefs and profiles.

Each skill has surface forms (aliases) and adjacent skills (related, not
equivalent). Matching is word-boundary based so "Java" never matches
"JavaScript". Briefs that mention skills outside this table still work: the
LLM parser supplies aliases for them (see brief.py).
"""
import re

SKILLS = {
    "java": {"aliases": ["java", "core java", "j2ee", "java ee", r"java \d+"], "adjacent": ["kotlin", "scala"]},
    "kafka": {"aliases": ["kafka", "apache kafka", "kafka streams", "confluent"], "adjacent": ["rabbitmq", "pulsar", "kinesis"]},
    "spring": {"aliases": ["spring boot", "spring"], "adjacent": []},
    "kotlin": {"aliases": ["kotlin"], "adjacent": ["java"]},
    "scala": {"aliases": ["scala"], "adjacent": ["java"]},
    "rabbitmq": {"aliases": ["rabbitmq", "rabbit mq"], "adjacent": ["kafka"]},
    "pulsar": {"aliases": ["apache pulsar", "pulsar"], "adjacent": ["kafka"]},
    "kinesis": {"aliases": ["kinesis"], "adjacent": ["kafka"]},
    "python": {"aliases": ["python", "pandas", "django", "flask", "fastapi"], "adjacent": []},
    "sql": {"aliases": ["sql", "postgresql", "mysql", "bigquery", "snowflake", "redshift"], "adjacent": []},
    "spark": {"aliases": ["spark", "pyspark", "databricks"], "adjacent": []},
    "airflow": {"aliases": ["airflow"], "adjacent": []},
    "go": {"aliases": ["golang", r"go(?= services| microservices| service)"], "adjacent": []},
    "rust": {"aliases": ["rust"], "adjacent": ["cpp", "c"]},
    "c": {"aliases": [r"c(?=[ ,/]|$)(?!\+)", "embedded c"], "adjacent": ["cpp"]},
    "cpp": {"aliases": [r"c\+\+", "cpp"], "adjacent": ["c", "rust"]},
    "javascript": {"aliases": ["javascript", "js", "node\\.js", "nodejs"], "adjacent": ["typescript"]},
    "typescript": {"aliases": ["typescript"], "adjacent": ["javascript"]},
    "react": {"aliases": ["react", "react\\.js"], "adjacent": []},
    "kubernetes": {"aliases": ["kubernetes", "k8s", "eks", "gke", "aks", "openshift"], "adjacent": ["nomad", "ecs", "docker"]},
    "terraform": {"aliases": ["terraform"], "adjacent": ["pulumi", "cloudformation", "ansible"]},
    "pulumi": {"aliases": ["pulumi"], "adjacent": ["terraform"]},
    "cloudformation": {"aliases": ["cloudformation"], "adjacent": ["terraform"]},
    "ansible": {"aliases": ["ansible"], "adjacent": ["terraform"]},
    "docker": {"aliases": ["docker"], "adjacent": ["kubernetes"]},
    "nomad": {"aliases": ["nomad"], "adjacent": ["kubernetes"]},
    "ecs": {"aliases": ["ecs"], "adjacent": ["kubernetes"]},
    "linux": {"aliases": ["linux", "rhel", "ubuntu servers", "centos"], "adjacent": []},
    "aws": {"aliases": ["aws", "amazon web services", "ec2", "s3", "sagemaker"], "adjacent": ["gcp", "azure"]},
    "gcp": {"aliases": ["gcp", "google cloud", "vertex ai"], "adjacent": ["aws", "azure"]},
    "azure": {"aliases": ["azure"], "adjacent": ["aws", "gcp"]},
    "prometheus": {"aliases": ["prometheus", "grafana"], "adjacent": []},
    "firmware": {"aliases": ["firmware", "embedded", "microcontroller", "rtos", "bare-metal", "bare metal"], "adjacent": []},
    "iso26262": {"aliases": ["iso 26262", "iso26262", "asil", "functional safety"], "adjacent": ["iec61508"]},
    "iec61508": {"aliases": ["iec 61508", "iec61508"], "adjacent": ["iso26262"]},
    "machine_learning": {"aliases": ["machine learning", "ml models?", "deep learning", "pytorch", "tensorflow", "xgboost", "scikit-learn"], "adjacent": []},
    "production_ml": {"aliases": ["models? (?:to|in) production", "model serving", "production ml", "ml in production", "served models?", "shipped (?:a |the )?\\w+ model"], "adjacent": ["machine_learning"]},
    "recommender": {"aliases": ["recommender", "recommendation", "recommendations", "personali[sz]ation"], "adjacent": ["ranking"]},
    "ranking": {"aliases": ["search ranking", "learning to rank"], "adjacent": ["recommender"]},
    "statistics": {"aliases": ["statistics", "statistical", "regression analysis", "hypothesis testing"], "adjacent": []},
    "ab_testing": {"aliases": ["a/b test(?:ing|s)?", "experimentation"], "adjacent": ["statistics"]},
    "tableau": {"aliases": ["tableau", "power bi", "looker"], "adjacent": []},
    "excel": {"aliases": ["excel", "spreadsheets"], "adjacent": []},
    "distributed_systems": {"aliases": ["distributed systems?", "horizontally scal\\w+", "high-throughput", "sharded", "consensus"], "adjacent": ["microservices"]},
    "microservices": {"aliases": ["microservices?"], "adjacent": ["distributed_systems"]},
    "selenium": {"aliases": ["selenium"], "adjacent": []},
    "android": {"aliases": ["android"], "adjacent": []},
}

CITIES = {
    "bengaluru": ["bengaluru", "bangalore", "blr"],
    "hyderabad": ["hyderabad", "hyd"],
    "pune": ["pune"],
    "mumbai": ["mumbai", "bombay"],
    "chennai": ["chennai"],
    "delhi_ncr": ["delhi", "new delhi", "gurgaon", "gurugram", "noida", "delhi ncr"],
    "kolkata": ["kolkata"],
    "remote": ["remote"],
}


def _rx(aliases):
    # (?<![\w.+#]) and (?![\w+#]) keep "java" out of "javascript" and "c" out of "c++"/"c#"
    return re.compile(r"(?<![\w.+#-])(?:" + "|".join(aliases) + r")(?![\w+#])", re.I)


_SKILL_RX = {k: _rx(v["aliases"]) for k, v in SKILLS.items()}
_CITY_RX = {k: _rx([re.escape(a) for a in v]) for k, v in CITIES.items()}


def skill_regex(skill, extra_aliases=()):
    """Regex for a canonical skill, or for a free-form skill the LLM described."""
    if skill in _SKILL_RX and not extra_aliases:
        return _SKILL_RX[skill]
    aliases = list(SKILLS.get(skill, {}).get("aliases", []))
    aliases += [re.escape(a.lower()) for a in extra_aliases if a]
    if not aliases:
        aliases = [re.escape(skill.replace("_", " "))]
    return _rx(aliases)


def find_skills(text):
    return [k for k, rx in _SKILL_RX.items() if rx.search(text or "")]


def adjacent(skill):
    return SKILLS.get(skill, {}).get("adjacent", [])


def normalize_skill(name):
    """Map a free-text skill name to a canonical key if we know it."""
    name = (name or "").strip().lower()
    if name in SKILLS:
        return name
    hits = find_skills(name)
    return hits[0] if len(hits) == 1 else name.replace(" ", "_")


def normalize_city(text):
    if not text:
        return None
    for k, rx in _CITY_RX.items():
        if rx.search(text):
            return k
    return text.strip().lower()


def find_cities(text):
    return [k for k, rx in _CITY_RX.items() if rx.search(text or "")]
