"""BM25 keyword search over profiles, with an optional city filter."""
import math
import re
from collections import Counter

from . import taxonomy
from .profiles import search_text

TOKEN = re.compile(r"[a-z0-9+#]+(?:[./][a-z0-9+#]+)*")


def tokens(text):
    return TOKEN.findall((text or "").lower())


class Index:
    def __init__(self, profiles, k1=1.2, b=0.75):
        self.profiles = profiles
        self.docs = {pid: Counter(tokens(search_text(p))) for pid, p in profiles.items()}
        self.len = {pid: sum(c.values()) for pid, c in self.docs.items()}
        self.avg = sum(self.len.values()) / max(1, len(self.len))
        df = Counter(t for c in self.docs.values() for t in c)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + .5) / (f + .5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    def score(self, pid, q):
        c, L = self.docs[pid], self.len[pid]
        s = 0.0
        for t in q:
            f = c.get(t, 0)
            if f:
                s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
        return s

    def search(self, query, cities=None, limit=20, offset=0):
        q = set(tokens(query))
        hits = []
        for pid, p in self.profiles.items():
            if cities:
                c = taxonomy.normalize_city(p["city"])
                if c not in cities:
                    continue
            s = self.score(pid, q)
            if s > 0:
                hits.append((s, pid))
        hits.sort(key=lambda x: (-x[0], x[1]))
        return [(pid, round(s, 3)) for s, pid in hits[offset:offset + limit]]
