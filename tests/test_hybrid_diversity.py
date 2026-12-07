"""Tests for the per-document diversity cap and sibling expansion added
to the hybrid retriever (2026-06-04). These are pure-function tests on
the helpers; the SQL-touching expansion path is covered separately by
the integration suite."""
from __future__ import annotations

from unittest.mock import patch

from retrieval.hybrid import SearchHit, _cap_per_document, _expand_with_siblings


def _h(section_id: int, document_id: int, score: float = 1.0,
       rerank_score: float | None = None, section_text: str = "x") -> SearchHit:
    return SearchHit(
        section_id=section_id, document_id=document_id,
        council_code="E04000001", council_name="Millbrook Town Council",
        document_title="Doc", document_type="minutes", document_date=None,
        section_ref=f"S{section_id}", section_title="T",
        section_text=section_text,
        rrf_score=score, vector_similarity=None, keyword_rank=None,
        rerank_score=rerank_score,
    )


# --- _cap_per_document ---

def test_cap_per_document_keeps_top_n_per_doc():
    hits = [_h(1, doc) for doc in [10, 10, 10, 10, 20, 20]]
    capped = _cap_per_document(hits, cap=2)
    doc_counts: dict[int, int] = {}
    for h in capped:
        doc_counts[h.document_id] = doc_counts.get(h.document_id, 0) + 1
    assert doc_counts[10] == 2
    assert doc_counts[20] == 2
    # Total = 4 (2 + 2), original was 6
    assert len(capped) == 4


def test_cap_per_document_preserves_input_order():
    hits = [_h(i, doc) for i, doc in enumerate([10, 20, 10, 30, 10, 20])]
    capped = _cap_per_document(hits, cap=2)
    # Walking the input list: doc 10 (kept), 20 (kept), 10 (kept), 30 (kept),
    # 10 (DROPPED — over cap), 20 (kept). Result preserves the input
    # ordering of the surviving items.
    doc_ids = [h.document_id for h in capped]
    assert doc_ids == [10, 20, 10, 30, 20]


def test_cap_per_document_no_cap_returns_input_unchanged():
    hits = [_h(i, doc) for i, doc in enumerate([10, 10, 20])]
    assert _cap_per_document(hits, cap=None) is hits or _cap_per_document(hits, cap=None) == hits
    assert _cap_per_document(hits, cap=0) == hits


def test_cap_per_document_empty_input_returns_empty():
    assert _cap_per_document([], cap=3) == []


def test_cap_per_document_cap_larger_than_doc_count_keeps_everything():
    hits = [_h(i, 99) for i in range(3)]
    assert _cap_per_document(hits, cap=10) == hits


# --- _expand_with_siblings (DB-mocked) ---

def test_expand_with_siblings_zero_neighbours_passes_through():
    hits = [_h(1, 10)]
    assert _expand_with_siblings(hits, 0) is hits
    assert _expand_with_siblings(hits, None) is hits


def test_expand_with_siblings_empty_hits_passes_through():
    assert _expand_with_siblings([], 1) == []


def test_expand_with_siblings_inserts_neighbours_after_each_hit():
    """A hit on section 5 of doc 10 should pull in 4 and 6 (neighbours=1)."""
    hits = [_h(5, 10), _h(15, 20)]

    # Mock the DB call. We return a context-manager whose .execute returns
    # objects with .all(); first call resolves parent orders, second
    # returns neighbour rows.
    class _FakeSection:
        def __init__(self, section_id, section_order, document_id):
            self.section_id = section_id
            self.section_order = section_order
            self.document_id = document_id
            self.section_ref = f"S{section_id}"
            self.section_title = "T"
            self.section_text = f"text {section_id}"

    class _FakeDoc:
        def __init__(self, document_id):
            self.document_id = document_id
            self.document_title = "Doc"
            self.document_type = "minutes"
            self.document_date = None

    class _FakeCouncil:
        council_code = "E04000001"
        council_name = "Millbrook Town Council"

    parent_orders_by_doc = {
        10: [(5, 100)],   # section_id=5 at order 100
        20: [(15, 200)],
    }
    siblings_by_doc = {
        10: [
            (_FakeSection(4, 99, 10), _FakeDoc(10), _FakeCouncil()),
            (_FakeSection(6, 101, 10), _FakeDoc(10), _FakeCouncil()),
        ],
        20: [
            (_FakeSection(14, 199, 20), _FakeDoc(20), _FakeCouncil()),
            (_FakeSection(16, 201, 20), _FakeDoc(20), _FakeCouncil()),
        ],
    }

    class _FakeResult:
        def __init__(self, rows):
            self._rows = rows

        def all(self):
            return self._rows

    class _FakeDb:
        def __init__(self):
            self.call = 0

        def execute(self, stmt):
            # Alternates parent-order lookup, then sibling lookup, per document.
            self.call += 1
            if self.call == 1:
                return _FakeResult(parent_orders_by_doc[10])
            if self.call == 2:
                return _FakeResult(siblings_by_doc[10])
            if self.call == 3:
                return _FakeResult(parent_orders_by_doc[20])
            if self.call == 4:
                return _FakeResult(siblings_by_doc[20])
            return _FakeResult([])

    class _FakeContext:
        def __enter__(self):
            return _FakeDb()
        def __exit__(self, *a):
            return False

    with patch("retrieval.hybrid.get_db", return_value=_FakeContext()):
        out = _expand_with_siblings(hits, neighbours=1)

    # Expected order: hit 5, sibling 4, sibling 6, hit 15, sibling 14, sibling 16
    section_ids = [h.section_id for h in out]
    assert section_ids == [5, 4, 6, 15, 14, 16]
    # Siblings inherit rrf_score from their parent and have no rerank_score
    siblings = [h for h in out if h.section_id in (4, 6, 14, 16)]
    for s in siblings:
        assert s.rerank_score is None


def test_expand_with_siblings_skips_already_present_section_ids():
    """If the hits list already contains the neighbour, don't fetch it
    again or insert a duplicate."""
    # Two hits in the same document, adjacent: section 5 and section 6.
    # With neighbours=1, sibling-expansion would normally pull section 4
    # (before 5) and section 7 (after 6); section 6 is already in the list
    # so must not be duplicated.
    hits = [_h(5, 10), _h(6, 10)]

    class _FakeSection:
        def __init__(self, section_id, section_order, document_id):
            self.section_id = section_id
            self.section_order = section_order
            self.document_id = document_id
            self.section_ref = f"S{section_id}"
            self.section_title = "T"
            self.section_text = f"text {section_id}"

    class _FakeDoc:
        def __init__(self, document_id):
            self.document_id = document_id
            self.document_title = "Doc"
            self.document_type = "minutes"
            self.document_date = None

    class _FakeCouncil:
        council_code = "E04000001"
        council_name = "Millbrook Town Council"

    class _FakeResult:
        def __init__(self, rows): self._rows = rows
        def all(self): return self._rows

    class _FakeDb:
        def __init__(self): self.call = 0
        def execute(self, stmt):
            self.call += 1
            if self.call == 1:
                # parent_orders for sections 5 and 6
                return _FakeResult([(5, 100), (6, 101)])
            if self.call == 2:
                # neighbour rows: candidates 99, 100, 101, 102 — only
                # 99 and 102 are NEW (100 and 101 already in hits)
                return _FakeResult([
                    (_FakeSection(4, 99, 10), _FakeDoc(10), _FakeCouncil()),
                    (_FakeSection(7, 102, 10), _FakeDoc(10), _FakeCouncil()),
                ])
            return _FakeResult([])

    class _FakeContext:
        def __enter__(self): return _FakeDb()
        def __exit__(self, *a): return False

    with patch("retrieval.hybrid.get_db", return_value=_FakeContext()):
        out = _expand_with_siblings(hits, neighbours=1)

    section_ids = [h.section_id for h in out]
    # No duplicates of section 5 or 6
    assert section_ids.count(5) == 1
    assert section_ids.count(6) == 1
    # 4 inserted after 5 (the original neighbour); 7 inserted after 6
    assert 4 in section_ids
    assert 7 in section_ids
