from app.research.sources import (
    DiscoveredPaper,
    deduplicate_papers,
    parse_arxiv_feed,
    rank_papers,
)

SAMPLE_ARXIV_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2401.12345v1</id>
    <published>2024-01-22T00:00:00Z</published>
    <title>Retrieval-Augmented Generation for Knowledge-Intensive Tasks</title>
    <summary>We study retrieval-augmented generation models combining dense passage retrieval with seq2seq generation.</summary>
    <author><name>Jane Doe</name></author>
    <author><name>John Roe</name></author>
    <link rel="alternate" type="text/html" href="https://arxiv.org/abs/2401.12345v1"/>
    <link title="pdf" rel="related" type="application/pdf" href="https://arxiv.org/pdf/2401.12345v1"/>
    <arxiv:doi>10.1000/rag.2024</arxiv:doi>
  </entry>
</feed>
"""


def test_parse_arxiv_feed():
    papers = parse_arxiv_feed(SAMPLE_ARXIV_XML)
    assert len(papers) == 1
    p = papers[0]
    assert p.external_id == "2401.12345"
    assert p.publication_year == 2024
    assert p.authors == ["Jane Doe", "John Roe"]
    assert p.doi == "10.1000/rag.2024"
    assert "pdf" in (p.pdf_url or "")


def test_deduplicate_and_merge_metadata():
    p1 = DiscoveredPaper(
        title="Retrieval-Augmented Generation Survey",
        authors=["Alice"],
        abstract=None,
        publication_year=2024,
        source="crossref",
        external_id="10.1000/xyz",
        doi="10.1000/xyz",
    )
    p2 = DiscoveredPaper(
        title="Retrieval-Augmented Generation Survey!",
        authors=["Alice", "Bob"],
        abstract="A comprehensive survey of RAG architectures and benchmarks.",
        publication_year=2024,
        source="semantic_scholar",
        external_id="s2-123",
        doi="10.1000/XYZ",
        pdf_url="https://example.org/rag.pdf",
        citation_count=42,
    )
    deduped = deduplicate_papers([p1, p2])
    assert len(deduped) == 1
    merged = deduped[0]
    assert set(merged.all_sources) == {"crossref", "semantic_scholar"}
    assert merged.abstract is not None
    assert merged.pdf_url == "https://example.org/rag.pdf"
    assert merged.citation_count == 42


def test_rank_papers_prefers_relevant_paper():
    relevant = DiscoveredPaper(
        title="Advances in Retrieval-Augmented Generation",
        authors=["A"],
        abstract="Retrieval-augmented generation improves factual accuracy in LLMs.",
        publication_year=2025,
        source="arxiv",
        external_id="2501.00001",
        pdf_url="https://arxiv.org/pdf/2501.00001.pdf",
        citation_count=100,
    )
    unrelated = DiscoveredPaper(
        title="Quantum Chromodynamics on a Lattice",
        authors=["B"],
        abstract="Numerical simulation of quark-gluon plasma.",
        publication_year=2018,
        source="arxiv",
        external_id="1801.00001",
    )
    ranked = rank_papers("latest advancements in retrieval augmented generation", [unrelated, relevant])
    assert ranked[0].external_id == "2501.00001"
    assert ranked[0].relevance_score > ranked[1].relevance_score
