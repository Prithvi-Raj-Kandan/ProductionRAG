def test_harness_imports_fakes():
    from backend.tests.fakes import FakeEmbeddings, FakeLLM, FakeReranker

    vector = FakeEmbeddings().embed_query("section 15")
    assert len(vector) == 32
    assert FakeEmbeddings().embed_query("section 15") == vector
    assert FakeReranker().rerank(model="m", query="penalty", documents=["a penalty clause"])[0]["relevance_score"] > 0
    assert FakeLLM(reply="ok").invoke([]).content == "ok"
