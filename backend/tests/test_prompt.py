from langchain_core.messages import HumanMessage, SystemMessage

from backend.rag_chain import REFUSAL, build_messages
from langchain_core.documents import Document


def test_context_is_in_the_user_message_not_the_system_message():
    chunks = [Document(page_content="section 15 penalty", metadata={"filename": "DPDP.pdf", "page": 21, "doc_id": "d"})]
    messages = build_messages("What is the penalty?", chunks, ["IT_Act.pdf"])
    system = messages[0]
    human = messages[1]
    assert isinstance(system, SystemMessage)
    assert isinstance(human, HumanMessage)
    assert "section 15 penalty" not in system.content
    assert "section 15 penalty" in human.content
    assert "[1] (DPDP.pdf, p. 21)" in human.content
    assert "IT_Act.pdf" in human.content
    assert REFUSAL in system.content
