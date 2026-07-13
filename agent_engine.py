__import__("pysqlite3")
import sys
sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")


import operator
from typing import Annotated, List, Literal, TypedDict

from ddgs import DDGS
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

MAX_ITERATIONS = 3

SEED_DOCUMENTS: List[str] = [
    (
        "Project: CNN-Based Leukemia Detection System. Architecture: transfer learning "
        "pipeline built on a VGG16 convolutional backbone pretrained on ImageNet, with the "
        "top classification head replaced by a GlobalAveragePooling2D layer, a Dense(256, "
        "activation='relu') layer, a Dropout(0.5) regularization layer, and a final "
        "Dense(2, activation='softmax') output layer for binary classification between "
        "healthy leukocytes and blast (leukemic) cells. Training data: microscopic blood "
        "smear images resized to 224x224x3, augmented with rotation, horizontal flip, and "
        "zoom to combat class imbalance. Optimizer: Adam with a learning rate of 1e-4 and "
        "a ReduceLROnPlateau callback. Loss function: categorical crossentropy. Result: the "
        "model achieved a peak validation accuracy of 98.4% after 35 epochs, with a "
        "validation F1-score of 0.978 and an AUC-ROC of 0.991, substantially outperforming "
        "a baseline ResNet50 variant which plateaued at 94.1% validation accuracy on the "
        "same held-out split."
    ),
    (
        "Project: Smart Resume Screening Automation Pipeline. Text preprocessing stage: "
        "raw resume PDFs are parsed to plain text, then processed through NLTK for "
        "tokenization, stopword removal using the NLTK English stopword corpus, and "
        "Porter stemming to normalize inflected words. Named entities such as skills, "
        "degrees, and job titles are extracted via a custom NLTK-based chunker built on "
        "regex-tagged part-of-speech patterns. Feature representation: cleaned tokens are "
        "vectorized using TF-IDF with a maximum of 5000 features and bigram support. "
        "Classification layer: a Scikit-Learn KNeighborsClassifier (KNN) with n_neighbors=7 "
        "and distance-weighted voting is trained to rank resumes against a target job "
        "description embedding, using cosine distance as the similarity metric. "
        "Evaluation: the pipeline achieved a precision of 0.91 and recall of 0.87 when "
        "identifying resumes matching senior backend engineering roles, reducing manual "
        "screening time by an estimated 76% in internal benchmarking against a 500-resume "
        "test corpus."
    ),
    (
        "Topic: Low-Level Agent State Graph Reflection Loop Topologies. In a self-"
        "correcting agentic graph, the reflection loop is implemented as a cyclic subgraph "
        "where a 'generator' node produces a candidate output and a 'critic' node scores "
        "that output against grounding evidence. The state object carries an explicit "
        "'iteration_count' integer field that increments each time the critic rejects the "
        "candidate and control flow is routed backward to a 'refine' node. Conditional "
        "edges evaluate the iteration_count against a hard MAX_ITERATIONS ceiling on every "
        "pass through the critic; once the ceiling is reached, the conditional edge "
        "deterministically routes to a terminal 'escalate' node regardless of the critic's "
        "verdict, guaranteeing the graph cannot loop indefinitely. This topology is "
        "distinct from a simple retry loop because the refine node mutates the working "
        "query or intermediate artifact on each pass rather than blindly repeating the "
        "same operation, which improves the odds of convergence within the loop budget."
    ),
]


class RouteQuery(BaseModel):
    datasource: Literal["vectorstore", "web_search"] = Field(
        description=(
            "Given a user question, choose 'vectorstore' if it relates to the internal "
            "technical knowledge base (leukemia detection CNN, resume screening NLP "
            "pipeline, or agent state graph reflection topologies). Choose 'web_search' "
            "if it requires real-time, current-events, or general-world information."
        )
    )


class GradeDocuments(BaseModel):
    binary_score: Literal["yes", "no"] = Field(
        description="'yes' if the retrieved chunk is relevant to the user question, otherwise 'no'."
    )


class GradeHallucinations(BaseModel):
    binary_score: Literal["yes", "no"] = Field(
        description="'yes' if the generation is fully grounded in the provided facts, otherwise 'no'."
    )


class GradeAnswer(BaseModel):
    binary_score: Literal["yes", "no"] = Field(
        description="'yes' if the generation actually resolves the user's question, otherwise 'no'."
    )


class RewrittenQuery(BaseModel):
    rewritten_query: str = Field(
        description="A clearer, more specific rewrite of the original question optimized for retrieval."
    )


class GraphState(TypedDict):
    question: str
    original_question: str
    generation: str
    documents: List[str]
    iteration_count: int
    route_decision: str
    last_source: str
    hallucination_grade: str
    answer_grade: str
    audit_log: Annotated[List[str], operator.add]


ROUTER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an expert query router for an agentic RAG system. The internal vector "
            "database contains specialized technical documentation about deep-learning "
            "engineering projects, specifically: a CNN-based leukemia detection model built "
            "on a VGG16 backbone, a Smart Resume Screening pipeline built with NLTK and a "
            "Scikit-Learn KNN classifier, and low-level architectural notes on agent state "
            "graph reflection loop topologies. Route a question to 'vectorstore' if it "
            "plausibly relates to any of these specialized technical topics. Route to "
            "'web_search' if the question asks about real-time events, current facts, "
            "general knowledge, or anything outside the scope of the internal knowledge base.",
        ),
        ("human", "{question}"),
    ]
)

DOC_GRADER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict relevance grader. Given a user question and a single retrieved "
            "text chunk, determine whether the chunk contains information that is genuinely "
            "useful for answering the question. Respond 'yes' only if the chunk has clear "
            "semantic or keyword overlap with the question's intent. Respond 'no' if the "
            "chunk is off-topic noise.",
        ),
        ("human", "Retrieved chunk:\n\n{document}\n\nUser question: {question}"),
    ]
)

HALLUCINATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict hallucination critic. Compare the generated answer against the "
            "provided set of grounding facts. Respond 'yes' if every factual assertion in the "
            "generation is directly supported by the grounding facts. Respond 'no' if the "
            "generation includes claims, numbers, or assertions that are not present in or "
            "cannot be inferred from the grounding facts.",
        ),
        ("human", "Grounding facts:\n\n{documents}\n\nGeneration to evaluate:\n\n{generation}"),
    ]
)

ANSWER_GRADER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict answer-usefulness grader. Determine whether the generated answer "
            "actually resolves the user's original question. Respond 'yes' if it directly and "
            "adequately addresses the question's intent. Respond 'no' if it is evasive, "
            "off-topic, or incomplete.",
        ),
        ("human", "User question: {question}\n\nGenerated answer:\n\n{generation}"),
    ]
)

REWRITER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a query optimization specialist. Rewrite the given user question into a "
            "clearer, more specific, and more retrievable search query that preserves the "
            "original intent while improving the odds of surfacing precise, factually grounded "
            "results from either a vector database or a web search engine. Do not answer the "
            "question, only rewrite it.",
        ),
        ("human", "Original question: {question}"),
    ]
)

GENERATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a precise technical assistant for an agentic RAG platform. Answer the "
            "user's question using ONLY the facts provided in the context below. Do not "
            "invent, extrapolate, or assert any fact that is not explicitly present in the "
            "context. If the context is insufficient to fully answer the question, clearly "
            "state what is missing rather than guessing.",
        ),
        ("human", "Context:\n\n{context}\n\nQuestion: {question}"),
    ]
)


class AgenticRAGEngine:
    def __init__(self, api_key: str):
        if not api_key:
            raise ValueError("A valid Google AI Studio API key is required to initialize the engine.")
        self.api_key = api_key
        self._init_vectorstore()
        self._init_models()
        self.graph = self._compile_graph()

    def _init_vectorstore(self):
        embedding_model = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=self.api_key,
        )
        seed_docs = [
            Document(page_content=text, metadata={"source": "internal_knowledge_base", "doc_id": f"kb-{i}"})
            for i, text in enumerate(SEED_DOCUMENTS)
        ]
        self.vectorstore = Chroma.from_documents(
            documents=seed_docs,
            embedding=embedding_model,
            collection_name="agentic_rag_internal_kb",
        )
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 4})

    def _init_models(self):
        base_llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=self.api_key,
            temperature=0.0,
        )
        generation_llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=self.api_key,
            temperature=0.3,
        )
        self.router_chain = ROUTER_PROMPT | base_llm.with_structured_output(RouteQuery)
        self.doc_grader_chain = DOC_GRADER_PROMPT | base_llm.with_structured_output(GradeDocuments)
        self.hallucination_chain = HALLUCINATION_PROMPT | base_llm.with_structured_output(GradeHallucinations)
        self.answer_grader_chain = ANSWER_GRADER_PROMPT | base_llm.with_structured_output(GradeAnswer)
        self.rewriter_chain = REWRITER_PROMPT | base_llm.with_structured_output(RewrittenQuery)
        self.generation_chain = GENERATION_PROMPT | generation_llm | StrOutputParser()

    def route_question_node(self, state: GraphState) -> dict:
        question = state["question"]
        route = self.router_chain.invoke({"question": question})
        log_entry = f"[ROUTER] Classified query as requiring the '{route.datasource}' pathway."
        return {"route_decision": route.datasource, "audit_log": [log_entry]}

    def retrieve_node(self, state: GraphState) -> dict:
        question = state["question"]
        retrieved = self.retriever.invoke(question)
        documents = [doc.page_content for doc in retrieved]
        log_entry = f"[RETRIEVE] Pulled {len(documents)} chunk(s) from internal vector index for query: '{question}'"
        return {"documents": documents, "last_source": "vectorstore", "audit_log": [log_entry]}

    def web_search_node(self, state: GraphState) -> dict:
        question = state["question"]
        results_text: List[str] = []
        try:
            with DDGS() as ddgs:
                raw_results = list(ddgs.text(question, max_results=4))
            for r in raw_results:
                title = r.get("title", "")
                body = r.get("body", "")
                href = r.get("href", "")
                results_text.append(f"{title}: {body} (source: {href})")
        except Exception as exc:
            results_text = [f"Web search failed to return usable results due to: {exc}"]
        log_entry = f"[WEB_SEARCH] Retrieved {len(results_text)} live result(s) from DuckDuckGo for query: '{question}'"
        return {"documents": results_text, "last_source": "web_search", "audit_log": [log_entry]}

    def grade_documents_node(self, state: GraphState) -> dict:
        question = state["question"]
        documents = state["documents"]
        relevant_docs: List[str] = []
        for doc in documents:
            grade = self.doc_grader_chain.invoke({"question": question, "document": doc})
            if grade.binary_score == "yes":
                relevant_docs.append(doc)
        log_entry = (
            f"[GRADE_DOCUMENTS] Evaluated {len(documents)} chunk(s); {len(relevant_docs)} judged "
            f"relevant, {len(documents) - len(relevant_docs)} discarded as noise."
        )
        return {"documents": relevant_docs, "audit_log": [log_entry]}

    def generate_node(self, state: GraphState) -> dict:
        question = state["question"]
        documents = state["documents"]
        context = "\n\n".join(documents) if documents else "No supporting context was retrieved."
        generation = self.generation_chain.invoke({"context": context, "question": question})
        log_entry = f"[GENERATE] Drafted a response using {len(documents)} context chunk(s)."
        return {"generation": generation, "audit_log": [log_entry]}

    def critique_node(self, state: GraphState) -> dict:
        documents = state["documents"]
        generation = state["generation"]
        question = state["question"]
        context = "\n\n".join(documents) if documents else "No supporting context was retrieved."
        hallucination_grade = self.hallucination_chain.invoke({"documents": context, "generation": generation})
        answer_grade = self.answer_grader_chain.invoke({"question": question, "generation": generation})
        log_entry = (
            f"[CRITIC] Hallucination check: "
            f"{'GROUNDED' if hallucination_grade.binary_score == 'yes' else 'UNGROUNDED'}. "
            f"Answer relevance check: "
            f"{'ADDRESSES QUESTION' if answer_grade.binary_score == 'yes' else 'DOES NOT ADDRESS QUESTION'}."
        )
        return {
            "hallucination_grade": hallucination_grade.binary_score,
            "answer_grade": answer_grade.binary_score,
            "audit_log": [log_entry],
        }

    def refine_query_node(self, state: GraphState) -> dict:
        new_iteration = state["iteration_count"] + 1
        rewritten = self.rewriter_chain.invoke({"question": state["question"]})
        log_entry = (
            f"[REFINE_QUERY] Self-correction loop #{new_iteration}: rewrote query from "
            f"'{state['question']}' -> '{rewritten.rewritten_query}'"
        )
        return {
            "question": rewritten.rewritten_query,
            "iteration_count": new_iteration,
            "audit_log": [log_entry],
        }

    def escalate_node(self, state: GraphState) -> dict:
        log_entry = (
            f"[ESCALATE] Self-correction threshold ({MAX_ITERATIONS} loops) exceeded. "
            f"Terminating graph cycle to protect the token budget."
        )
        fallback_message = (
            "I attempted multiple rounds of retrieval, grading, and self-correction but could "
            "not produce a response I could fully verify against reliable context within my "
            "safety budget. To protect your API quota, I am stopping here. Please try "
            "rephrasing your question with more specific detail, or ask about a narrower "
            "aspect of the topic."
        )
        return {"generation": fallback_message, "audit_log": [log_entry]}

    def decide_route(self, state: GraphState) -> str:
        return state["route_decision"]

    def decide_after_grading(self, state: GraphState) -> str:
        if state["documents"]:
            return "generate"
        if state["iteration_count"] >= MAX_ITERATIONS:
            return "escalate"
        if state.get("last_source") != "web_search":
            return "web_search"
        return "refine"

    def decide_after_generation(self, state: GraphState) -> str:
        if state["iteration_count"] >= MAX_ITERATIONS:
            return "escalate"
        if state["hallucination_grade"] == "no":
            return "refine"
        if state["answer_grade"] == "no":
            return "refine"
        return "useful"

    def _compile_graph(self):
        workflow = StateGraph(GraphState)
        workflow.add_node("route_question", self.route_question_node)
        workflow.add_node("retrieve", self.retrieve_node)
        workflow.add_node("web_search", self.web_search_node)
        workflow.add_node("grade_documents", self.grade_documents_node)
        workflow.add_node("generate", self.generate_node)
        workflow.add_node("critique", self.critique_node)
        workflow.add_node("refine_query", self.refine_query_node)
        workflow.add_node("escalate", self.escalate_node)

        workflow.set_entry_point("route_question")
        workflow.add_conditional_edges(
            "route_question",
            self.decide_route,
            {"vectorstore": "retrieve", "web_search": "web_search"},
        )
        workflow.add_edge("retrieve", "grade_documents")
        workflow.add_edge("web_search", "grade_documents")
        workflow.add_conditional_edges(
            "grade_documents",
            self.decide_after_grading,
            {
                "generate": "generate",
                "web_search": "web_search",
                "refine": "refine_query",
                "escalate": "escalate",
            },
        )
        workflow.add_edge("generate", "critique")
        workflow.add_conditional_edges(
            "critique",
            self.decide_after_generation,
            {"useful": END, "refine": "refine_query", "escalate": "escalate"},
        )
        workflow.add_edge("refine_query", "retrieve")
        workflow.add_edge("escalate", END)
        return workflow.compile()

    def run(self, question: str) -> dict:
        initial_state: GraphState = {
            "question": question,
            "original_question": question,
            "generation": "",
            "documents": [],
            "iteration_count": 0,
            "route_decision": "",
            "last_source": "",
            "hallucination_grade": "",
            "answer_grade": "",
            "audit_log": [],
        }
        final_state = self.graph.invoke(initial_state, config={"recursion_limit": 50})
        return final_state