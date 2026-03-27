"""Supervisor Agent — LangGraph orchestrator that routes queries to specialized agents."""

import logging
import time
from typing import Annotated, Any, TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from src.agents.analyst import AnalystAgent
from src.agents.extractor import ExtractorAgent
from src.agents.report_writer import ReportWriterAgent
from src.agents.researcher import ResearcherAgent
from src.core.prompts import INTENT_CLASSIFIER_PROMPT
from src.core.vector_store import VectorStoreManager
from src.models.schemas import QueryResponse, SourceCitation

logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    """State schema for the LangGraph supervisor workflow."""

    messages: Annotated[list, add_messages]
    query: str
    intent: str  # "question", "extract", "analyze", "report"
    context_documents: list[dict]
    agent_outputs: dict[str, Any]
    final_response: str


class SupervisorAgent:
    """Orchestrates the multi-agent pipeline using LangGraph."""

    def __init__(self, llm: ChatAnthropic, vector_store: VectorStoreManager) -> None:
        """Initialize the supervisor with all sub-agents."""
        self.llm = llm
        self.vector_store = vector_store

        # Initialize sub-agents
        self.researcher = ResearcherAgent(llm, vector_store)
        self.extractor = ExtractorAgent(llm, vector_store)
        self.analyst = AnalystAgent(llm)
        self.report_writer = ReportWriterAgent(llm)

        # Build the graph
        self.graph = self._build_graph()

    def _build_graph(self) -> Any:
        """Construct the LangGraph StateGraph workflow."""
        graph = StateGraph(AgentState)

        # Add nodes
        graph.add_node("classify_intent", self._classify_intent_node)
        graph.add_node("researcher", self._researcher_node)
        graph.add_node("extractor", self._extractor_node)
        graph.add_node("analyst", self._analyst_node)
        graph.add_node("report_writer", self._report_writer_node)
        graph.add_node("synthesize", self._synthesize_node)

        # Entry edge
        graph.add_edge(START, "classify_intent")

        # Route from intent classification to the appropriate agent
        graph.add_conditional_edges(
            "classify_intent",
            self._route_by_intent,
            {
                "researcher": "researcher",
                "extractor": "extractor",
            },
        )

        # After researcher, decide next step based on intent
        graph.add_conditional_edges(
            "researcher",
            self._route_after_research,
            {
                "synthesize": "synthesize",
                "analyst": "analyst",
            },
        )

        # After extractor, always synthesize
        graph.add_edge("extractor", "synthesize")

        # After analyst, decide if report is needed
        graph.add_conditional_edges(
            "analyst",
            self._route_after_analysis,
            {
                "synthesize": "synthesize",
                "report_writer": "report_writer",
            },
        )

        # After report writer, synthesize
        graph.add_edge("report_writer", "synthesize")

        # Synthesize is the terminal node
        graph.add_edge("synthesize", END)

        return graph.compile()

    # --- Node implementations ---

    async def _classify_intent_node(self, state: AgentState) -> dict:
        """Classify the user query into an intent category."""
        query = state["query"]
        intent = state.get("intent", "")

        # If intent was pre-set (non-auto mode), skip classification
        if intent and intent != "auto":
            logger.info("Intent pre-set to '%s'", intent)
            return {"intent": intent}

        messages = [
            SystemMessage(content=INTENT_CLASSIFIER_PROMPT),
            HumanMessage(content=query),
        ]

        response = await self.llm.ainvoke(messages)
        raw = response.content if isinstance(response.content, str) else str(response.content)
        classified = raw.strip().lower()

        # Validate — default to "question" if unrecognized
        valid_intents = {"question", "extract", "analyze", "report"}
        if classified not in valid_intents:
            logger.warning("Unrecognized intent '%s', defaulting to 'question'", classified)
            classified = "question"

        logger.info("Classified intent: '%s'", classified)
        return {"intent": classified}

    def _route_by_intent(self, state: AgentState) -> str:
        """Route to the first agent based on classified intent."""
        intent = state["intent"]
        if intent == "extract":
            return "extractor"
        # question, analyze, and report all start with the researcher
        return "researcher"

    async def _researcher_node(self, state: AgentState) -> dict:
        """Run the research agent (RAG pipeline)."""
        result = await self.researcher.research(state["query"])
        agent_outputs = state.get("agent_outputs", {})
        agent_outputs["researcher"] = result
        return {
            "context_documents": result.context_documents,
            "agent_outputs": agent_outputs,
        }

    def _route_after_research(self, state: AgentState) -> str:
        """After research, decide whether to go to analyst or synthesize."""
        intent = state["intent"]
        if intent in ("analyze", "report"):
            return "analyst"
        return "synthesize"

    async def _extractor_node(self, state: AgentState) -> dict:
        """Run the extraction agent."""
        result = await self.extractor.extract(state["query"])
        agent_outputs = state.get("agent_outputs", {})
        agent_outputs["extractor"] = result
        return {
            "context_documents": result.sources,
            "agent_outputs": agent_outputs,
        }

    async def _analyst_node(self, state: AgentState) -> dict:
        """Run the analysis agent on research findings."""
        agent_outputs = state.get("agent_outputs", {})
        research_output = agent_outputs.get("researcher")
        extraction_output = agent_outputs.get("extractor")

        result = await self.analyst.analyze(
            research_output=research_output,
            extraction_output=extraction_output,
            query=state["query"],
        )
        agent_outputs["analyst"] = result
        return {"agent_outputs": agent_outputs}

    def _route_after_analysis(self, state: AgentState) -> str:
        """After analysis, decide whether to write a report or synthesize."""
        if state["intent"] == "report":
            return "report_writer"
        return "synthesize"

    async def _report_writer_node(self, state: AgentState) -> dict:
        """Run the report writer agent."""
        agent_outputs = state.get("agent_outputs", {})
        research_output = agent_outputs["researcher"]
        analysis_output = agent_outputs["analyst"]
        extraction_output = agent_outputs.get("extractor")

        result = await self.report_writer.write_report(
            research=research_output,
            analysis=analysis_output,
            extraction=extraction_output,
        )
        agent_outputs["report_writer"] = result
        return {"agent_outputs": agent_outputs}

    async def _synthesize_node(self, state: AgentState) -> dict:
        """Combine all agent outputs into the final response."""
        agent_outputs = state.get("agent_outputs", {})
        intent = state["intent"]

        # Determine the primary answer
        if "report_writer" in agent_outputs:
            answer = agent_outputs["report_writer"].report_markdown
        elif "analyst" in agent_outputs:
            answer = agent_outputs["analyst"].analysis
        elif "researcher" in agent_outputs:
            answer = agent_outputs["researcher"].answer
        elif "extractor" in agent_outputs:
            import json
            answer = json.dumps(agent_outputs["extractor"].extracted_data, indent=2)
        else:
            answer = "No agent produced output."

        return {"final_response": answer}

    # --- Public API ---

    async def run(self, query: str, mode: str = "auto") -> QueryResponse:
        """Execute the full agent pipeline.

        Args:
            query: The user's query.
            mode: "auto" for intent classification, or force a specific mode.

        Returns:
            QueryResponse with the answer, sources, and agent trace.
        """
        start = time.time()

        # Map mode to intent (auto means the classifier decides)
        intent = mode if mode != "auto" else "auto"

        initial_state: AgentState = {
            "messages": [],
            "query": query,
            "intent": intent,
            "context_documents": [],
            "agent_outputs": {},
            "final_response": "",
        }

        final_state = await self.graph.ainvoke(initial_state)

        # Build response
        agent_outputs = final_state.get("agent_outputs", {})
        agent_trace = list(agent_outputs.keys())

        # Collect sources from researcher or extractor
        sources: list[SourceCitation] = []
        if "researcher" in agent_outputs:
            sources = agent_outputs["researcher"].sources
        elif "extractor" in agent_outputs:
            sources = agent_outputs["extractor"].sources

        # Collect extracted data if available
        extracted_data = None
        if "extractor" in agent_outputs:
            extracted_data = agent_outputs["extractor"].extracted_data

        elapsed = time.time() - start
        logger.info("Supervisor completed in %.2fs, agents: %s", elapsed, agent_trace)

        return QueryResponse(
            answer=final_state.get("final_response", ""),
            sources=sources,
            extracted_data=extracted_data,
            agent_trace=agent_trace,
            processing_time_seconds=round(elapsed, 3),
        )
