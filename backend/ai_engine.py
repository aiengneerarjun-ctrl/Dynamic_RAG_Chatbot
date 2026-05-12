from dotenv import load_dotenv

load_dotenv()

from typing import TypedDict, Annotated

from langchain_openai import ChatOpenAI

from langchain_core.messages import HumanMessage

from langgraph.graph import (
    StateGraph,
    START,
    END
)

from langgraph.graph.message import add_messages

from langgraph.checkpoint.memory import MemorySaver

from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from langchain_openai import OpenAIEmbeddings

from langchain_community.vectorstores import FAISS

from langchain_community.tools import DuckDuckGoSearchRun


# -------------------
# LLM
# -------------------

llm = ChatOpenAI(
    model="gpt-4.1-mini"
)


# -------------------
# INTERNET SEARCH TOOL
# -------------------

search_tool = DuckDuckGoSearchRun()


# -------------------
# Memory
# -------------------

memory = MemorySaver()


# -------------------
# VECTORSTORE
# -------------------

vectorstore = None

retriever = None


# -------------------
# LOAD PDF FUNCTION
# -------------------

def load_pdf(pdf_path):

    global vectorstore
    global retriever

    loader = PyPDFLoader(pdf_path)

    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    split_docs = splitter.split_documents(docs)

    embeddings = OpenAIEmbeddings()

    vectorstore = FAISS.from_documents(
        split_docs,
        embeddings
    )

    retriever = vectorstore.as_retriever()

    return "PDF Loaded Successfully"


# -------------------
# STATE
# -------------------

class ChatState(TypedDict):

    messages: Annotated[list, add_messages]

    decision: str
    chat_history: str


# -------------------
# RAG NODE
# -------------------

def rag_chatbot_node(state):

    messages = state["messages"]

    question = messages[-1].content

    retrieved_docs = retriever.invoke(
        question
    )

    context = "\n".join([
        doc.page_content
        for doc in retrieved_docs
    ])
    state["chat_history"]= "\n".join(
        [msg.content for msg in messages[:-1]])
    prompt = f"""
    Answer from context.
    chat_history:
    {state["chat_history"]}
    Context:
    {context}

    Question:
    {question}
    """

    result = llm.invoke(prompt)

    return {
        "messages": [result]
    }


# -------------------
# INTERNET NODE
# -------------------

from duckduckgo_search.exceptions import RatelimitException

def internet_node(state: ChatState):

    messages = state["messages"]

    user_question = messages[-1].content
    state["chat_history"]= "\n".join(
        [msg.content for msg in messages[:-1]])
    try:

        internet_result = search_tool.run(user_question)

    except RatelimitException:

        internet_result = "Internet search is temporarily busy. Please try again later."

    except Exception as e:

        internet_result = f"Search Error: {str(e)}"

    prompt = f"""
    chat_history:
    {state["chat_history"]}
    User Question:
    {user_question}

    Internet Result:
    {internet_result}

    Give clean answer.
    """

    response = llm.invoke(prompt)

    return {
        "messages": [response]
    }

# -------------------
# NORMAL NODE
# -------------------

def normal_chatbot_node(state):

    messages = state["messages"]
    state["chat_history"]= "\n".join(
        [msg.content for msg in messages[:-1]])
    
    result = llm.invoke(messages)

    return {
        "messages": [result]
    }


# -------------------
# ROUTER
# -------------------

def router_node(state):

    messages = state["messages"]

    question = messages[-1].content
    state["chat_history"]= "\n".join(
        [msg.content for msg in messages[:-1]])
    router_prompt = f"""
    You are an intelligent AI router.

Your task is to decide where the user's question should go.

Available routes:

1. rag
Use this when the question requires information
from uploaded personal documents, PDFs, resumes,
notes, company files, or user-specific data.

Examples:
- what is my name
- tell me about my skills
- what projects have I made
- summarize my PDF
- what is written in my document
- explain my uploaded notes
- what technologies do I know
- tell me about my resume
- what is my phone number
- what is my education

2. internet
Use this for:
- latest news
- current events
- live data
- stock prices
- weather
- sports scores
- trending topics
- today's updates
- recent AI news

Examples:
- today's news
- weather today
- IPL score
- bitcoin price now
- latest AI updates
- who won today's match

3. normal
Use for general knowledge and conversations.

Examples:
- what is python
- explain machine learning
- what is AI
- write code in javascript
- explain OOPs

Important:
If the question refers to:
- my
- mine
- my document
- uploaded file
- resume
- profile
- personal information

then prefer:
rag
chat_history:
{state["chat_history"]}
Question:
{question}

Reply ONLY:
rag
internet
normal
"""

    response = llm.invoke(router_prompt)

    decision = response.content.strip().lower()

    return {
        "decision": decision
    }


# -------------------
# ROUTE
# -------------------

def route_decision(state):

    if state["decision"] == "rag":

        return "rag"

    if state["decision"] == "internet":

        return "internet"

    return "normal"


# -------------------
# GRAPH
# -------------------

graph = StateGraph(ChatState)

graph.add_node(
    "router_node",
    router_node
)

graph.add_node(
    "rag_chatbot_node",
    rag_chatbot_node
)

graph.add_node(
    "internet_node",
    internet_node
)

graph.add_node(
    "normal_chatbot_node",
    normal_chatbot_node
)

graph.add_edge(
    START,
    "router_node"
)

graph.add_conditional_edges(
    "router_node",
    route_decision,
    {
        "rag": "rag_chatbot_node",
        "internet": "internet_node",
        "normal": "normal_chatbot_node"
    }
)

graph.add_edge(
    "rag_chatbot_node",
    END
)

graph.add_edge(
    "internet_node",
    END
)

graph.add_edge(
    "normal_chatbot_node",
    END
)

model = graph.compile(
    checkpointer=memory
)


# -------------------
# MAIN FUNCTION
# -------------------

def ask_ai(message):

    result = model.invoke(

        {
            "messages": [
                HumanMessage(content=message)
            ]
        },

        config={
            "configurable": {
                "thread_id": "user_1"
            }
        }

    )

    return result["messages"][-1].content