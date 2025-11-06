import os
from typing import Literal, TypedDict, List, final
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langchain_core.documents import Document
from langgraph.types import Command
from langgraph.checkpoint.memory import InMemorySaver
from rag_store import vector_store




load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY is not set")
os.environ["OPENAI_API_KEY"] = api_key



llm = ChatOpenAI(model="gpt-4o", temperature=0, api_key=api_key)

#Create message classification so the AI knows when to retrieve based on the topic of the message.
class MessageIntent(TypedDict):
    query : str
    topic : str 
    intent : Literal["recomandare", "informatie"]

#create state schema for the agent
class AgentState(TypedDict):
    query : str
    documents : List[Document]
    answer : str 
    classification : MessageIntent | None 
   
   



def retrieve_documents(state : AgentState) -> AgentState:
    
    documents = vector_store.similarity_search(state["query"], k=3)
    return {"documents": documents}
  

def decide_retrieval(state : AgentState) -> Command[Literal["generate", "retrieve"]]:
    """Folosește LLM-ul pentru a clasifica mesajul, apoi redirecționează-l corespunzător."""
    structured_llm = llm.with_structured_output(MessageIntent)

    prompt = f"""
    Clasifică întrebarea utilizatorului. Returnează un JSON cu cheile: query, topic, intent.
    Intenții:
        -"recomandare": utilizatorul cere o recomandare din baza de date de probleme
        -"informație": utilizatorul cere o informație factuală

    Întrebare: {state['query']}
    """

    classification = structured_llm.invoke(prompt)  #Get structured response directly as a dict
    intent = classification.get("intent", "")
    
    #Direct command based on classification -> if intent -> RAG; else -> asnwer
    goto = "retrieve" if intent == "recomandare" else "generate"

    return Command(goto=goto, update={"classification": classification})


def generate_answer(state : AgentState) -> AgentState:
    """
    Generează răspunsul pe baza documentelor sau răspunde direct dacă nu este necesar să folosești RAG Store .
    """
    question = state["query"]

    documents = state.get("documents", []) # if nothing is present over here we will get an empty list

    if documents:
        context = "\n\n".join([doc.page_content for doc in documents])
        prompt = f""" 
        Generează răspunsul pe baza documentelor sau răspunde direct dacă nu este necesar să folosești RAG Store.
        Ești un profesionist. Ți se oferă o întrebare și un context.
        Trebuie să răspunzi la întrebare ca un profesor care predă algoritmi și structuri de date, bazându-te pe context.
        Sarcina ta este să recomanzi a doua cea mai bună problemă pe baza răspunsului său. După ce faci acest lucru și îți răspunde,
        trebuie să recomanzi cea mai bună problemă din baza de date. 
        Trebuie să oferi si id-ul din baza de date, pentru fiecare problemă recomandată.
        Întrebare: {question}
        Context: {context}
        Răspuns:
        """
    else:
        prompt = f"""
        Ești un profesionist. Ți se oferă o întrebare.
        Trebuie să răspunzi la întrebare ca un profesor care predă algoritmi și structuri de date.
        Scopul tău este să continui să pui întrebări pentru a-l menține implicat.
        Constant îl întrebi dacă mai are nevoie de informații sau recomandări.
        Întrebare: {question}
        Răspuns:
        """
    ai_msg = llm.invoke(prompt)
    answer_text = getattr(ai_msg, "content", str(ai_msg))
    return {"answer": answer_text}
            

#create Short Memory
checkpointer = InMemorySaver()

#create Graph logic
Graph = StateGraph(AgentState)

#add nodes to the graph
Graph.add_node("decide", decide_retrieval)
Graph.add_node("retrieve", retrieve_documents)
Graph.add_node("generate", generate_answer)

#add edges to the graph
Graph.add_edge(START, "decide")
Graph.add_edge("decide", "retrieve")
Graph.add_edge("decide", "generate")
Graph.add_edge("retrieve", "generate")
Graph.add_edge("generate", END)


app = Graph.compile(checkpointer=checkpointer)

if __name__ == "__main__":
    init_state: AgentState = {
        "query" : " Recomandă-mi o problema cu șirul lui Fibbonaci din baza ta de date",
        "documents": [],
        "answer": "",
        "classification" : None,  
    } 
    final_state = app.invoke(
        init_state,
        config={"configurable": {"thread_id": "demo"}}
    )
    print("Routed intent:", final_state.get("classification", {}).get("intent"))
    print("Answer:\n", final_state["answer"])
