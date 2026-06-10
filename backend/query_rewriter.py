# query_rewriter.py
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
import os

class QueryRewriter:
    def __init__(self, groq_api_key: str = None):
        self.llm = ChatGroq(
            model="llama-3.1-8b-instant",
            groq_api_key=groq_api_key or os.getenv("GROQ_API_KEY"),
            temperature=0.1
        )
        
    def rewrite(self, question: str, chat_history: list) -> str:
        """'Ab iski Q3 se compare karo' ko expand karega standalone question mein"""
        
        # Chat history ko formatted string mein badlo
        history_text = ""
        for msg in chat_history[-4:]:  # Last 4 messages only (context length save)
            role = "User" if msg['role'] == 'human' else 'Assistant'
            history_text += f"{role}: {msg['content']}\n"
        
        prompt = PromptTemplate.from_template("""
        Given the following conversation history and a follow-up question,
        rewrite the follow-up question to be a standalone question that makes sense without the history.
        
        Conversation History:
        {history_text}
        
        Follow-up Question: {question}
        
        Standalone Question (rewrite only, no extra text):
        """)
        
        chain = prompt | self.llm
        result = chain.invoke({
            "history_text": history_text,
            "question": question
        })
        
        rewritten = result.content.strip()
        print(f"✏️ Query rewritten: '{question}' → '{rewritten}'")
        return rewritten