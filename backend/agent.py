# agent.py
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
import json
from datetime import datetime

load_dotenv()

# Import RAG pipeline
from backend.rag_pipeline import OptimizedRAG


def _friendly_llm_error(error: Exception) -> str:
    text = str(error)
    if "organization_restricted" in text or "Organization has been restricted" in text:
        return (
            "The configured Groq API key is restricted for this organization. "
            "Please verify `GROQ_API_KEY` access or switch to a permitted key/model."
        )
    if "401" in text or "unauthorized" in text.lower():
        return "The API key is missing or unauthorized. Please check `GROQ_API_KEY`."
    return f"Sorry, an error occurred: {text}"


class ConversationalAgent:
    """
    Conversational Agent with memory support
    Handles multiple sessions and generates reports
    """
    
    def __init__(self):
        """Initialize the conversational agent"""
        self.rag = OptimizedRAG()
        self.active_sessions = {}
        self.report_history = []
    
    def ask(self, question: str, session_id: str = "default") -> dict:
        """
        Ask a question with conversation memory
        
        Args:
            question: User's question
            session_id: Unique session identifier
            
        Returns:
            dict with 'answer', 'sources', 'session_id'
        """
        if not question or not question.strip():
            return {
                "answer": "Please ask a valid question.",
                "sources": [],
                "session_id": session_id
            }
        
        try:
            answer, sources, _ = self.rag.get_answer(question, session_id)
            return {
                "answer": answer,
                "sources": sources,
                "session_id": session_id
            }
        except Exception as e:
            print(f"❌ Error in ask(): {e}")
            return {
                "answer": _friendly_llm_error(e),
                "sources": [],
                "session_id": session_id
            }
    
    def ask_streaming(self, question: str, session_id: str = "default"):
        """
        Streaming version for real-time responses
        
        Args:
            question: User's question
            session_id: Unique session identifier
            
        Yields:
            Chunks of the answer
        """
        # For now, return complete answer
        # In production, you can implement true streaming with Groq
        result = self.ask(question, session_id)
        yield result["answer"]
    
    def clear_session(self, session_id: str = "default"):
        """Clear conversation history for a session"""
        self.rag.clear_conversation(session_id)
        if session_id in self.active_sessions:
            del self.active_sessions[session_id]
    
    def get_chat_history(self, session_id: str = "default") -> list:
        """Get chat history for a session"""
        return self.rag.get_chat_history(session_id)
    
    def generate_report(self, chat_history: list = None, document_name: str = "Document", 
                       session_id: str = "default", report_format: str = "standard") -> str:
        """
        Generate a professional report from conversation
        
        Args:
            chat_history: List of messages (if None, uses session history)
            document_name: Name of the document analyzed
            session_id: Session ID to get history from
            report_format: 'standard', 'detailed', or 'executive'
            
        Returns:
            Report content as string
        """
        llm = ChatGroq(
            model="llama-3.1-8b-instant",
            groq_api_key=os.getenv("GROQ_API_KEY"),
            temperature=0.2
        )
        
        # If no chat history provided, get from session
        if not chat_history:
            chat_history = self.get_chat_history(session_id)
        
        if not chat_history:
            return "No conversation history available to generate report."
        
        # Format conversation
        conversation_text = ""
        for i, message in enumerate(chat_history, 1):
            role = message["role"].upper()
            content = message["content"]
            conversation_text += f"[{i}] {role}: {content}\n\n"
        
        # Different report formats
        if report_format == "executive":
            system_prompt = """You are a professional document analyst. Create an EXECUTIVE SUMMARY report with:
1. Executive Summary (2-3 sentences max)
2. Top 3 Key Takeaways
3. Critical Action Items (if any)
Keep it very concise, for C-level executives."""
        
        elif report_format == "detailed":
            system_prompt = """You are a professional document analyst. Create a DETAILED report with:
1. Executive Summary
2. Key Findings (with evidence from conversation)
3. Detailed Analysis by Topic
4. Important Points and Insights
5. Recommendations (specific and actionable)
6. Next Steps
Be thorough and evidence-based."""
        
        else:  # standard
            system_prompt = """You are a professional document analyst. Based on the conversation provided, create a structured report with:
1. Executive Summary
2. Key Findings
3. Important Points and Insights
4. Recommendations
5. Conclusion
Format the report in a clear, professional manner."""
        
        human_prompt = f"""Document Analyzed: {document_name}
Date/Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Total Interactions: {len(chat_history)}

CONVERSATION HISTORY:
{conversation_text}

Please create a comprehensive professional report based on the above conversation."""
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt)
        ]
        
        try:
            response = llm.invoke(messages)
            report = response.content
            
            # Store report in history
            self.report_history.append({
                "document_name": document_name,
                "session_id": session_id,
                "timestamp": datetime.now().isoformat(),
                "report": report[:500]  # Store preview
            })
            
            return report
        except Exception as e:
            print(f"❌ Error generating report: {e}")
            return _friendly_llm_error(e)
    
    def generate_html_report(self, chat_history: list = None, document_name: str = "Document",
                            session_id: str = "default") -> str:
        """
        Generate an HTML formatted report for better presentation
        
        Args:
            chat_history: List of messages
            document_name: Name of the document
            session_id: Session ID
            
        Returns:
            HTML formatted report
        """
        # Get the text report first
        text_report = self.generate_report(chat_history, document_name, session_id, "detailed")
        
        # Convert to HTML
        html_template = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; line-height: 1.6; }}
                h1 {{ color: #2c3e50; border-bottom: 2px solid #3498db; }}
                h2 {{ color: #34495e; margin-top: 25px; }}
                h3 {{ color: #7f8c8d; }}
                .header {{ text-align: center; margin-bottom: 30px; }}
                .footer {{ margin-top: 50px; text-align: center; font-size: 12px; color: #95a5a6; }}
                .content {{ max-width: 900px; margin: 0 auto; }}
                ul, ol {{ margin: 10px 0; }}
            </style>
        </head>
        <body>
            <div class="content">
                <div class="header">
                    <h1>📊 Document Analysis Report</h1>
                    <p><strong>Document:</strong> {document_name}</p>
                    <p><strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                </div>
                <div class="report-body">
                    {text_report.replace(chr(10), '<br>')}
                </div>
                <div class="footer">
                    <p>Generated by AI Research Assistant | Powered by Groq LLM</p>
                </div>
            </div>
        </body>
        </html>
        """
        
        return html_template
    
    def save_report(self, report_content: str, filename: str) -> str:
        """
        Save report to file
        
        Args:
            report_content: Report content
            filename: Base filename
            
        Returns:
            Path to saved file
        """
        os.makedirs("reports", exist_ok=True)
        
        # Add timestamp to filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_path = f"reports/{filename}_{timestamp}_report.txt"
        
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(report_content)
        
        # Also save as JSON metadata
        metadata_path = f"reports/{filename}_{timestamp}_metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump({
                "filename": filename,
                "timestamp": timestamp,
                "report_file": file_path
            }, f, indent=2)
        
        print(f"✅ Report saved to: {file_path}")
        return file_path
    
    def get_session_info(self, session_id: str = "default") -> dict:
        """
        Get information about a session
        
        Args:
            session_id: Session ID
            
        Returns:
            Dict with session information
        """
        chat_history = self.get_chat_history(session_id)
        return {
            "session_id": session_id,
            "total_messages": len(chat_history),
            "user_messages": sum(1 for m in chat_history if m['role'] == 'human'),
            "assistant_messages": sum(1 for m in chat_history if m['role'] == 'assistant'),
            "has_document": self.rag.vector_store is not None,
            "last_message": chat_history[-1]['content'] if chat_history else None
        }
    
    def process_document(self, file_path: str) -> dict:
        """
        Process a new document
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            Processing results
        """
        return self.rag.process_pdf_optimized(file_path)


# ============ BACKWARD COMPATIBILITY FUNCTIONS ============

# Global agent instance (for compatibility with old code)
_default_agent = None

def get_agent():
    """Get or create default agent instance"""
    global _default_agent
    if _default_agent is None:
        _default_agent = ConversationalAgent()
    return _default_agent

def generate_report(chat_history: list, document_name: str, session_id: str = "default") -> str:
    """
    Legacy function for backward compatibility
    
    Args:
        chat_history: List of message dicts
        document_name: Name of the document
        
    Returns:
        Report content
    """
    agent = get_agent()
    return agent.generate_report(chat_history, document_name, session_id)

def save_report(report_content: str, filename: str) -> str:
    """
    Legacy function for backward compatibility
    
    Args:
        report_content: Report content
        filename: Base filename
        
    Returns:
        Path to saved file
    """
    agent = get_agent()
    return agent.save_report(report_content, filename)


# ============ EXAMPLE USAGE ============
if __name__ == "__main__":
    # Test the conversational agent
    print("=" * 50)
    print("Testing Conversational Agent")
    print("=" * 50)
    
    agent = ConversationalAgent()
    session_id = "test_session_001"
    
    # Test conversation
    questions = [
        "What is the main topic of this document?",
        "Can you explain that in more detail?",
        "What are the key recommendations?"
    ]
    
    for q in questions:
        print(f"\n👤 User: {q}")
        result = agent.ask(q, session_id)
        print(f"🤖 Assistant: {result['answer'][:200]}...")
        if result['sources']:
            print(f"📖 Sources: {result['sources']}")
    
    # Generate report
    print("\n" + "=" * 50)
    print("Generating Report...")
    print("=" * 50)
    
    report = agent.generate_report(
        document_name="Test Document.pdf",
        session_id=session_id,
        report_format="standard"
    )
    
    print(report)
    
    # Save report
    agent.save_report(report, "test_document_analysis")
    
    # Session info
    info = agent.get_session_info(session_id)
    print(f"\n📊 Session Info: {info}")
