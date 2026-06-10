# conversation_manager.py
import os
import json

# Same manual memory class (copy from above or import)
class ConversationBufferMemory:
    def __init__(self, memory_key="chat_history", return_messages=True, output_key="answer"):
        self.memory_key = memory_key
        self.return_messages = return_messages
        self.output_key = output_key
        self.history = []
    
    def add_user_message(self, content):
        self.history.append({"role": "user", "content": content})
    
    def add_ai_message(self, content):
        self.history.append({"role": "assistant", "content": content})
    
    def clear(self):
        self.history = []
    
    @property
    def chat_memory(self):
        return self
    
    def load_memory_variables(self, inputs):
        return {"chat_history": self.history}
    
    def save_context(self, inputs, outputs):
        if "question" in inputs:
            self.add_user_message(inputs["question"])
        if "answer" in outputs:
            self.add_ai_message(outputs["answer"])

class ConversationManager:
    def __init__(self):
        self.sessions = {}
        self.storage_path = "./conversation_history/"
        os.makedirs(self.storage_path, exist_ok=True)
    
    def get_memory(self, session_id: str):
        if session_id not in self.sessions:
            memory = ConversationBufferMemory(
                memory_key="chat_history",
                return_messages=True,
                output_key="answer"
            )
            self.sessions[session_id] = memory
            self._load_history(session_id, memory)
        return self.sessions[session_id]
    
    def _load_history(self, session_id: str, memory):
        file_path = f"{self.storage_path}/{session_id}.json"
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    history = json.load(f)
                    for msg in history:
                        if msg['type'] == 'human':
                            memory.add_user_message(msg['content'])
                        else:
                            memory.add_ai_message(msg['content'])
                print(f"✅ Loaded {len(history)} messages for session {session_id}")
            except Exception as e:
                print(f"⚠️ Error loading history: {e}")
    
    def save_history(self, session_id: str):
        memory = self.sessions.get(session_id)
        if memory:
            messages = []
            for msg in memory.history:
                messages.append({
                    'type': 'human' if msg['role'] == 'user' else 'ai',
                    'content': msg['content']
                })
            file_path = f"{self.storage_path}/{session_id}.json"
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(messages, f, indent=2, ensure_ascii=False)
    
    def clear_history(self, session_id: str):
        if session_id in self.sessions:
            del self.sessions[session_id]
        file_path = f"{self.storage_path}/{session_id}.json"
        if os.path.exists(file_path):
            os.remove(file_path)
        print(f"🗑️ Cleared conversation for session {session_id}")
    
    def get_chat_history(self, session_id: str) -> list:
        memory = self.get_memory(session_id)
        history = []
        for msg in memory.history:
            history.append({
                'role': msg['role'],
                'content': msg['content']
            })
        return history