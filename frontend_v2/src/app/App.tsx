import { useState, useEffect } from 'react';
import { FileUpload } from './components/FileUpload';
import { ChatMessage } from './components/ChatMessage';
import { ChatInput } from './components/ChatInput';
import { ApiError, Source, createSession, deleteSession, streamChat } from './lib/api';
import { loadSession, rememberSession } from './lib/session';

interface Message {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: string;
  sources?: Source[];
  ungrounded?: boolean;
  indexing?: string[];
  unsupportedDocs?: string[];
  error?: boolean;
}

export default function App() {
  const [sessionId, setSessionId] = useState('');
  const [ready, setReady] = useState(false);
  const [messages, setMessages] = useState<Message[]>([
    {
      id: '1',
      role: 'assistant',
      content: 'Hello! Upload your documents and I\'ll help you query them. What would you like to know?',
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    }
  ]);
  const [isProcessing, setIsProcessing] = useState(false);

  useEffect(() => {
    let cancelled = false;
    loadSession()
      .then((id) => {
        if (cancelled) return;
        setSessionId(id);
        const saved = localStorage.getItem(`productionrag.history.${id}`);
        if (saved) setMessages(JSON.parse(saved));
      })
      .catch(() => {
        if (!cancelled) setSessionId(crypto.randomUUID());
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!sessionId) return;
    localStorage.setItem(`productionrag.history.${sessionId}`, JSON.stringify(messages));
  }, [messages, sessionId]);

  const handleSendMessage = async (content: string) => {
    // Add user message
    const userMessage: Message = {
      id: Date.now().toString(),
      role: 'user',
      content,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    };
    const assistantId = (Date.now() + 1).toString();
    const history = messages
      .filter((message) => !message.error && message.id !== '1')
      .slice(-6)
      .map((message) => ({ role: message.role, content: message.content }));

    setMessages(prev => [...prev, userMessage]);
    setIsProcessing(true);
    let assistantStarted = false;
    const assistantMessage = (content: string, extra: Partial<Message> = {}): Message => ({
      id: assistantId,
      role: 'assistant',
      content,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      ...extra,
    });

    try {
      const data = await streamChat(sessionId, content, history, (token) => {
        if (!assistantStarted) {
          assistantStarted = true;
          setMessages(prev => [...prev, assistantMessage(token)]);
          return;
        }
        setMessages(prev => prev.map((message) => (
          message.id === assistantId ? { ...message, content: message.content + token } : message
        )));
      });
      const finished = assistantMessage(data.answer, {
        sources: data.sources,
        ungrounded: data.ungrounded,
        indexing: data.indexing,
        unsupportedDocs: data.unsupported_docs,
      });
      setMessages(prev => (
        assistantStarted
          ? prev.map((message) => (message.id === assistantId ? { ...message, ...finished } : message))
          : [...prev, finished]
      ));
    } catch (error: unknown) {
      console.error('Error querying backend:', error);
      const apiError = error instanceof ApiError ? error : null;
      const text = apiError?.status === 400
        ? 'Upload a PDF first.'
        : apiError?.status === 409
          ? 'Your documents are still indexing.'
          : apiError?.message || "Sorry, I couldn't reach the backend to answer your question.";
      const failed = assistantMessage(text, { error: true });
      setMessages(prev => (
        assistantStarted
          ? prev.map((message) => (message.id === assistantId ? failed : message))
          : [...prev, failed]
      ));
    } finally {
      setIsProcessing(false);
    }
  };

  const startNewChat = async () => {
    if (sessionId) {
      localStorage.removeItem(`productionrag.history.${sessionId}`);
      await deleteSession(sessionId).catch(() => {});
    }
    const created = await createSession();
    rememberSession(created);
    setSessionId(created);
    setReady(false);
    setMessages([{
      id: '1',
      role: 'assistant',
      content: 'Hello! Upload your documents and I\'ll help you query them. What would you like to know?',
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    }]);
  };

  return (
    <div className="size-full flex bg-gray-50">
      {/* Left Sidebar - File Upload */}
      <div className="w-96 flex-shrink-0">
        {sessionId && <FileUpload key={sessionId} sessionId={sessionId} onReadyChange={setReady} />}
      </div>

      {/* Right Main Area - Chat */}
      <div className="flex-1 flex flex-col">
        {/* Chat Header */}
        <div className="p-6 bg-white border-b border-gray-200">
          <div className="flex items-center justify-between">
            <div>
              <h1 className="text-gray-900">RAG Chatbot</h1>
              <p className="text-gray-500 mt-1">Ask questions about your documents</p>
            </div>
            <button type="button" onClick={startNewChat} className="text-sm text-gray-500 hover:text-gray-800">
              New chat
            </button>
          </div>
        </div>

        {/* Messages Area */}
        <div className="flex-1 overflow-y-auto p-6 space-y-6">
          {messages.map(message => (
            <ChatMessage
              key={message.id}
              role={message.role}
              content={message.content}
              timestamp={message.timestamp}
              sources={message.sources}
              ungrounded={message.ungrounded}
              indexing={message.indexing}
              unsupportedDocs={message.unsupportedDocs}
            />
          ))}
          
          {isProcessing && messages[messages.length - 1]?.role !== 'assistant' && (
            <div className="flex gap-4">
              <div className="flex-shrink-0 w-8 h-8 rounded-full flex items-center justify-center bg-blue-600">
                <div className="w-5 h-5 border-2 border-white border-t-transparent rounded-full animate-spin" />
              </div>
              <div className="px-4 py-3 bg-gray-100 rounded-2xl">
                <p className="text-gray-500">Thinking...</p>
              </div>
            </div>
          )}
        </div>

        {/* Chat Input */}
        <ChatInput
          onSendMessage={handleSendMessage}
          disabled={isProcessing || !sessionId || !ready}
          placeholder={ready ? 'Ask a question about your documents...' : 'Upload a PDF to start'}
        />
      </div>
    </div>
  );
}
