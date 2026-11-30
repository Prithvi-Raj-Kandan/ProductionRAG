import { useState, useEffect, useRef } from 'react';
import { Plus, X, Loader2 } from 'lucide-react';
import { FileUpload } from './components/FileUpload';
import { ChatMessage } from './components/ChatMessage';
import { ChatInput } from './components/ChatInput';
import { ApiError, Source, createSession, deleteSession, streamChat } from './lib/api';
import { cleanupSessionsOnUnload } from './lib/session';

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

/** One chat = one backend session. Everything here lives in memory only. */
interface Chat {
  id: string; // the backend session_id
  label: string;
  messages: Message[];
  ready: boolean;
  isProcessing: boolean;
}

const GREETING_ID = '1';

function greeting(): Message {
  return {
    id: GREETING_ID,
    role: 'assistant',
    content: 'Hello! Upload your documents and I\'ll help you query them. What would you like to know?',
    timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
  };
}

function chatTitle(chat: Chat): string {
  const firstQuestion = chat.messages.find((message) => message.role === 'user')?.content.trim();
  if (!firstQuestion) return chat.label;
  return firstQuestion.length > 32 ? `${firstQuestion.slice(0, 32)}…` : firstQuestion;
}

export default function App() {
  const [chats, setChats] = useState<Chat[]>([]);
  const [activeId, setActiveId] = useState('');
  const [creating, setCreating] = useState(false);
  const [notice, setNotice] = useState('');
  const chatCounter = useRef(0);
  const started = useRef(false);
  const chatsRef = useRef<Chat[]>([]);
  chatsRef.current = chats;

  const activeChat = chats.find((chat) => chat.id === activeId);

  const patchChat = (id: string, update: (chat: Chat) => Chat) => {
    setChats(prev => prev.map((chat) => (chat.id === id ? update(chat) : chat)));
  };

  const setMessagesFor = (id: string, update: (messages: Message[]) => Message[]) => {
    patchChat(id, (chat) => ({ ...chat, messages: update(chat.messages) }));
  };

  const addChat = async () => {
    setCreating(true);
    setNotice('');
    try {
      const id = await createSession();
      chatCounter.current += 1;
      setChats(prev => [...prev, {
        id,
        label: `Chat ${chatCounter.current}`,
        messages: [greeting()],
        ready: false,
        isProcessing: false,
      }]);
      setActiveId(id);
    } catch {
      setNotice("Couldn't reach the backend to start a chat.");
    } finally {
      setCreating(false);
    }
  };

  const closeChat = (id: string) => {
    const index = chats.findIndex((chat) => chat.id === id);
    if (index === -1) return;
    const remaining = chats.filter((chat) => chat.id !== id);
    setChats(remaining);
    if (id === activeId) setActiveId(remaining[Math.min(index, remaining.length - 1)]?.id ?? '');
    deleteSession(id).catch(() => {});
    if (remaining.length === 0) void addChat();
  };

  // A page load starts with exactly one fresh chat.
  useEffect(() => {
    if (started.current) return;
    started.current = true;
    void addChat();
  }, []);

  // Refresh or close: clean up the session of every open chat.
  useEffect(() => cleanupSessionsOnUnload(() => chatsRef.current.map((chat) => chat.id)), []);

  const handleSendMessage = async (chat: Chat, content: string) => {
    const chatId = chat.id;
    const userMessage: Message = {
      id: Date.now().toString(),
      role: 'user',
      content,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    };
    const assistantId = (Date.now() + 1).toString();
    const history = chat.messages
      .filter((message) => !message.error && message.id !== GREETING_ID)
      .slice(-6)
      .map((message) => ({ role: message.role, content: message.content }));

    setMessagesFor(chatId, prev => [...prev, userMessage]);
    patchChat(chatId, (current) => ({ ...current, isProcessing: true }));
    let assistantStarted = false;
    const assistantMessage = (content: string, extra: Partial<Message> = {}): Message => ({
      id: assistantId,
      role: 'assistant',
      content,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      ...extra,
    });

    try {
      const data = await streamChat(chatId, content, history, (token) => {
        if (!assistantStarted) {
          assistantStarted = true;
          setMessagesFor(chatId, prev => [...prev, assistantMessage(token)]);
          return;
        }
        setMessagesFor(chatId, prev => prev.map((message) => (
          message.id === assistantId ? { ...message, content: message.content + token } : message
        )));
      });
      const finished = assistantMessage(data.answer, {
        sources: data.sources,
        ungrounded: data.ungrounded,
        indexing: data.indexing,
        unsupportedDocs: data.unsupported_docs,
      });
      setMessagesFor(chatId, prev => (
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
      setMessagesFor(chatId, prev => (
        assistantStarted
          ? prev.map((message) => (message.id === assistantId ? failed : message))
          : [...prev, failed]
      ));
    } finally {
      patchChat(chatId, (current) => ({ ...current, isProcessing: false }));
    }
  };

  const messages = activeChat?.messages ?? [];
  const isProcessing = activeChat?.isProcessing ?? false;
  const ready = activeChat?.ready ?? false;

  return (
    <div className="w-full h-screen flex bg-gray-50">
      {/* Chats sidebar */}
      <div className="w-64 flex-shrink-0 flex flex-col bg-gray-900 text-gray-100">
        <div className="p-4">
          <button
            type="button"
            onClick={addChat}
            disabled={creating}
            className="w-full flex items-center justify-center gap-2 px-3 py-2 rounded-lg border border-gray-600 hover:bg-gray-800 transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
          >
            {creating ? <Loader2 size={16} className="animate-spin" /> : <Plus size={16} />}
            New chat
          </button>
          {notice && <p className="mt-3 text-sm text-red-300">{notice}</p>}
        </div>
        <div className="flex-1 overflow-y-auto px-2 pb-4 space-y-1">
          {chats.map((chat) => (
            <div
              key={chat.id}
              className={`group flex items-center gap-2 rounded-lg ${
                chat.id === activeId ? 'bg-gray-700' : 'hover:bg-gray-800'
              }`}
            >
              <button
                type="button"
                onClick={() => setActiveId(chat.id)}
                className="flex-1 min-w-0 flex items-center gap-2 px-3 py-2 text-left"
              >
                <span className="truncate">{chatTitle(chat)}</span>
                {chat.isProcessing && <Loader2 size={12} className="flex-shrink-0 animate-spin text-gray-400" />}
              </button>
              <button
                type="button"
                onClick={() => closeChat(chat.id)}
                aria-label={`Close ${chatTitle(chat)}`}
                className="mr-2 p-1 text-gray-400 hover:text-white opacity-0 group-hover:opacity-100 focus:opacity-100 transition-opacity"
              >
                <X size={14} />
              </button>
            </div>
          ))}
        </div>
      </div>

      {/* Documents sidebar: every chat keeps its own upload list mounted, only the active one is shown */}
      <div className="w-96 flex-shrink-0">
        {chats.map((chat) => (
          <div key={chat.id} className={chat.id === activeId ? 'h-full' : 'hidden'}>
            <FileUpload
              sessionId={chat.id}
              onReadyChange={(isReady) => patchChat(chat.id, (current) => ({ ...current, ready: isReady }))}
            />
          </div>
        ))}
      </div>

      {/* Right Main Area - Chat */}
      <div className="flex-1 flex flex-col">
        {/* Chat Header */}
        <div className="p-6 bg-white border-b border-gray-200">
          <h1 className="text-gray-900">RAG Chatbot</h1>
          <p className="text-gray-500 mt-1">Ask questions about your documents</p>
        </div>

        {/* Messages Area */}
        <div className="flex-1 overflow-y-auto p-6 space-y-6">
          {!activeChat && notice && <p className="text-gray-500">{notice} Click New chat to try again.</p>}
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

        {/* Chat Input: keyed per chat so a half-typed draft is never shared between chats */}
        <ChatInput
          key={activeId}
          onSendMessage={(content) => activeChat && handleSendMessage(activeChat, content)}
          disabled={isProcessing || !activeChat || !ready}
          placeholder={ready ? 'Ask a question about your documents...' : 'Upload a PDF to start'}
        />
      </div>
    </div>
  );
}
