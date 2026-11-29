import { Upload, File, X, Loader2, CheckCircle, AlertCircle } from 'lucide-react';
import { useEffect, useState } from 'react';
import { ApiError, DocStatus, deleteDocument, getStatus, uploadPdfs } from '../lib/api';

interface UploadedFile {
  id: string;
  name: string;
  size: number;
  docId?: string;
  status?: 'uploading' | 'extracting' | 'processing' | 'success' | 'duplicate' | 'error';
  progress?: number;
  batches?: { done: number; total: number };
  message?: string;
}

const POLL_MS = 1500;

function fromStatus(file: UploadedFile, doc: DocStatus): UploadedFile {
  if (doc.status === 'ready') return { ...file, status: 'success', batches: undefined };
  if (doc.status === 'failed') return { ...file, status: 'error', message: doc.error || 'Failed', batches: undefined };
  if (doc.status === 'extracting') return { ...file, status: 'extracting', batches: undefined };
  return { ...file, status: 'processing', batches: doc.progress };
}

interface FileUploadProps {
  sessionId: string;
  onReadyChange?: (ready: boolean) => void;
  onFilesChange?: (files: UploadedFile[]) => void;
}

export function FileUpload({ sessionId, onReadyChange, onFilesChange }: FileUploadProps) {
  const [uploadedFiles, setUploadedFiles] = useState<UploadedFile[]>([]);
  const [isDragging, setIsDragging] = useState(false);

  useEffect(() => {
    let cancelled = false;
    getStatus(sessionId)
      .then((status) => {
        if (cancelled) return;
        setUploadedFiles(status.docs.filter((doc) => doc.status !== 'ignored').map((doc) => fromStatus({
          id: doc.doc_id,
          docId: doc.doc_id,
          name: doc.filename,
          size: 0,
        }, doc)));
        onReadyChange?.(status.ready);
      })
      .catch(() => onReadyChange?.(false));
    return () => {
      cancelled = true;
    };
  }, [sessionId]);

  const indexing = uploadedFiles.some(
    file => (file.status === 'extracting' || file.status === 'processing') && file.docId
  );

  // Polls only while this session is mounted; New chat remounts with a new key and stops it.
  useEffect(() => {
    if (!indexing) return;
    let stopped = false;
    const timer = setInterval(async () => {
      try {
        const status = await getStatus(sessionId);
        if (stopped) return;
        onReadyChange?.(status.ready);
        setUploadedFiles(prev => prev.map(file => {
          const doc = status.docs.find(item => item.doc_id === file.docId);
          return doc ? fromStatus(file, doc) : file;
        }));
      } catch (error) {
        if (!stopped && error instanceof ApiError && error.status === 404) {
          stopped = true;
          clearInterval(timer);
        }
      }
    }, POLL_MS);
    return () => {
      stopped = true;
      clearInterval(timer);
    };
  }, [sessionId, indexing]);

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = () => {
    setIsDragging(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    const files = Array.from(e.dataTransfer.files);
    processFiles(files);
  };

  const handleFileInput = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files) {
      const files = Array.from(e.target.files);
      processFiles(files);
    }
  };

  const processFiles = async (files: File[]) => {
    const uploadingFiles: UploadedFile[] = files.map(file => ({
      id: Math.random().toString(36).substring(7),
      name: file.name,
      size: file.size,
      status: 'uploading'
    }));
    
    setUploadedFiles(prev => [...prev, ...uploadingFiles]);

    try {
      const body = await uploadPdfs(sessionId, files, (ratio) => {
        setUploadedFiles(prev => prev.map(file => (
          uploadingFiles.some(item => item.id === file.id)
            ? { ...file, progress: ratio }
            : file
        )));
      });
      const docs = body.docs || [];
      setUploadedFiles(prev => prev.map(file => {
        const match = docs.find(doc => doc.filename === file.name && uploadingFiles.some(item => item.id === file.id));
        if (!match) return file;
        return {
          ...file,
          docId: match.doc_id,
          status: match.duplicate ? 'duplicate' : match.status === 'extracting' ? 'extracting' : 'processing',
          message: match.duplicate ? 'Already uploaded' : undefined,
        };
      }));
      if (docs.every(doc => doc.duplicate)) onReadyChange?.(true);
    } catch (error) {
      console.error('Error uploading files:', error);
      const message = error instanceof ApiError ? error.message : 'Failed';
      setUploadedFiles(prev => prev.map(file => (
        uploadingFiles.some(item => item.id === file.id)
          ? { ...file, status: 'error', message }
          : file
      )));
    }
  };

  const removeFile = async (id: string) => {
    const target = uploadedFiles.find(file => file.id === id);
    if (target?.docId) {
      try {
        await deleteDocument(sessionId, target.docId);
      } catch (error) {
        console.error('Error removing file:', error);
      }
    }
    const updatedFiles = uploadedFiles.filter(file => file.id !== id);
    setUploadedFiles(updatedFiles);
    onFilesChange?.(updatedFiles);
    onReadyChange?.(updatedFiles.some(file => file.status === 'success' || file.status === 'duplicate'));
  };

  const formatFileSize = (bytes: number) => {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
  };

  return (
    <div className="h-full flex flex-col bg-white border-r border-gray-200">
      <div className="p-6 border-b border-gray-200">
        <h2 className="text-gray-900">Documents</h2>
      </div>

      <div className="flex-1 overflow-y-auto p-6">
        {/* Upload Area */}
        <div
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          className={`border-2 border-dashed rounded-lg p-8 text-center transition-colors ${
            isDragging
              ? 'border-blue-600 bg-blue-50'
              : 'border-gray-200 bg-gray-50'
          }`}
        >
          <Upload className={`mx-auto mb-4 ${isDragging ? 'text-blue-600' : 'text-gray-400'}`} size={48} />
          <p className="text-gray-600 mb-2">
            Drag & drop files here
          </p>
          <p className="text-gray-400 mb-4">or</p>
          <label className="inline-block px-4 py-2 bg-blue-600 text-white rounded-lg cursor-pointer hover:bg-blue-700 transition-colors">
            Browse Files
            <input
              type="file"
              multiple
              onChange={handleFileInput}
              className="hidden"
              accept=".pdf"
            />
          </label>
        </div>

        {/* Uploaded Files List */}
        {uploadedFiles.length > 0 && (
          <div className="mt-6 space-y-2">
            <h3 className="text-gray-700 mb-3">Uploaded Files</h3>
            {uploadedFiles.map(file => (
              <div
                key={file.id}
                className="flex items-center gap-3 p-3 bg-gray-50 rounded-lg border border-gray-200 hover:border-blue-600 transition-colors"
              >
                <File className="text-blue-600" size={20} />
                <div className="flex-1 min-w-0">
                  <p className="text-gray-900 truncate">{file.name}</p>
                  <p className="text-gray-400 flex items-center gap-1">
                    {formatFileSize(file.size)}
                    {file.status === 'uploading' && <span className="text-blue-500 text-xs ml-2 flex items-center"><Loader2 size={12} className="animate-spin mr-1"/> Uploading {Math.round((file.progress || 0) * 100)}%</span>}
                    {file.status === 'extracting' && <span className="text-blue-500 text-xs ml-2 flex items-center"><Loader2 size={12} className="animate-spin mr-1"/> Extracting...</span>}
                    {file.status === 'processing' && (
                      <span className="text-blue-500 text-xs ml-2 flex items-center">
                        <Loader2 size={12} className="animate-spin mr-1"/>
                        {file.batches ? `Indexing batch ${file.batches.done}/${file.batches.total}` : 'Indexing...'}
                      </span>
                    )}
                    {file.status === 'success' && <span className="text-green-500 text-xs ml-2 flex items-center"><CheckCircle size={12} className="mr-1"/> Ready</span>}
                    {file.status === 'duplicate' && <span className="text-gray-500 text-xs ml-2">Already uploaded</span>}
                    {file.status === 'error' && <span className="text-red-500 text-xs ml-2 flex items-center"><AlertCircle size={12} className="mr-1"/> {file.message || 'Failed'}</span>}
                  </p>
                </div>
                <button
                  onClick={() => removeFile(file.id)}
                  className="p-1 text-gray-400 hover:text-gray-600 transition-colors"
                >
                  <X size={16} />
                </button>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
