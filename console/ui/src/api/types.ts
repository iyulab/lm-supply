// ============================================================================
// System Types
// ============================================================================

export interface SystemStatus {
  engineReady: boolean;
  gpuAvailable: boolean;
  gpuProvider: string;
  gpuName?: string;
  cpuUsage: number;
  ramUsageMB: number;
  ramTotalMB: number;
  ramUsagePercent: number;
  vramUsageMB?: number;
  vramTotalMB?: number;
  vramUsagePercent?: number;
  processMemoryMB: number;
  timestamp: string;
}

export interface SystemStatusResponse {
  status: SystemStatus;
  loadedModels: number;
  models: LoadedModelInfo[];
}

// ============================================================================
// Model/Cache Types
// ============================================================================

export type ModelType =
  | 'Generator'
  | 'Embedder'
  | 'Reranker'
  | 'Transcriber'
  | 'Synthesizer'
  | 'Translator'
  | 'Captioner'
  | 'Ocr'
  | 'Detector'
  | 'Segmenter'
  | 'Unknown';

export interface CachedModelInfo {
  repoId: string;
  localPath: string;
  sizeBytes: number;
  sizeMB: number;
  fileCount: number;
  detectedType: ModelType;
  lastModified: string;
  files: string[];
}

export interface LoadedModelInfo {
  modelId: string;
  modelType: string;
  loadedAt: string;
  lastUsedAt: string;
}

export interface CachedModelsResponse {
  models: CachedModelInfo[];
  totalCount: number;
  totalSizeMB: number;
}

export interface GgufFileInfo {
  fileName: string;
  sizeBytes: number;
  sizeMB: number;
}

export interface ModelCheckResult {
  exists: boolean;
  repoId: string;
  detectedType: ModelType;
  fileCount: number;
  totalSizeBytes: number;
  totalSizeMB: number;
  files: string[];
  ggufFiles?: GgufFileInfo[];
  error?: string;
}

export interface DownloadProgress {
  fileName: string;
  bytesDownloaded: number;
  totalBytes: number;
  percentComplete: number;
  status?: string;
  error?: string;
}

// ============================================================================
// Chat Types (OpenAI Compatible)
// ============================================================================

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface ChatOptions {
  maxTokens?: number;
  temperature?: number;
  topP?: number;
  topK?: number;
  repetitionPenalty?: number;
  stopSequences?: string[];
}

export interface ChatRequest {
  modelId: string;
  messages: ChatMessage[];
  options?: ChatOptions;
  signal?: AbortSignal;
}

// ============================================================================
// Embed Types (OpenAI Compatible)
// ============================================================================

export interface EmbedRequest {
  modelId: string;
  texts: string[];
  normalize?: boolean;
}

export interface EmbeddingData {
  object: string;
  index: number;
  embedding: number[];
}

export interface EmbeddingUsage {
  prompt_tokens: number;
  total_tokens: number;
}

export interface EmbedResponse {
  object: string;
  data: EmbeddingData[];
  model: string;
  usage: EmbeddingUsage;
}

// ============================================================================
// Rerank Types (Cohere Compatible)
// ============================================================================

export interface RerankRequest {
  modelId: string;
  query: string;
  documents: string[];
  topN?: number;
  returnDocuments?: boolean;
}

export interface RerankResultDocument {
  text: string;
}

export interface RerankResult {
  index: number;
  relevance_score: number;
  document?: RerankResultDocument;
}

export interface RerankResponse {
  id: string;
  model: string;
  results: RerankResult[];
}

// ============================================================================
// Synthesize Types (OpenAI Compatible)
// ============================================================================

export interface SynthesizeRequest {
  modelId: string;
  text: string;
  voice?: string;
  responseFormat?: string;
  speed?: number;
}

// Response is binary audio (Blob)

// ============================================================================
// Transcribe Types (OpenAI Compatible)
// ============================================================================

export interface TranscriptionSegment {
  id: number;
  start: number;
  end: number;
  text: string;
}

export interface TranscribeResponse {
  text: string;
  // Verbose format additional fields
  task?: string;
  language?: string;
  duration?: number;
  segments?: TranscriptionSegment[];
}

// ============================================================================
// Caption Types
// ============================================================================

// Matches the host's /v1/images/caption response (OpenAI-style choices[])
export interface CaptionChoice {
  index: number;
  caption: string;
  confidence?: number;
  finish_reason?: string;
}

export interface CaptionResponse {
  id: string;
  object?: string;
  created?: number;
  model: string;
  choices: CaptionChoice[];
  usage?: { image_tokens: number };
}

export interface VqaResponse {
  id: string;
  model: string;
  question: string;
  answer: string;
  confidence?: number;
}

// ============================================================================
// OCR Types
// ============================================================================

export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface OcrLine {
  text: string;
  confidence: number;
  bounding_box: BoundingBox;
}

export interface OcrBlock {
  text: string;
  confidence: number;
  bounding_box: BoundingBox;
  lines?: OcrLine[];
}

export interface OcrPage {
  width: number;
  height: number;
  blocks: OcrBlock[];
}

// The shape POST /v1/images/ocr answers with; e2e/fixtures/ocr-response.real.json is a response of the running host.
export interface OcrResponse {
  id: string;
  model: string;
  full_text: string;
  pages: OcrPage[];
}

export interface OcrLanguage {
  code: string;
  name?: string;
}

// ============================================================================
// Detect Types
// ============================================================================

export interface DetectedObject {
  label: string;
  confidence: number;
  bounding_box: BoundingBox;
}

export interface DetectResponse {
  id: string;
  model: string;
  objects: DetectedObject[];
}

export interface DetectionLabel {
  id: number;
  name: string;
}

// ============================================================================
// Segment Types
// ============================================================================

export interface Segment {
  id: number;
  label?: string;
  score?: number;
  bounding_box?: BoundingBox;
  maskBase64?: string;
}

export interface SegmentResponse {
  id: string;
  model: string;
  segments: Segment[];
  maskBase64?: string;
}

export interface SegmentLabel {
  id: number;
  name: string;
}

// ============================================================================
// Translate Types
// ============================================================================

export interface TranslateRequest {
  modelId: string;
  text?: string;
  texts?: string[];
  sourceLanguage?: string;
  targetLanguage?: string;
}

export interface TranslationResult {
  index: number;
  source_text: string;
  translated_text: string;
  source_language?: string;
  target_language?: string;
}

export interface TranslateResponse {
  id: string;
  model: string;
  translations: TranslationResult[];
}

export interface TranslateLanguage {
  id: string;
  alias: string;
  source: string;
  target: string;
}

// ============================================================================
// Model Registry Types
// ============================================================================

export interface ModelAliasInfo {
  aliasName: string;
  repoId: string;
  description: string;
  isCached: boolean;
}

export interface ModelTypeInfo {
  type: string;
  displayName: string;
  description: string;
  models: ModelAliasInfo[];
}

export interface ModelRegistry {
  modelTypes: ModelTypeInfo[];
}

// ============================================================================
// Image Generation Types
// ============================================================================

export interface ImageGenerationRequest {
  prompt: string;
  model?: string;
  n?: number;
  size?: string;
  response_format?: string;
  /** OpenAI quality, read as the model's preset: low = fast, medium = balanced, high = quality. */
  quality?: ImageQuality;
  steps?: number;
  guidance_scale?: number;
  seed?: number;
  negative_prompt?: string;
}

export interface GeneratedImageData {
  b64_json?: string;
  url?: string;
  revised_prompt?: string;
}

export interface ImageGenerationResponse {
  created: number;
  data: GeneratedImageData[];
}

export interface GeneratedImageExtendedData {
  b64_json?: string;
  width: number;
  height: number;
  seed: number;
  steps: number;
  prompt?: string;
}

export interface ImageGenerationExtendedResponse {
  id: string;
  model: string;
  created: number;
  data: GeneratedImageExtendedData[];
  generation_time_ms: number;
}

export type ImageQuality = 'low' | 'medium' | 'high';

export interface ImagePresetSettings {
  steps: number;
  guidance_scale: number;
}

export interface ImageModelInfo {
  id: string;
  repo_id: string;
  /** Steps and guidance of each preset on this model: fast, balanced, quality. */
  presets: Record<'fast' | 'balanced' | 'quality', ImagePresetSettings>;
}

// ============================================================================
// Model Load Types
// ============================================================================

export interface ModelLoadRequest {
  type: string;
  modelId?: string;
  provider?: string;
  threadCount?: number;
  maxContextLength?: number;
  maxConcurrentRequests?: number;
  maxSequenceLength?: number;
}

export interface ModelLoadResult {
  key: string;
  model: LoadedModelInfo | null;
}

// ============================================================================
// Update Types
// ============================================================================

export interface VersionInfo {
  version: string;
  rid: string;
}

export interface UpdateCheckResult {
  currentVersion: string;
  latestVersion?: string;
  updateAvailable: boolean;
  releaseUrl?: string;
  downloadUrl?: string;
  assetSize: number;
  releaseNotes?: string;
  error?: string;
}

export interface UpdateProgress {
  status: 'Downloading' | 'Extracting' | 'Replacing' | 'Restarting' | 'Error';
  percent: number;
  error?: string;
}

// ─── API Keys ────────────────────────────────────────────────────────────────

export interface ApiKeyResponse {
  id: string;
  name: string;
  keyPrefix: string;
  createdAt: string;
  lastUsedAt: string | null;
  totalRequests: number;
}

export interface ApiKeyCreatedResponse {
  id: string;
  name: string;
  key: string;          // full key — shown once
  keyPrefix: string;
  createdAt: string;
}

export interface RequestsByDay {
  date: string;
  count: number;
}

export interface RequestsByEndpoint {
  path: string;
  count: number;
}

export interface ApiKeyStats {
  totalRequests: number;
  errorRate: number;
  avgDurationMs: number;
  requestsByDay: RequestsByDay[];
  requestsByEndpoint: RequestsByEndpoint[];
}
