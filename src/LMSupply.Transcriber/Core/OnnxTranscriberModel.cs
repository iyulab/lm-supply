using System.Diagnostics;
using System.Runtime.CompilerServices;
using LMSupply.Core.Download;
using LMSupply.Download;
using LMSupply.Inference;
using LMSupply.Transcriber.Audio;
using LMSupply.Transcriber.Decoding;
using LMSupply.Transcriber.Internal;
using LMSupply.Transcriber.Models;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace LMSupply.Transcriber.Core;

/// <summary>
/// ONNX-based implementation of Whisper transcription model.
/// </summary>
internal sealed class OnnxTranscriberModel : ITranscriberModel, Diarization.IDiarizationPreload
{
    private readonly TranscriberOptions _options;
    private readonly SemaphoreSlim _lock = new(1, 1);

    // Encoder and decoder each own a RecoverableOnnxSession and share one provider blacklist: a
    // provider that crashes or hangs on one half of the model is left by the other half before its
    // next run, instead of failing the same way a second time.
    private readonly ProviderBlacklist _providerBlacklist = new();
    private RecoverableOnnxSession? _encoderSession;
    private RecoverableOnnxSession? _decoderSession;
    private WhisperTokenizer? _tokenizer;
    private WhisperDecoder? _decoder;
    private TranscriberModelInfo? _modelInfo;
    private string? _modelPath;
    private bool _isInitialized;
    private bool _isDisposed;
    private readonly Diarization.DiarizationStage _diarization;
    private readonly Vad.SpeechOnlyStage _speechOnly;

    /// <inheritdoc />
    public string ModelId => _modelInfo?.Id ?? _options.ModelId;

    public string? Language => null; // Auto-detected per transcription

    /// <summary>
    /// Gets whether GPU acceleration is actually being used for inference (encoder session; reflects
    /// a run-time provider recovery).
    /// </summary>
    public bool IsGpuActive => _encoderSession?.IsGpuActive ?? false;

    /// <summary>
    /// Gets the list of active execution providers for the encoder session.
    /// </summary>
    public IReadOnlyList<string> ActiveProviders => _encoderSession?.ActiveProviders ?? [];

    /// <summary>
    /// Gets the execution provider that was requested.
    /// </summary>
    public ExecutionProvider RequestedProvider => _options.Provider;

    /// <inheritdoc />
    public long? EstimatedMemoryBytes => _modelInfo?.SizeBytes * 2;

    // Reported by the download the first initialization makes (LocalTranscriber.LoadAsync warms up at once).
    private readonly IProgress<DownloadProgress>? _downloadProgress;

    public OnnxTranscriberModel(TranscriberOptions options, IProgress<DownloadProgress>? downloadProgress = null)
    {
        _options = options.Clone();
        _downloadProgress = downloadProgress;
        _diarization = new Diarization.DiarizationStage(_options);
        _speechOnly = new Vad.SpeechOnlyStage(_options);
    }

    Task Diarization.IDiarizationPreload.PreloadDiarizationAsync(
        IProgress<DownloadProgress>? progress, CancellationToken cancellationToken)
        => _diarization.EnsureLoadedAsync(progress, cancellationToken);

    public async Task WarmupAsync(CancellationToken cancellationToken = default)
    {
        await EnsureInitializedAsync(cancellationToken);
    }

    public TranscriberModelInfo? GetModelInfo() => _modelInfo;

    public async Task<TranscriptionResult> TranscribeAsync(
        string audioPath,
        TranscribeOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        var samples = await AudioProcessor.LoadAudioAsync(audioPath, cancellationToken);
        return await TranscribeCoreAsync(samples, options, cancellationToken);
    }

    public async Task<TranscriptionResult> TranscribeAsync(
        Stream audioStream,
        TranscribeOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        var samples = await AudioProcessor.LoadAudioAsync(audioStream, cancellationToken);
        return await TranscribeCoreAsync(samples, options, cancellationToken);
    }

    public async Task<TranscriptionResult> TranscribeAsync(
        byte[] audioData,
        TranscribeOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        var samples = await AudioProcessor.LoadAudioAsync(audioData, cancellationToken);
        return await TranscribeCoreAsync(samples, options, cancellationToken);
    }

    public async IAsyncEnumerable<TranscriptionSegment> TranscribeStreamingAsync(
        string audioPath,
        TranscribeOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        Diarization.DiarizationStage.RejectOnStreaming(options);
        await EnsureInitializedAsync(cancellationToken);
        ValidateTranslateSupport(options);
        options = TranscriptionLanguage.Resolve(options, _modelInfo);
        if (options is { SpeechOnly: true, WordTimestamps: false })
            options = options.WithTimestampTokens();
        var samples = await AudioProcessor.LoadAudioAsync(audioPath, cancellationToken);
        var speech = await _speechOnly.DetectAsync(samples, options, cancellationToken);

        var segmentId = 0;
        string? lastYieldedText = null;
        var compressionThreshold = options?.CompressionRatioThreshold ?? 2.4f;

        await foreach (var window in DecodeWindowsAsync(samples, options, cancellationToken))
        {
            foreach (var segment in window.Segments)
            {
                if (!Vad.SpeechOnlyStage.Keeps(segment, speech))
                    continue;

                var trimmedText = segment.Text.Trim();

                // Skip consecutive duplicates across windows
                if (string.Equals(trimmedText, lastYieldedText, StringComparison.Ordinal))
                    continue;

                // Skip high compression ratio (hallucination)
                var ratio = segment.CompressionRatio
                    ?? SegmentPostProcessor.ComputeCompressionRatio(trimmedText);
                if (ratio > compressionThreshold)
                    continue;

                lastYieldedText = trimmedText;
                yield return CopyWith(segment, segmentId++, 0);
            }
        }
    }

    /// <summary>
    /// Validates that the loaded model supports the translate task when requested.
    /// Fails fast with a clear message instead of silently producing a source-language transcript.
    /// </summary>
    private void ValidateTranslateSupport(TranscribeOptions? options)
    {
        if (options?.Translate != true)
            return;

        if (_modelInfo is { IsTranslateSupported: false })
        {
            throw new NotSupportedException(
                $"Model '{_modelInfo.Id}' is English-only and does not support the Whisper translate task. " +
                $"Whisper translate (speech -> English text) requires a multilingual model. " +
                $"Use an alias such as 'default', 'quality', 'large', or 'turbo' instead.");
        }
    }

    private async Task<TranscriptionResult> TranscribeCoreAsync(
        float[] samples,
        TranscribeOptions? options,
        CancellationToken cancellationToken)
    {
        Diarization.DiarizationStage.Validate(options);
        await EnsureInitializedAsync(cancellationToken);
        ValidateTranslateSupport(options);
        options = TranscriptionLanguage.Resolve(options, _modelInfo);

        var sw = Stopwatch.StartNew();
        var duration = AudioProcessor.GetDurationSeconds(samples);

        // Speaker labels and the speech filter need segments that follow speech: without timestamp tokens a short input is one segment.
        var callerOptions = options;
        if (options is { WordTimestamps: false } && (options.Diarize || options.SpeechOnly))
            options = options.WithTimestampTokens();
        var speech = await _speechOnly.DetectAsync(samples, options, cancellationToken);

        var allSegments = new List<TranscriptionSegment>();
        string? language = null;
        float? languageProbability = null;

        var languageHeard = false;
        await foreach (var window in DecodeWindowsAsync(samples, options, cancellationToken))
        {
            // The language of the first window that holds speech; of the first window when none does.
            if (language is null || (!languageHeard && window.HoldsSpeech))
            {
                language = window.Language;
                languageProbability = window.LanguageProbability;
                languageHeard = window.HoldsSpeech;
            }

            foreach (var segment in window.Segments)
            {
                if (Vad.SpeechOnlyStage.Keeps(segment, speech))
                    allSegments.Add(CopyWith(segment, allSegments.Count, 0));
            }
        }

        // Apply post-processing: dedup + threshold filtering
        var (postSegments, postText) = SegmentPostProcessor.Process(allSegments, options);
        sw.Stop();

        var result = new TranscriptionResult
        {
            Text = postText,
            Language = language ?? "en",
            LanguageProbability = languageProbability,
            Segments = postSegments,
            DurationSeconds = duration,
            InferenceTimeMs = sw.Elapsed.TotalMilliseconds
        };
        return await _diarization.ApplyAsync(result, samples, callerOptions, cancellationToken);
    }

    // One window's final segments, already on the input's timeline.
    private sealed record DecodedWindow(
        IReadOnlyList<TranscriptionSegment> Segments, string Language, float? LanguageProbability, bool HoldsSpeech);

    /// <summary>
    /// Decodes the input window by window. Audio of up to 30 s is one window. Longer audio is decoded
    /// with timestamp tokens and each window starts where the previous one's last closed segment ended
    /// (<see cref="LongFormSeek"/>), so speech a window boundary cut through is decoded again whole
    /// instead of being lost. A window without speech is passed over whole. The language is identified once, on the first
    /// window that holds speech, and reused for the rest of the input; a hint in options bypasses identification.
    /// </summary>
    private async IAsyncEnumerable<DecodedWindow> DecodeWindowsAsync(
        float[] samples,
        TranscribeOptions? options,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var windowOptions = samples.Length > AudioProcessor.NumSamples
            ? (options ?? new TranscribeOptions()).WithTimestampTokens()
            : options;

        LanguageDetection? language = null;
        var start = 0;
        do
        {
            cancellationToken.ThrowIfCancellationRequested();

            var length = Math.Min(AudioProcessor.NumSamples, samples.Length - start);
            var window = samples.AsSpan(start, length).ToArray();
            var (decoded, detected) = await TranscribeWindowAsync(
                window, windowOptions, language, moreFollows: start + length < samples.Length, cancellationToken);
            if (WhisperDecoder.HoldsNoSpeech(decoded, windowOptions))
            {
                Trace.TraceInformation(
                    $"[OnnxTranscriberModel] No speech in the window at {start / (double)AudioProcessor.WhisperSampleRate:F2}s " +
                    $"(p={decoded.NoSpeechProb:F2}).");
                yield return new DecodedWindow([], decoded.Language, decoded.LanguageProbability, HoldsSpeech: false);
                start = LongFormSeek.Plan(start, length, samples.Length, 0, 0, null).NextStart;
                continue;
            }

            language ??= detected;

            var step = LongFormSeek.Plan(
                start, length, samples.Length,
                decoded.Segments.Count, decoded.ClosedSegmentCount, decoded.LastClosedSegmentEnd);

            if (step.KeepSegments < decoded.Segments.Count)
            {
                Trace.TraceInformation(
                    $"[OnnxTranscriberModel] Window at {start / (double)AudioProcessor.WhisperSampleRate:F2}s: " +
                    $"re-decoding from {step.NextStart / (double)AudioProcessor.WhisperSampleRate:F2}s " +
                    $"(dropping {decoded.Segments.Count - step.KeepSegments} open segment(s)).");
            }
            else if (step.NextStart >= samples.Length && start + length < samples.Length)
            {
                Trace.TraceInformation(
                    $"[OnnxTranscriberModel] Dropping {samples.Length - start - length} trailing samples below the " +
                    $"{AudioProcessor.MinTailSamples}-sample minimum; padded to a full window they would only invite hallucination.");
            }

            var offset = start / (double)AudioProcessor.WhisperSampleRate;
            var kept = new List<TranscriptionSegment>(step.KeepSegments);
            for (var i = 0; i < step.KeepSegments; i++)
            {
                kept.Add(CopyWith(decoded.Segments[i], i, offset));
            }

            yield return new DecodedWindow(kept, decoded.Language, decoded.LanguageProbability, HoldsSpeech: true);
            start = step.NextStart;
        }
        while (start < samples.Length);
    }

    private static TranscriptionSegment CopyWith(TranscriptionSegment segment, int id, double offsetSeconds) => new()
    {
        Id = id,
        Start = offsetSeconds + segment.Start,
        End = offsetSeconds + segment.End,
        Text = segment.Text,
        AvgLogProb = segment.AvgLogProb,
        NoSpeechProb = segment.NoSpeechProb,
        CompressionRatio = segment.CompressionRatio
    };

    /// <summary>
    /// Transcribes one 30 s window. When no language hint is set and <paramref name="knownLanguage"/>
    /// is null, runs the language-identification step on this window's encoder output first (one
    /// extra decoder step) and returns what it found so the caller can reuse it for later windows.
    /// </summary>
    private async Task<(DecodingResult Result, LanguageDetection? Language)> TranscribeWindowAsync(
        float[] samples,
        TranscribeOptions? options,
        LanguageDetection? knownLanguage,
        bool moreFollows,
        CancellationToken cancellationToken)
    {
        await _lock.WaitAsync(cancellationToken);
        try
        {
            // Log language settings for debugging
            Trace.TraceInformation($"[OnnxTranscriberModel] Transcribing window - Language: {options?.Language ?? knownLanguage?.Language ?? "auto-detect"}, " +
                $"WordTimestamps: {options?.WordTimestamps ?? false}");

            // Compute mel spectrogram
            var numMelBins = _modelInfo?.NumMelBins ?? 80;
            var melSpec = AudioProcessor.ComputeLogMelSpectrogram(samples, numMelBins);

            // Run encoder
            var encoderOutput = await RunEncoderAsync(melSpec, numMelBins, cancellationToken);

            // Audio is always padded/truncated to a fixed 30s window before mel extraction
            // (AudioProcessor.PadOrTruncate), so the encoder's own sequence length can't tell us
            // how long this window's real content was. Compute it from the pre-padding sample
            // count instead, clamped to the padding window.
            var sampleRate = _modelInfo?.SampleRate ?? 16000;
            var chunkDurationSeconds = Math.Min(samples.Length / (double)sampleRate, 30.0);

            // Identify the language before building the transcription prompt: the prompt needs a
            // language token, and an English-only export has no language range to identify from.
            var language = knownLanguage;
            if (language is null && options?.Language is null && _modelInfo is not { IsMultilingual: false })
            {
                language = await DetectLanguageAsync(encoderOutput, cancellationToken);
            }

            var decoderResult = await RunDecoderAsync(encoderOutput, chunkDurationSeconds, options, language, cancellationToken);

            // The prompt holds no timestamps, and the model may go on writing without any. Where its text stopped is then
            // unknown, the window would count as used to its end, and the sentence the end cut through would be lost.
            if (moreFollows && options?.InitialPrompt is not null && decoderResult.LastClosedSegmentEnd is null
                && !WhisperDecoder.HoldsNoSpeech(decoderResult, options))
            {
                Trace.TraceInformation("[OnnxTranscriberModel] No timestamp in a window decoded with the prompt; decoding it without.");
                var plain = await RunDecoderAsync(
                    encoderOutput, chunkDurationSeconds, options.WithoutPrompt(), language, cancellationToken);
                if (plain.LastClosedSegmentEnd is not null)
                {
                    decoderResult = plain;
                }
            }
            else if (options?.InitialPrompt is not null && PromptedWindowCheck.ClosesOnAWholeSecond(decoderResult)
                && !WhisperDecoder.HoldsNoSpeech(decoderResult, options))
            {
                var plain = await RunDecoderAsync(
                    encoderOutput, chunkDurationSeconds, options.WithoutPrompt(), language, cancellationToken);
                if (PromptedWindowCheck.LeftSpeechOut(decoderResult, plain, moreFollows))
                {
                    Trace.TraceInformation("[OnnxTranscriberModel] The prompt cost speech in this window; using the decode without it.");
                    decoderResult = plain;
                }
            }

            Trace.TraceInformation($"[OnnxTranscriberModel] Transcription result - Language: {decoderResult.Language}, " +
                $"Probability: {decoderResult.LanguageProbability?.ToString("F3", System.Globalization.CultureInfo.InvariantCulture) ?? "N/A"}, " +
                $"Text length: {decoderResult.Text.Length}, Segments: {decoderResult.Segments.Count}");

            return (decoderResult, language);
        }
        finally
        {
            _lock.Release();
        }
    }

    private async Task<LanguageDetection?> DetectLanguageAsync(float[] encoderOutput, CancellationToken cancellationToken)
    {
        if (_decoder == null)
        {
            throw new InvalidOperationException("Decoder not initialized");
        }

        var hiddenSize = _modelInfo?.HiddenSize ?? 512;
        var sequenceLength = encoderOutput.Length / hiddenSize;
        return await _decoder.DetectLanguageAsync(encoderOutput, sequenceLength, hiddenSize, cancellationToken);
    }

    private Task<float[]> RunEncoderAsync(float[] melSpec, int numMelBins, CancellationToken cancellationToken)
    {
        var inputTensor = new DenseTensor<float>(melSpec, [1, numMelBins, 3000]);
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input_features", inputTensor)
        };

        // Bounded run: if the native call hangs (e.g. a cold GPU kernel init) or the provider
        // crashes, the session moves to the next provider and the run is retried once.
        return _encoderSession!.RunWithRecoveryAsync((session, runOptions) =>
        {
            using var results = session.Run(inputs, session.OutputNames, runOptions);
            return results[0].AsTensor<float>().ToArray();
        }, cancellationToken: cancellationToken);
    }

    private async Task<DecodingResult> RunDecoderAsync(
        float[] encoderOutput,
        double chunkDurationSeconds,
        TranscribeOptions? options,
        LanguageDetection? detectedLanguage,
        CancellationToken cancellationToken)
    {
        if (_decoder == null)
        {
            throw new InvalidOperationException("Decoder not initialized");
        }

        // Get encoder output dimensions
        // Whisper encoder output shape: [1, sequence_length, hidden_size]
        // sequence_length = 1500 (for 30s audio), hidden_size = d_model from config
        var hiddenSize = _modelInfo?.HiddenSize ?? 512; // Default for base model
        var sequenceLength = encoderOutput.Length / hiddenSize;

        return await _decoder.DecodeAsync(
            encoderOutput,
            sequenceLength,
            hiddenSize,
            chunkDurationSeconds,
            options,
            detectedLanguage,
            cancellationToken);
    }

    private async Task EnsureInitializedAsync(CancellationToken cancellationToken)
    {
        if (_isInitialized) return;

        await _lock.WaitAsync(cancellationToken);
        try
        {
            if (_isInitialized) return;

            // Resolve model info
            _modelInfo = TranscriberModelRegistry.Default.Resolve(_options.ModelId);

            // Download model if needed and get discovery result
            var (baseModelPath, discovery) = await ResolveModelPathAsync(cancellationToken);

            // Auto-detect model parameters from config.json for fallback models
            // Fallback models have AliasName == Id (set by CreateFallbackModelInfo)
            if (_modelInfo!.AliasName == _modelInfo.Id)
            {
                var configDir = discovery?.GetOnnxDirectory(baseModelPath);

                // Try onnx subdirectory first (from discovery or convention), then base model path
                var config = (configDir != null ? WhisperConfigReader.ReadConfig(configDir) : null)
                    ?? WhisperConfigReader.ReadConfig(baseModelPath);

                if (config != null)
                {
                    Trace.TraceInformation($"[OnnxTranscriberModel] Auto-detected config for fallback model '{_modelInfo.Id}' - " +
                        $"NumMelBins: {config.NumMelBins?.ToString(System.Globalization.CultureInfo.InvariantCulture) ?? "default"}, " +
                        $"HiddenSize: {config.HiddenSize?.ToString(System.Globalization.CultureInfo.InvariantCulture) ?? "default"}");
                    _modelInfo = _modelInfo.WithConfigOverrides(config);
                }
            }

            // Determine encoder/decoder paths using discovery result or fallback to legacy behavior
            string encoderPath;
            string decoderPath;
            string tokenizerPath;

            if (discovery != null)
            {
                // Use discovery result for accurate path resolution (handles subfolder structures)
                encoderPath = discovery.GetEncoderPath(baseModelPath)
                    ?? Path.Combine(discovery.GetOnnxDirectory(baseModelPath), _modelInfo!.EncoderFile);
                decoderPath = discovery.GetDecoderPath(baseModelPath)
                    ?? Path.Combine(discovery.GetOnnxDirectory(baseModelPath), _modelInfo!.DecoderFile);
                // Tokenizer files are typically in the base model directory
                tokenizerPath = baseModelPath;

                Trace.TraceInformation($"[OnnxTranscriberModel] Using discovery-based paths - Subfolder: {discovery.Subfolder ?? "(root)"}, " +
                    $"Encoder: {Path.GetFileName(encoderPath)}, Decoder: {Path.GetFileName(decoderPath)}");
            }
            else
            {
                // Fallback for local paths without discovery
                encoderPath = Path.Combine(baseModelPath, _modelInfo!.EncoderFile);
                decoderPath = Path.Combine(baseModelPath, _modelInfo.DecoderFile);
                tokenizerPath = baseModelPath;
            }

            // Load encoder with GPU provider verification
            if (!File.Exists(encoderPath))
            {
                throw new FileNotFoundException($"Encoder model not found: {encoderPath}");
            }

            var encoderSessionInfo = await OnnxSessionFactory.CreateWithInfoAsync(
                encoderPath,
                _options.Provider,
                ConfigureSessionOptions,
                _downloadProgress,
                cancellationToken);
            _encoderSession = RecoverableOnnxSession.FromResult(
                encoderSessionInfo, encoderPath, ConfigureSessionOptions,
                logPrefix: "[OnnxTranscriberModel:encoder]", blacklist: _providerBlacklist);

            // Log GPU provider status
            Trace.TraceInformation($"[OnnxTranscriberModel] Encoder loaded - Requested: {encoderSessionInfo.RequestedProvider}, " +
                $"Active providers: [{string.Join(", ", encoderSessionInfo.ActiveProviders)}], GPU active: {encoderSessionInfo.IsGpuActive}");

            if (_options.Provider != ExecutionProvider.Cpu && !encoderSessionInfo.IsGpuActive)
            {
                Trace.TraceInformation("[OnnxTranscriberModel] WARNING: GPU provider was requested but only CPU is active. " +
                    "Check CUDA installation and GPU availability.");
            }

            // Load decoder if available - use same provider as encoder
            if (File.Exists(decoderPath))
            {
                var decoderSessionInfo = await OnnxSessionFactory.CreateWithInfoAsync(
                    decoderPath,
                    _options.Provider,
                    ConfigureSessionOptions,
                    _downloadProgress,
                    cancellationToken);
                _decoderSession = RecoverableOnnxSession.FromResult(
                    decoderSessionInfo, decoderPath, ConfigureSessionOptions,
                    logPrefix: "[OnnxTranscriberModel:decoder]", blacklist: _providerBlacklist);

                Trace.TraceInformation($"[OnnxTranscriberModel] Decoder loaded - Requested: {decoderSessionInfo.RequestedProvider}, " +
                    $"Active providers: [{string.Join(", ", decoderSessionInfo.ActiveProviders)}], GPU active: {decoderSessionInfo.IsGpuActive}");

                if (_options.Provider != ExecutionProvider.Cpu && !decoderSessionInfo.IsGpuActive)
                {
                    Trace.TraceInformation("[OnnxTranscriberModel] WARNING: Decoder GPU provider was requested but only CPU is active.");
                }
            }

            // Store model path and load tokenizer
            _modelPath = tokenizerPath;
            _tokenizer = await WhisperTokenizer.LoadAsync(tokenizerPath, cancellationToken);

            // Create decoder if decoder session is available
            if (_decoderSession != null)
            {
                _decoder = new WhisperDecoder(_decoderSession, _tokenizer);
            }

            _isInitialized = true;
        }
        catch
        {
            // Dispose partially-created sessions to prevent resource leaks
            _encoderSession?.Dispose();
            _encoderSession = null;
            _decoderSession?.Dispose();
            _decoderSession = null;
            _decoder = null;
            throw;
        }
        finally
        {
            _lock.Release();
        }
    }

    private async Task<(string modelPath, ModelDiscoveryResult? discovery)> ResolveModelPathAsync(CancellationToken cancellationToken)
    {
        // If it's a local directory path, return it without discovery
        if (Directory.Exists(_modelInfo!.Id))
        {
            return (_modelInfo.Id, null);
        }

        // Check if parent directory exists (for file paths)
        var parentDir = Path.GetDirectoryName(_modelInfo.Id);
        if (parentDir != null && Directory.Exists(parentDir))
        {
            return (parentDir, null);
        }

        return await DownloadAsync(_options, _modelInfo, _downloadProgress, cancellationToken);
    }

    /// <summary>
    /// The download a load of <paramref name="modelInfo"/> with <paramref name="options"/> makes — the same repository,
    /// preferences and discovery — without creating a session. Shared by the load and <c>LocalTranscriber.DownloadModelAsync</c>.
    /// </summary>
    internal static async Task<(string ModelPath, ModelDiscoveryResult? Discovery)> DownloadAsync(
        TranscriberOptions options, TranscriberModelInfo modelInfo, IProgress<DownloadProgress>? progress,
        CancellationToken cancellationToken)
    {
        var cacheDir = options.CacheDirectory ?? CacheManager.GetDefaultCacheDirectory();
        using var downloader = new HuggingFaceDownloader(cacheDir, localFilesOnly: options.DisableAutoDownload);

        // Use discovery-based download to automatically find all model files
        // including external data files (*.onnx_data) for large models
        return await downloader.DownloadWithDiscoveryAsync(
            modelInfo.Id,
            preferences: DownloadPreferences(modelInfo, options),
            progress: progress,
            cancellationToken: cancellationToken);
    }

    /// <summary>
    /// What a load of <paramref name="modelInfo"/> with <paramref name="options"/> would download — the same repository,
    /// preferences and discovery the load uses; null for a model on local disk.
    /// </summary>
    internal static async Task<DownloadPlan?> PlanDownloadAsync(
        TranscriberOptions options, TranscriberModelInfo modelInfo, CancellationToken cancellationToken)
    {
        if (Directory.Exists(modelInfo.Id))
            return null;
        var parentDir = Path.GetDirectoryName(modelInfo.Id);
        if (parentDir != null && Directory.Exists(parentDir))
            return null;

        var cacheDir = options.CacheDirectory ?? CacheManager.GetDefaultCacheDirectory();
        using var downloader = new HuggingFaceDownloader(cacheDir, localFilesOnly: options.DisableAutoDownload);
        return await downloader.PlanWithDiscoveryAsync(
            modelInfo.Id, DownloadPreferences(modelInfo, options), cancellationToken: cancellationToken);
    }

    // Hardware-aware preferences with the onnx subfolder Whisper exports use. The quantization is the hint when one
    // is given, else the model's own default, else the order the provider's hardware tier prefers (int8 first on a medium tier, int4 on a low one)
    // — which is why the registry's full-precision SizeBytes is not what a load downloads, and why the download
    // differs between machines.
    private static ModelPreferences DownloadPreferences(TranscriberModelInfo modelInfo, TranscriberOptions options)
    {
        var hwPrefs = ModelPreferences.ForProvider(options.Provider);
        return new ModelPreferences
        {
            PreferredSubfolder = "onnx",
            PreferLowMemory = hwPrefs.PreferLowMemory,
            QuantizationPriority = (options.QuantizationHint ?? modelInfo.DefaultQuantization) is { } hint
                ? ModelPreferences.ForQuantizationHint(hint).QuantizationPriority
                : hwPrefs.QuantizationPriority,
            PreferredProvider = options.Provider != ExecutionProvider.Auto
                ? options.Provider : hwPrefs.PreferredProvider,
            RequireMatchedQuantization = true
        };
    }

    private void ConfigureSessionOptions(SessionOptions options)
    {
        options.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;
        options.EnableMemoryPattern = true;
        options.EnableCpuMemArena = true;
        options.ApplyCommonOptions(_options);
    }

    public async ValueTask DisposeAsync()
    {
        if (_isDisposed) return;
        _isDisposed = true;

        _encoderSession?.Dispose();
        _decoderSession?.Dispose();
        _tokenizer?.Dispose();
        _lock.Dispose();
        await _speechOnly.DisposeAsync();
        await _diarization.DisposeAsync();
    }
}
