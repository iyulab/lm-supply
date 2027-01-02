using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Text;
using LMSupply.Inference;
using LMSupply.Synthesizer.Core.English;
using LMSupply.Synthesizer.Core.Korean;
using LMSupply.Synthesizer.Core.Supertonic;
using LMSupply.Synthesizer.Models;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace LMSupply.Synthesizer.Core;

/// <summary>
/// ONNX-based implementation of VITS/Piper TTS model.
/// </summary>
internal sealed class OnnxSynthesizerModel : ISynthesizerModel
{
    private readonly SynthesizerOptions _options;
    private readonly SemaphoreSlim _lock = new(1, 1);

    // Owns the ONNX session and recovers from a crashing or hanging execution provider by moving
    // to the next one in the fallback chain (see RecoverableOnnxSession).
    private RecoverableOnnxSession? _session;
    private SynthesizerModelInfo? _modelInfo;
    private VoiceConfig? _voice;

    // Resolved on the first text, once: a refusal is the same every time, and the English phonemizer checks the voice's
    // symbols when it is made.
    private Lazy<IPhonemizer>? _phonemizer;
    private bool _isInitialized;
    private bool _isDisposed;

    /// <inheritdoc />
    public string ModelId => _modelInfo?.Id ?? _options.ModelId;

    /// <inheritdoc />
    public bool IsGpuActive => _session?.IsGpuActive ?? false;

    /// <inheritdoc />
    public IReadOnlyList<string> ActiveProviders => _session?.ActiveProviders ?? Array.Empty<string>();

    /// <inheritdoc />
    public ExecutionProvider RequestedProvider => _options.Provider;

    /// <inheritdoc />
    public long? EstimatedMemoryBytes => _modelInfo?.SizeBytes * 2;

    public string? Voice => _modelInfo?.VoiceName;
    public int SampleRate => _voice?.SampleRate ?? _modelInfo?.SampleRate ?? 22050;

    public PhonemeScheme PhonemeScheme => _voice?.Scheme ?? throw new InvalidOperationException("The voice is not loaded.");

    // Reported by the download the first initialization makes (Local*.LoadAsync warms up at once).
    private readonly IProgress<DownloadProgress>? _downloadProgress;

    public OnnxSynthesizerModel(SynthesizerOptions options, IProgress<DownloadProgress>? downloadProgress = null)
    {
        _options = options.Clone();
        _downloadProgress = downloadProgress;
    }

    public async Task WarmupAsync(CancellationToken cancellationToken = default)
    {
        await EnsureInitializedAsync(cancellationToken);
    }

    public SynthesizerModelInfo? GetModelInfo() => _modelInfo;

    public async Task<SynthesisResult> SynthesizeAsync(
        string text,
        SynthesizeOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(text);
        await EnsureInitializedAsync(cancellationToken);

        var sw = Stopwatch.StartNew();
        var (sentences, unread) = await PhonemizeAsync(text, cancellationToken);
        return await SynthesizeSentencesAsync(sentences, unread, text, options, sw, cancellationToken);
    }

    public async Task<SynthesisResult> SynthesizePhonemesAsync(
        IReadOnlyList<string> sentences,
        SynthesizeOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(sentences);
        await EnsureInitializedAsync(cancellationToken);

        return await SynthesizeSentencesAsync(sentences, unread: null, text: null, options, Stopwatch.StartNew(), cancellationToken);
    }

    public async Task SynthesizeToStreamAsync(
        string text,
        Stream outputStream,
        SynthesizeOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        var result = await SynthesizeAsync(text, options, cancellationToken);
        await outputStream.WriteAsync(Format(result, options), cancellationToken);
    }

    public async Task SynthesizeToFileAsync(
        string text,
        string outputPath,
        SynthesizeOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        // Synthesize first: text that is refused leaves no file behind.
        var result = await SynthesizeAsync(text, options, cancellationToken);
        await File.WriteAllBytesAsync(outputPath, Format(result, options), cancellationToken);
    }

    internal static byte[] Format(SynthesisResult result, SynthesizeOptions? options) =>
        (options?.OutputFormat ?? AudioFormat.Wav) switch
        {
            AudioFormat.RawPcm16 => result.ToPcm16Bytes(),
            AudioFormat.RawFloat32 => FloatToBytes(result.AudioSamples),
            _ => result.ToWavBytes()
        };

    public async IAsyncEnumerable<AudioChunk> SynthesizeStreamingAsync(
        string text,
        SynthesizeOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(text);
        await EnsureInitializedAsync(cancellationToken);

        var (sentences, unread) = await PhonemizeAsync(text, cancellationToken);
        await foreach (var chunk in StreamSentencesAsync(sentences, unread, text, options, cancellationToken))
            yield return chunk;
    }

    public async IAsyncEnumerable<AudioChunk> SynthesizePhonemesStreamingAsync(
        IReadOnlyList<string> sentences,
        SynthesizeOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(sentences);
        await EnsureInitializedAsync(cancellationToken);

        await foreach (var chunk in StreamSentencesAsync(sentences, unread: null, text: null, options, cancellationToken))
            yield return chunk;
    }

    // Text becomes phonemes through the caller's phonemizer, or a built-in one: the text itself for a voice whose phonemes
    // are its text, the English or Korean phonemizer for a voice in that language. A voice with none of them gets no audio: ids made up for
    // its text would come out as noise. Which characters were not read only a phonemizer of the package says; the one that
    // takes the characters themselves leaves that to the voice, whose unknown phonemes they are.
    private async Task<(IReadOnlyList<string> Sentences, IReadOnlyList<string>? Unread)> PhonemizeAsync(string text, CancellationToken cancellationToken)
    {
        var phonemizer = _phonemizer!.Value;
        if (phonemizer is ITextReader reader)
        {
            var read = reader.Read(text);
            return (read.Sentences, read.Unread);
        }

        var sentences = await phonemizer.PhonemizeAsync(text, _voice!.Scheme, cancellationToken)
            ?? throw new InvalidOperationException($"{phonemizer.GetType().Name}.PhonemizeAsync returned null.");
        return (sentences, phonemizer is CodepointPhonemizer ? [.. sentences.Select(_ => "")] : null);
    }

    internal static IPhonemizer ResolvePhonemizer(IPhonemizer? callers, VoiceConfig voice, string voiceName)
    {
        if (callers is not null)
            return callers;

        var scheme = voice.Scheme;
        if (string.Equals(scheme.Type, VoiceConfig.TextType, StringComparison.OrdinalIgnoreCase))
            return CodepointPhonemizer.Instance;

        if (EnglishPhonemizer.TryGetAccent(scheme, out var accent))
            return new EnglishPhonemizer(accent, voice.Encoder.Has, voiceName);

        if (KoreanPhonemizer.IsKorean(scheme))
            return new KoreanPhonemizer(voice.Encoder.Has, voiceName);

        throw new NotSupportedException(
            $"The voice '{voiceName}' takes '{scheme.Type}' phonemes (phonemizer voice '{scheme.Voice ?? "unspecified"}', " +
            $"language '{scheme.Language ?? "unspecified"}'), and this package has no phonemizer that turns text into them " +
            "(its own cover English and Korean voices). " +
            "Set SynthesizerOptions.Phonemizer to an IPhonemizer that produces them, or pass phonemes to SynthesizePhonemesAsync.");
    }

    private async Task<SynthesisResult> SynthesizeSentencesAsync(
        IReadOnlyList<string> sentences,
        IReadOnlyList<string>? unread,
        string? text,
        SynthesizeOptions? options,
        Stopwatch sw,
        CancellationToken cancellationToken)
    {
        var (encoded, unknown) = Encode(sentences);
        if (encoded.Count == 0)
            throw NothingToSay(text, sentences, unknown, ModelId, _voice!.Scheme.Language);

        var scales = _voice!.Scales(options);
        var speakerId = _voice.SpeakerId(options);

        var audio = new List<float[]>(encoded.Count);
        foreach (var sentence in encoded)
            audio.Add(await RunAsync(sentence.Ids, scales, speakerId, cancellationToken));

        var samples = new float[audio.Sum(a => a.Length)];
        var offset = 0;
        foreach (var part in audio)
        {
            part.CopyTo(samples, offset);
            offset += part.Length;
        }

        sw.Stop();
        return new SynthesisResult
        {
            AudioSamples = samples,
            SampleRate = SampleRate,
            InferenceTimeMs = sw.Elapsed.TotalMilliseconds,
            Text = text,
            Phonemes = [.. sentences],
            UnknownPhonemes = unknown,
            UnreadCharacters = unread is null ? null : UnreadCharacters.Union(unread)
        };
    }

    private async IAsyncEnumerable<AudioChunk> StreamSentencesAsync(
        IReadOnlyList<string> sentences,
        IReadOnlyList<string>? unread,
        string? text,
        SynthesizeOptions? options,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var (encoded, unknown) = Encode(sentences);
        if (encoded.Count == 0)
            throw NothingToSay(text, sentences, unknown, ModelId, _voice!.Scheme.Language);

        var scales = _voice!.Scales(options);
        var speakerId = _voice.SpeakerId(options);

        for (var i = 0; i < encoded.Count; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();

            yield return new AudioChunk
            {
                Samples = await RunAsync(encoded[i].Ids, scales, speakerId, cancellationToken),
                SampleRate = SampleRate,
                Index = i,
                IsFinal = i == encoded.Count - 1,
                UnknownPhonemes = encoded[i].Unknown,
                // A built-in phonemizer writes only phonemes the voice has, so no sentence of its is dropped.
                UnreadCharacters = unread is null ? null : i < unread.Count ? unread[i] : ""
            };
        }
    }

    /// <summary>
    /// The refusal of a call that has nothing the voice can say: no text, or a text (or phonemes) of which not one phoneme
    /// the voice has an id for is left. A silent result for it would be an empty file the caller takes for success — most
    /// often text in another language than the voice's, whose characters the phonemizer drops. A call of which only some
    /// sentences are dropped still synthesizes the rest.
    /// </summary>
    internal static ArgumentException NothingToSay(
        string? text, IReadOnlyList<string> sentences, string unknown, string voiceName, string? language)
    {
        var skipped = unknown.Length == 0
            ? ""
            : " The voice has no id for " + string.Join(" ", unknown.EnumerateRunes().Select(r => $"U+{r.Value:X4}")) + ".";
        var spoken = language is null ? "" : $" The voice speaks '{language}'; check that the text is in it.";

        if (text is null)
        {
            return new ArgumentException(
                $"None of the {sentences.Count} sentence(s) of phonemes holds a phoneme the voice '{voiceName}' has an id for, " +
                $"so there is nothing to synthesize.{skipped}", nameof(sentences));
        }

        return string.IsNullOrWhiteSpace(text)
            ? new ArgumentException("The text is empty or white space, so there is nothing to synthesize.", nameof(text))
            : new ArgumentException(
                $"The voice '{voiceName}' has nothing to say for this text of {text.Length} character(s): the phonemizer left " +
                $"no phoneme the voice has an id for.{skipped}{spoken}", nameof(text));
    }

    // Every sentence is encoded before the first one runs, so what the voice cannot say is known up front. A sentence
    // left with no phoneme the voice knows is dropped: its ids would be the start and end symbols alone.
    private (List<EncodedSentence> Encoded, string Unknown) Encode(IReadOnlyList<string> sentences)
    {
        var encoded = new List<EncodedSentence>(sentences.Count);
        var unknown = new List<Rune>();
        foreach (var sentence in sentences)
        {
            if (sentence is null)
                throw new ArgumentException("A sentence of phonemes is null.", nameof(sentences));

            var result = _voice!.Encoder.Encode(sentence);
            foreach (var phoneme in result.Unknown.EnumerateRunes())
            {
                if (!unknown.Contains(phoneme))
                    unknown.Add(phoneme);
            }

            if (result.PhonemeCount > 0)
                encoded.Add(result);
        }

        if (unknown.Count > 0)
        {
            Trace.TraceWarning(
                $"[OnnxSynthesizerModel] {ModelId}: skipped {unknown.Count} phoneme(s) the voice has no id for: " +
                string.Join(" ", unknown.Select(r => $"U+{r.Value:X4}")));
        }

        return (encoded, string.Concat(unknown));
    }

    private async Task<float[]> RunAsync(long[] phonemeIds, float[] scales, long? speakerId, CancellationToken cancellationToken)
    {
        await _lock.WaitAsync(cancellationToken);
        try
        {
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("input", new DenseTensor<long>(phonemeIds, [1, phonemeIds.Length])),
                NamedOnnxValue.CreateFromTensor("input_lengths", new DenseTensor<long>(new long[] { phonemeIds.Length }, [1])),
                NamedOnnxValue.CreateFromTensor("scales", new DenseTensor<float>(scales, [scales.Length]))
            };

            // The graph of a multi-speaker voice has a speaker input; a single-speaker one does not.
            if (speakerId is { } sid)
                inputs.Add(NamedOnnxValue.CreateFromTensor("sid", new DenseTensor<long>(new[] { sid }, [1])));

            // Bounded run: if the native call hangs (e.g. a cold GPU kernel init) or the
            // provider crashes, the session moves to the next provider and the run is retried once.
            return await _session!.RunWithRecoveryAsync((session, runOptions) =>
            {
                using var results = session.Run(inputs, session.OutputNames, runOptions);
                return results[0].AsTensor<float>().ToArray();
            }, cancellationToken: cancellationToken);
        }
        finally
        {
            _lock.Release();
        }
    }

    private async Task EnsureInitializedAsync(CancellationToken cancellationToken)
    {
        if (_isInitialized) return;

        await _lock.WaitAsync(cancellationToken);
        try
        {
            if (_isInitialized) return;

            // Resolve model info
            _modelInfo = SynthesizerModelRegistry.Default.Resolve(_options.ModelId);

            // Download model if needed
            var modelPath = await ResolveModelPathAsync(cancellationToken);

            // The config is the voice's contract: its phoneme ids, inference defaults, sample rate and speaker count.
            // A voice without one cannot be run correctly, so it is not run at all.
            var configPath = Path.Combine(modelPath, _modelInfo!.ConfigFile);
            if (!File.Exists(configPath))
            {
                throw new FileNotFoundException($"Voice config not found: {configPath}");
            }

            _voice = VoiceConfig.Parse(await File.ReadAllTextAsync(configPath, cancellationToken), _modelInfo);
            _modelInfo = _voice.Reconcile(_modelInfo);
            var (voice, voiceName) = (_voice, _modelInfo.AliasName);
            _phonemizer = new Lazy<IPhonemizer>(() => ResolvePhonemizer(_options.Phonemizer, voice, voiceName));

            // Load model
            var modelFilePath = Path.Combine(modelPath, _modelInfo.ModelFile);
            if (!File.Exists(modelFilePath))
            {
                throw new FileNotFoundException($"Model file not found: {modelFilePath}");
            }

            var result = await OnnxSessionFactory.CreateWithInfoAsync(
                modelFilePath,
                _options.Provider,
                ConfigureSessionOptions,
                _downloadProgress,
                cancellationToken);

            _session = RecoverableOnnxSession.FromResult(
                result, modelFilePath, ConfigureSessionOptions, logPrefix: "[OnnxSynthesizerModel]");

            _isInitialized = true;
        }
        finally
        {
            _lock.Release();
        }
    }

    private Task<string> ResolveModelPathAsync(CancellationToken cancellationToken) =>
        DownloadAsync(_modelInfo!, _options, _downloadProgress, cancellationToken);

    /// <summary>
    /// The directory a voice on local disk is read from (the id itself, or the directory that holds it), or null for a
    /// repository the load downloads.
    /// </summary>
    internal static string? LocalDirectory(SynthesizerModelInfo modelInfo)
    {
        if (Directory.Exists(modelInfo.Id))
            return modelInfo.Id;

        var parentDir = Path.GetDirectoryName(modelInfo.Id);
        return parentDir != null && Directory.Exists(parentDir) ? parentDir : null;
    }

    /// <summary>
    /// The download a load makes of the voice's model and config — or, with <see cref="SynthesizerOptions.DisableAutoDownload"/>,
    /// the cache read — and the directory they are in. Shared by the load and <see cref="LocalSynthesizer.DownloadModelAsync"/>,
    /// so both take the same files.
    /// </summary>
    internal static async Task<string> DownloadAsync(
        SynthesizerModelInfo modelInfo, SynthesizerOptions options, IProgress<DownloadProgress>? progress, CancellationToken cancellationToken)
    {
        if (LocalDirectory(modelInfo) is { } localDir)
            return localDir;

        using var downloader = new HuggingFaceDownloader(CacheDirectory(options), localFilesOnly: options.DisableAutoDownload);
        return await downloader.DownloadModelAsync(
            modelInfo.Id,
            files: VoiceFiles(modelInfo),
            subfolder: modelInfo.VoiceName,
            progress: progress,
            cancellationToken: cancellationToken);
    }

    /// <summary>
    /// The files <see cref="DownloadAsync"/> would fetch for the same voice and options, with their listed lengths; null for
    /// a voice on local disk. Downloads nothing.
    /// </summary>
    internal static async Task<DownloadPlan?> PlanAsync(
        SynthesizerModelInfo modelInfo, SynthesizerOptions options, CancellationToken cancellationToken)
    {
        if (LocalDirectory(modelInfo) is not null)
            return null;

        using var downloader = new HuggingFaceDownloader(CacheDirectory(options), localFilesOnly: options.DisableAutoDownload);
        return await downloader.PlanModelAsync(
            modelInfo.Id, files: VoiceFiles(modelInfo), subfolder: modelInfo.VoiceName, cancellationToken: cancellationToken);
    }

    /// <summary>
    /// The voice's files as paths relative to a snapshot (<c>/</c>-separated): the voices of one repository each have a
    /// subfolder of their own, so these are what deleting one voice deletes.
    /// </summary>
    internal static IEnumerable<string> SnapshotPaths(SynthesizerModelInfo modelInfo)
    {
        var prefix = string.IsNullOrEmpty(modelInfo.VoiceName) ? "" : modelInfo.VoiceName.TrimEnd('/') + "/";
        return VoiceFiles(modelInfo).Select(f => prefix + f);
    }

    internal static string CacheDirectory(SynthesizerOptions options) =>
        options.CacheDirectory ?? CacheManager.GetDefaultCacheDirectory();

    private static string[] VoiceFiles(SynthesizerModelInfo modelInfo) =>
        SupertonicFiles.Is(modelInfo) ? SupertonicFiles.All : [modelInfo.ModelFile, modelInfo.ConfigFile];

    private void ConfigureSessionOptions(SessionOptions options)
    {
        options.ApplyCommonOptions(_options);
    }

    private static byte[] FloatToBytes(float[] samples)
    {
        var bytes = new byte[samples.Length * 4];
        Buffer.BlockCopy(samples, 0, bytes, 0, bytes.Length);
        return bytes;
    }

    public ValueTask DisposeAsync()
    {
        if (_isDisposed) return ValueTask.CompletedTask;
        _isDisposed = true;

        _session?.Dispose();
        _lock.Dispose();
        return ValueTask.CompletedTask;
    }
}
