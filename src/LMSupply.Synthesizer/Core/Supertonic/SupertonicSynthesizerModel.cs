using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Text;
using LMSupply.Inference;
using LMSupply.Synthesizer.Models;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace LMSupply.Synthesizer.Core.Supertonic;

/// <summary>
/// Runs a Supertonic model: text goes in as characters, a predictor says how long it takes, an estimator shapes noise into
/// the latent of the speech in a few steps, and a vocoder makes the samples.
/// </summary>
internal sealed class SupertonicSynthesizerModel : ISynthesizerModel
{
    // The steps, the pace and the pause between two pieces are the defaults of the model's own pipeline.
    private const int Steps = 8;
    private const float Pace = 1.05f;
    private const double PauseSeconds = 0.3;

    private static readonly PhonemeScheme Scheme = new() { Type = VoiceConfig.TextType };

    private readonly SynthesizerOptions _options;
    private readonly IProgress<DownloadProgress>? _downloadProgress;
    private readonly SemaphoreSlim _lock = new(1, 1);
    private readonly ConcurrentDictionary<int, SupertonicFiles.SpeakerStyle> _styles = new();
    private SynthesizerModelInfo? _modelInfo;
    private Loaded? _loaded;
    private bool _isDisposed;

    private sealed record Loaded(
        string Directory,
        SupertonicFiles.Layout Layout,
        SupertonicText Text,
        RecoverableOnnxSession DurationPredictor,
        RecoverableOnnxSession TextEncoder,
        RecoverableOnnxSession VectorEstimator,
        RecoverableOnnxSession Vocoder);

    private sealed record Piece(long[] Ids, string Text, string Language, string Unknown);

    public SupertonicSynthesizerModel(SynthesizerOptions options, IProgress<DownloadProgress>? downloadProgress = null)
    {
        _options = options.Clone();
        _downloadProgress = downloadProgress;
    }

    public string ModelId => _modelInfo?.Id ?? _options.ModelId;

    // The estimator runs once per step and holds most of the weights: where it runs is where the model runs.
    public bool IsGpuActive => _loaded?.VectorEstimator.IsGpuActive ?? false;
    public IReadOnlyList<string> ActiveProviders => _loaded?.VectorEstimator.ActiveProviders ?? [];
    public ExecutionProvider RequestedProvider => _options.Provider;
    public long? EstimatedMemoryBytes => _modelInfo?.SizeBytes * 2;
    public string? Voice => _modelInfo?.VoiceName;
    public int SampleRate => _loaded?.Layout.SampleRate ?? _modelInfo?.SampleRate ?? 44100;
    public PhonemeScheme PhonemeScheme => Scheme;
    public SynthesizerModelInfo? GetModelInfo() => _modelInfo;

    public Task WarmupAsync(CancellationToken cancellationToken = default) => EnsureLoadedAsync(cancellationToken);

    public async Task<SynthesisResult> SynthesizeAsync(
        string text, SynthesizeOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(text);
        var loaded = await EnsureLoadedAsync(cancellationToken);
        var watch = Stopwatch.StartNew();
        var (sentences, unread, language) = await ReadAsync(loaded, text, options, cancellationToken);
        return await CollectAsync(loaded, sentences, unread, language, text, options, watch, cancellationToken);
    }

    public async Task<SynthesisResult> SynthesizePhonemesAsync(
        IReadOnlyList<string> sentences, SynthesizeOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(sentences);
        var loaded = await EnsureLoadedAsync(cancellationToken);
        return await CollectAsync(loaded, sentences, unread: null, language: null, text: null, options, Stopwatch.StartNew(), cancellationToken);
    }

    public async Task SynthesizeToStreamAsync(
        string text, Stream outputStream, SynthesizeOptions? options = null, CancellationToken cancellationToken = default)
    {
        var result = await SynthesizeAsync(text, options, cancellationToken);
        await outputStream.WriteAsync(OnnxSynthesizerModel.Format(result, options), cancellationToken);
    }

    public async Task SynthesizeToFileAsync(
        string text, string outputPath, SynthesizeOptions? options = null, CancellationToken cancellationToken = default)
    {
        // Synthesize first: text that is refused leaves no file behind.
        var result = await SynthesizeAsync(text, options, cancellationToken);
        await File.WriteAllBytesAsync(outputPath, OnnxSynthesizerModel.Format(result, options), cancellationToken);
    }

    public async IAsyncEnumerable<AudioChunk> SynthesizeStreamingAsync(
        string text, SynthesizeOptions? options = null, [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(text);
        var loaded = await EnsureLoadedAsync(cancellationToken);
        var (sentences, unread, language) = await ReadAsync(loaded, text, options, cancellationToken);
        await foreach (var chunk in StreamAsync(loaded, Encode(loaded, sentences, language, text, options), unread, options, cancellationToken))
            yield return chunk;
    }

    public async IAsyncEnumerable<AudioChunk> SynthesizePhonemesStreamingAsync(
        IReadOnlyList<string> sentences, SynthesizeOptions? options = null, [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(sentences);
        var loaded = await EnsureLoadedAsync(cancellationToken);
        await foreach (var chunk in StreamAsync(loaded, Encode(loaded, sentences, null, null, options), unread: null, options, cancellationToken))
            yield return chunk;
    }

    private async Task<(IReadOnlyList<string> Sentences, IReadOnlyList<string>? Unread, string? Language)> ReadAsync(
        Loaded loaded, string text, SynthesizeOptions? options, CancellationToken cancellationToken)
    {
        var language = SupertonicText.ResolveLanguage(options?.Language, text);
        if (_options.Phonemizer is { } callers)
        {
            var said = await callers.PhonemizeAsync(text, Scheme with { Language = language }, cancellationToken)
                ?? throw new InvalidOperationException($"{callers.GetType().Name}.PhonemizeAsync returned null.");
            return (said, null, language);
        }

        var read = loaded.Text.Read(text, language);
        return (read.Sentences, read.Unread, language);
    }

    private List<Piece> Encode(Loaded loaded, IReadOnlyList<string> sentences, string? language, string? text, SynthesizeOptions? options)
    {
        var pieces = new List<Piece>(sentences.Count);
        var unknown = "";
        foreach (var sentence in sentences)
        {
            if (sentence is null)
                throw new ArgumentException("A sentence of phonemes is null.", nameof(sentences));

            var spoken = language ?? SupertonicText.ResolveLanguage(options?.Language, sentence);
            var ids = loaded.Text.Encode(sentence, spoken, out var missing);
            unknown = UnreadCharacters.Union([unknown, missing]);
            if (ids.Length > 0)
                pieces.Add(new Piece(ids, sentence, spoken, missing));
        }

        return pieces.Count > 0
            ? pieces
            : throw OnnxSynthesizerModel.NothingToSay(text, sentences, unknown, ModelId, language: null);
    }

    private async Task<SynthesisResult> CollectAsync(
        Loaded loaded, IReadOnlyList<string> sentences, IReadOnlyList<string>? unread, string? language, string? text,
        SynthesizeOptions? options, Stopwatch watch, CancellationToken cancellationToken)
    {
        var pieces = Encode(loaded, sentences, language, text, options);
        var parts = new List<float[]>(pieces.Count);
        await foreach (var chunk in StreamAsync(loaded, pieces, unread, options, cancellationToken))
            parts.Add(chunk.Samples);

        watch.Stop();
        return new SynthesisResult
        {
            AudioSamples = parts.Count == 1 ? parts[0] : [.. parts.SelectMany(p => p)],
            SampleRate = loaded.Layout.SampleRate,
            InferenceTimeMs = watch.Elapsed.TotalMilliseconds,
            Text = text,
            Phonemes = [.. sentences],
            UnknownPhonemes = UnreadCharacters.Union(pieces.Select(p => p.Unknown)),
            UnreadCharacters = unread is null ? null : UnreadCharacters.Union(unread)
        };
    }

    private async IAsyncEnumerable<AudioChunk> StreamAsync(
        Loaded loaded, List<Piece> pieces, IReadOnlyList<string>? unread, SynthesizeOptions? options,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var speed = options?.Speed ?? 1.0f;
        if (!(speed > 0) || float.IsInfinity(speed))
            throw new ArgumentOutOfRangeException(nameof(options), speed, "SynthesizeOptions.Speed must be a positive, finite number.");
        var style = StyleOf(loaded, options);

        for (var i = 0; i < pieces.Count; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var last = i == pieces.Count - 1;
            yield return new AudioChunk
            {
                // The pause before the next piece belongs to this chunk, so the chunks played in a row are the whole audio.
                Samples = await RunAsync(loaded, pieces[i].Ids, style, speed * Pace, last ? 0 : PauseSeconds, cancellationToken),
                SampleRate = loaded.Layout.SampleRate,
                Index = i,
                IsFinal = last,
                UnknownPhonemes = pieces[i].Unknown,
                UnreadCharacters = unread is null ? null : i < unread.Count ? unread[i] : ""
            };
        }
    }

    private SupertonicFiles.SpeakerStyle StyleOf(Loaded loaded, SynthesizeOptions? options)
    {
        var speakerId = options?.SpeakerId ?? 0;
        if (speakerId < 0 || speakerId >= SupertonicFiles.Speakers.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(options), speakerId,
                $"SynthesizeOptions.SpeakerId must be between 0 and {SupertonicFiles.Speakers.Length - 1} for this voice.");
        }

        return _styles.GetOrAdd(speakerId, id => SupertonicFiles.ReadStyle(loaded.Directory, SupertonicFiles.Speakers[id], ModelId));
    }

    private async Task<float[]> RunAsync(
        Loaded loaded, long[] ids, SupertonicFiles.SpeakerStyle style, float pace, double pause, CancellationToken cancellationToken)
    {
        await _lock.WaitAsync(cancellationToken);
        try
        {
            ObjectDisposedException.ThrowIf(_isDisposed, this);
            var text = NamedOnnxValue.CreateFromTensor("text_ids", new DenseTensor<long>(ids, [1, ids.Length]));
            var textMask = Ones("text_mask", ids.Length);
            var voice = Input("style_ttl", style.Voice.Values, style.Voice.Dimensions);

            var (duration, _) = await RunSessionAsync(loaded.DurationPredictor,
                [text, Input("style_dp", style.Duration.Values, style.Duration.Dimensions), textMask], cancellationToken);
            var (embedded, embeddedShape) = await RunSessionAsync(loaded.TextEncoder, [text, voice, textMask], cancellationToken);

            var layout = loaded.Layout;
            var steps = Math.Max(1, (int)Math.Ceiling(duration[0] / pace * layout.SampleRate / layout.SamplesPerStep));
            int[] shape = [1, layout.Channels, steps];
            var latent = Noise(layout.Channels * steps);
            var embedding = Input("text_emb", embedded, embeddedShape);
            var latentMask = Ones("latent_mask", steps);
            var total = Input("total_step", [Steps], [1]);
            for (var step = 0; step < Steps; step++)
            {
                (latent, _) = await RunSessionAsync(loaded.VectorEstimator,
                    [Input("noisy_latent", latent, shape), embedding, voice, textMask, latentMask, Input("current_step", [step], [1]), total],
                    cancellationToken);
            }

            var (samples, _) = await RunSessionAsync(loaded.Vocoder, [Input("latent", latent, shape)], cancellationToken);
            if (pause > 0)
                Array.Resize(ref samples, samples.Length + (int)(pause * layout.SampleRate));
            return samples;
        }
        finally
        {
            _lock.Release();
        }
    }

    private static NamedOnnxValue Input(string name, float[] values, int[] shape) =>
        NamedOnnxValue.CreateFromTensor(name, new DenseTensor<float>(values, shape));

    private static NamedOnnxValue Ones(string name, int length)
    {
        var values = new float[length];
        Array.Fill(values, 1f);
        return Input(name, values, [1, 1, length]);
    }

    // Normal noise, from the same seed every time: the same text is the same audio on the same machine.
    private static float[] Noise(int length)
    {
        var random = new Random(0);
        var noise = new float[length];
        for (var i = 0; i < length; i++)
            noise[i] = (float)(Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble()));
        return noise;
    }

    private static Task<(float[] Values, int[] Shape)> RunSessionAsync(
        RecoverableOnnxSession session, NamedOnnxValue[] inputs, CancellationToken cancellationToken) =>
        session.RunWithRecoveryAsync((inference, runOptions) =>
        {
            using var results = inference.Run(inputs, inference.OutputNames, runOptions);
            var tensor = results[0].AsTensor<float>();
            return (tensor.ToArray(), tensor.Dimensions.ToArray());
        }, cancellationToken: cancellationToken);

    private async Task<Loaded> EnsureLoadedAsync(CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(_isDisposed, this);
        if (_loaded is { } already)
            return already;

        await _lock.WaitAsync(cancellationToken);
        var sessions = new List<RecoverableOnnxSession>(4);
        try
        {
            if (_loaded is { } other)
                return other;

            _modelInfo = SynthesizerModelRegistry.Default.Resolve(_options.ModelId);
            var directory = await OnnxSynthesizerModel.DownloadAsync(_modelInfo, _options, _downloadProgress, cancellationToken);
            var layout = SupertonicFiles.ReadLayout(directory, _modelInfo.Id);
            var text = new SupertonicText(SupertonicFiles.ReadCharacterIds(directory, _modelInfo.Id));
            foreach (var file in new[]
                     { SupertonicFiles.DurationPredictor, SupertonicFiles.TextEncoder, SupertonicFiles.VectorEstimator, SupertonicFiles.Vocoder })
            {
                var path = Path.Combine(directory, file);
                if (!File.Exists(path))
                    throw new FileNotFoundException($"Model file not found: {path}", path);

                var created = await OnnxSessionFactory.CreateWithInfoAsync(
                    path, _options.Provider, ConfigureSessionOptions, _downloadProgress, cancellationToken);
                sessions.Add(RecoverableOnnxSession.FromResult(
                    created, path, ConfigureSessionOptions, logPrefix: "[SupertonicSynthesizerModel]"));
            }

            _modelInfo = _modelInfo with { SampleRate = layout.SampleRate, NumSpeakers = SupertonicFiles.Speakers.Length };
            _loaded = new Loaded(directory, layout, text, sessions[0], sessions[1], sessions[2], sessions[3]);
            return _loaded;
        }
        finally
        {
            if (_loaded is null)
                sessions.ForEach(s => s.Dispose());
            _lock.Release();
        }
    }

    private void ConfigureSessionOptions(SessionOptions options) => options.ApplyCommonOptions(_options);

    public ValueTask DisposeAsync()
    {
        if (_isDisposed)
            return ValueTask.CompletedTask;
        _isDisposed = true;

        if (_loaded is { } loaded)
        {
            loaded.DurationPredictor.Dispose();
            loaded.TextEncoder.Dispose();
            loaded.VectorEstimator.Dispose();
            loaded.Vocoder.Dispose();
        }

        _lock.Dispose();
        return ValueTask.CompletedTask;
    }
}
