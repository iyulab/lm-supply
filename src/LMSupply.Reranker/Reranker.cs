using System.Diagnostics;
using LMSupply.Inference;
using LMSupply.Reranker.Core;
using LMSupply.Reranker.Infrastructure;
using LMSupply.Reranker.Models;
using LMSupply.Text;

namespace LMSupply.Reranker;

/// <summary>
/// A lightweight, zero-configuration semantic reranker for .NET.
/// </summary>
/// <remarks>
/// <para>
/// This class is thread-safe and can be shared across multiple threads.
/// For best performance, create a single instance and reuse it.
/// </para>
/// <example>
/// Basic usage:
/// <code>
/// var reranker = new Reranker();
/// var results = await reranker.RerankAsync("What is AI?", documents);
/// </code>
/// </example>
/// </remarks>
public sealed class Reranker : IRerankerModel, IDisposable
{
    private readonly RerankerOptions _options;
    private readonly IProgress<DownloadProgress>? _loadProgress;
    private readonly RerankerModelRegistry _registry;
    // Set once by the first initialization that completes. A failed or cancelled one leaves it null, so the next call
    // tries again instead of rethrowing a cached failure.
    private volatile RerankerState? _state;
    private readonly SemaphoreSlim _initLock = new(1, 1);
    private bool _disposed;

    // Runtime diagnostics
    private bool _isGpuActive;
    private IReadOnlyList<string> _activeProviders = Array.Empty<string>();

    /// <inheritdoc />
    public string ModelId => _options.ModelId;

    /// <inheritdoc />
    public bool IsGpuActive => _isGpuActive;

    /// <inheritdoc />
    public IReadOnlyList<string> ActiveProviders => _activeProviders;

    /// <inheritdoc />
    public ExecutionProvider RequestedProvider => _options.Provider;

    /// <inheritdoc />
    public long? EstimatedMemoryBytes => GetModelInfo()?.SizeBytes * 2;

    /// <summary>
    /// Initializes a new Reranker with default settings.
    /// Uses the default model (ms-marco-MiniLM-L-6-v2) with automatic download.
    /// </summary>
    public Reranker() : this(new RerankerOptions())
    {
    }

    /// <summary>
    /// Initializes a new Reranker with custom options.
    /// </summary>
    /// <param name="options">Configuration options.</param>
    /// <exception cref="ArgumentNullException">Options is null.</exception>
    public Reranker(RerankerOptions options) : this(options, loadProgress: null)
    {
    }

    /// <summary>
    /// Initializes a new Reranker whose first initialization reports its downloads.
    /// </summary>
    /// <param name="options">Configuration options.</param>
    /// <param name="loadProgress">Receives the model and runtime downloads the first initialization makes.</param>
    internal Reranker(RerankerOptions options, IProgress<DownloadProgress>? loadProgress)
    {
        _options = options?.Clone() ?? throw new ArgumentNullException(nameof(options));
        _loadProgress = loadProgress;
        _registry = RerankerModelRegistry.Default;
    }

    /// <inheritdoc />
    public async Task<IReadOnlyList<RankedResult>> RerankAsync(
        string query,
        IEnumerable<string> documents,
        int? topK = null,
        CancellationToken cancellationToken = default)
    {
        ValidateInputs(query, documents, out var docList);

        var scores = await ScoreInternalAsync(query, docList, cancellationToken);

        // Warn if all scores are near-zero — may indicate model output shape mismatch
        if (scores.Length > 0 && scores.All(s => MathF.Abs(s) < 1e-4f))
        {
            Trace.TraceWarning(
                $"[Reranker] All rerank scores are near-zero (max={scores.Max():E2}) for model '{ModelId}'. " +
                "This may indicate an OutputShape mismatch between the model and the expected configuration.");
        }

        var results = new RankedResult[docList.Count];
        for (var i = 0; i < docList.Count; i++)
        {
            results[i] = new RankedResult(i, scores[i], docList[i]);
        }

        Array.Sort(results);

        if (topK.HasValue && topK.Value < results.Length)
        {
            return results[..topK.Value];
        }

        return results;
    }

    /// <inheritdoc />
    public async Task<float[]> ScoreAsync(
        string query,
        IEnumerable<string> documents,
        CancellationToken cancellationToken = default)
    {
        ValidateInputs(query, documents, out var docList);
        return await ScoreInternalAsync(query, docList, cancellationToken);
    }

    /// <inheritdoc />
    public async Task<IReadOnlyList<IReadOnlyList<RankedResult>>> RerankBatchAsync(
        IEnumerable<string> queries,
        IEnumerable<IEnumerable<string>> documentSets,
        int? topK = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(queries);
        ArgumentNullException.ThrowIfNull(documentSets);

        var queryList = queries.ToList();
        var docSetList = documentSets.Select(d => d.ToList()).ToList();

        if (queryList.Count != docSetList.Count)
        {
            throw new ArgumentException(
                "Number of queries must match number of document sets.",
                nameof(documentSets));
        }

        var results = new List<IReadOnlyList<RankedResult>>(queryList.Count);

        for (var i = 0; i < queryList.Count; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var ranked = await RerankAsync(queryList[i], docSetList[i], topK, cancellationToken);
            results.Add(ranked);
        }

        return results;
    }

    /// <inheritdoc />
    public async Task WarmupAsync(CancellationToken cancellationToken = default)
    {
        _ = await GetStateAsync(cancellationToken);
    }

    /// <inheritdoc />
    public RerankerModelInfo? GetModelInfo()
    {
        return _state?.ModelInfo;
    }

    private async Task<float[]> ScoreInternalAsync(
        string query,
        List<string> documents,
        CancellationToken cancellationToken)
    {
        var state = await GetStateAsync(cancellationToken);
        cancellationToken.ThrowIfCancellationRequested();

        var allScores = new float[documents.Count];
        var pairs = documents.ConvertAll(document => state.Tokenizer.EncodePair(query, document));

        // Each batch runs under its own inference bound (a cold GPU kernel init that hangs is
        // recovered by falling back to the next provider and retrying that batch once), so the
        // bound scales with one batch's work rather than with the caller's document count.
        var maxPadded = state.Inference.IsGpuActive ? double.PositiveInfinity : PairBatches.MaxPaddedOnCpu;
        foreach (var indexes in PairBatches.Split(pairs.ConvertAll(pair => pair.Length), _options.BatchSize, maxPadded))
        {
            cancellationToken.ThrowIfCancellationRequested();

            var batch = new EncodedPairBatch(indexes.Length, indexes.Max(i => pairs[i].Length));
            for (var i = 0; i < indexes.Length; i++)
                batch.SetPair(i, pairs[indexes[i]], state.Tokenizer.PadTokenId);

            var scores = await state.Inference.InferAsync(batch, cancellationToken);
            for (var i = 0; i < indexes.Length; i++)
                allScores[indexes[i]] = scores[i];
        }

        return allScores;
    }

    private async Task<RerankerState> GetStateAsync(CancellationToken cancellationToken)
    {
        if (_state is { } state)
            return state;

        ObjectDisposedException.ThrowIf(_disposed, this);
        await _initLock.WaitAsync(cancellationToken);
        try
        {
            return _state ??= await InitializeAsync(cancellationToken);
        }
        finally
        {
            _initLock.Release();
        }
    }

    private async Task<RerankerState> InitializeAsync(CancellationToken cancellationToken)
    {
        // Resolve model
        var modelInfo = _registry.Resolve(_options.ModelId);

        // Ensure model files are available
        using var modelManager = new ModelManager(
            _options.CacheDirectory,
            !_options.DisableAutoDownload);

        modelInfo = await modelManager.SelectBuildAsync(modelInfo, _options.QuantizationHint, cancellationToken);
        var modelPaths = await modelManager.EnsureModelAsync(modelInfo, _loadProgress, cancellationToken);

        // Initialize tokenizer using Text.Core with auto-detection
        // This supports WordPiece, Unigram, and BPE tokenizers
        var modelDir = Path.GetDirectoryName(modelPaths.TokenizerPath)!;

        var maxLength = _options.MaxSequenceLength
            ?? (modelInfo.IsLengthAssumed ? ModelLength.Read(modelDir) : null)
            ?? modelInfo.MaxSequenceLength;
        modelInfo = modelInfo with { MaxSequenceLength = maxLength };
        var tokenizer = await TokenizerFactory.CreateAutoPairAsync(modelDir, maxLength, cancellationToken);

        try
        {
            // Initialize inference engine (use async to ensure RuntimeManager initializes native binaries)
            var inference = await CrossEncoderInference.CreateAsync(
                modelPaths.ModelPath,
                modelInfo,
                _options.Provider,
                _options,
                _loadProgress,
                cancellationToken);

            // Store runtime diagnostics
            _isGpuActive = inference.IsGpuActive;
            _activeProviders = inference.ActiveProviders;

            return new RerankerState(modelInfo, tokenizer, inference);
        }
        catch
        {
            tokenizer.Dispose();
            throw;
        }
    }

    private static void ValidateInputs(string query, IEnumerable<string> documents, out List<string> docList)
    {
        ArgumentNullException.ThrowIfNull(query);
        ArgumentNullException.ThrowIfNull(documents);

        if (string.IsNullOrWhiteSpace(query))
        {
            throw new ArgumentException("Query cannot be empty or whitespace.", nameof(query));
        }

        docList = documents.ToList();

        if (docList.Count == 0)
        {
            throw new ArgumentException("Documents collection cannot be empty.", nameof(documents));
        }
    }

    /// <summary>Disposes synchronously, for a container disposed with <c>Dispose()</c> (it throws on a service that is only <see cref="IAsyncDisposable"/>).</summary>
    public void Dispose() => DisposeAsync().AsTask().GetAwaiter().GetResult();

    /// <inheritdoc />
    public async ValueTask DisposeAsync()
    {
        if (_disposed) return;

        _disposed = true;

        // An initialization still running finishes first, so the state it sets is disposed here, not leaked.
        await _initLock.WaitAsync();
        try
        {
            if (_state is { } state)
            {
                state.Tokenizer.Dispose();
                state.Inference.Dispose();
                _state = null;
            }
        }
        finally
        {
            _initLock.Release();
        }

        _initLock.Dispose();
    }

    /// <summary>
    /// Internal state holding initialized components.
    /// </summary>
    private sealed record RerankerState(
        RerankerModelInfo ModelInfo,
        IPairTokenizer Tokenizer,
        CrossEncoderInference Inference);
}
