using System.Diagnostics;
using LMSupply.Download;
using LMSupply.Llama.Gguf;
using LMSupply.Llama.Server;
using LMSupply.Reranker.Core;
using LMSupply.Reranker.Models;

namespace LMSupply.Reranker.Inference;

/// <summary>
/// GGUF reranker model implementation using llama-server with rank pooling.
/// </summary>
/// <remarks>
/// llama-server's <c>relevance_score</c> under rank pooling is the classifier's raw logit. It is mapped
/// through the same sigmoid the ONNX cross-encoder path applies, so that <see cref="RankedResult.Score"/>
/// is the documented 0..1 relevance on every backend and a threshold a caller calibrated on one backend
/// keeps its meaning on the other. The sigmoid is monotonic: the ranking is the one the logits give.
/// </remarks>
internal sealed class LlamaServerRerankerModel : IRerankerModel
{
    // The server lease, replaced with a new server (same configuration) when the held one has exited.
    private readonly RestartingLease<ServerLease> _lease;
    private readonly RerankerOptions _options;
    private readonly string _modelPath;
    private readonly int _maxSequenceLength;
    private bool _disposed;

    private LlamaServerRerankerModel(
        string modelId,
        string modelPath,
        ServerLease serverLease,
        Func<CancellationToken, Task<ServerLease>> relet,
        RerankerOptions options,
        int maxSequenceLength)
    {
        ModelId = modelId;
        _modelPath = modelPath;
        _lease = RestartingServerLease.Create(serverLease, relet, $"LlamaServerRerankerModel '{modelId}'");
        _options = options;
        _maxSequenceLength = maxSequenceLength;
    }

    /// <summary>
    /// Loads a GGUF reranker model using llama-server.
    /// </summary>
    public static async Task<LlamaServerRerankerModel> LoadAsync(
        string modelId,
        string modelPath,
        RerankerOptions options,
        IProgress<DownloadProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        // 1. Get llama-server via update service
        progress?.Report(new DownloadProgress
        {
            FileName = "llama-server",
            Kind = DownloadKind.Runtime,
            Phase = DownloadPhase.Preparing
        });

        var preferredBackend = global::LMSupply.Llama.LlamaBackendSelector.MapProvider(
            options.Provider, Hardware.HardwareProfile.For(options.Provider).GpuInfo);
        var updateService = LlamaServerUpdateService.Resolve(options.ServerUpdateOptions);
        // With downloads disabled the server comes from the cache only, with no update check: the load makes no request.
        var installation = await updateService.AcquireServerAsync(
            preferredBackend,
            options.DisableAutoDownload,
            progress,
            cancellationToken);

        var serverPath = installation.ServerPath;
        var backend = installation.Backend;

        // 2. Configure server for reranking mode (embedding + rank pooling). The pool reports Loading when it
        // starts a server.
        // The length comes from the file when the options leave it unset, as for a GGUF embedder.
        var metadata = await GgufMetadataReader.ReadAsync(modelPath, false, cancellationToken);
        var maxSequenceLength = SequenceLengthFor(options.MaxSequenceLength, metadata?.ContextLength);

        var serverConfig = new LlamaServerConfig
        {
            ModelPath = modelPath,
            Port = 0, // Auto-assign
            ContextSize = maxSequenceLength,
            GpuLayers = backend == LlamaServerBackend.Cpu ? 0 : -1,
            // Rank pooling reads a query and its passage in one physical batch, so both batch sizes hold the whole
            // context; with 512 a longer pair was refused whatever the context size.
            BatchSize = maxSequenceLength,
            UBatchSize = maxSequenceLength,
            Parallel = 1,
            Mode = ServerMode.Reranking, // Enables --embedding and --pooling rank
            Pooling = PoolingType.Rank,
            ServerVersion = installation.Version,
            ShutdownTimeout = TimeSpan.FromSeconds(10)
        };

        // 3. Lease server from pool; under Auto, on the CPU when the GPU has too little free memory
        var serverLease = await GpuMemoryFallback.LeaseAsync(
            serverPath,
            serverConfig,
            backend,
            options.Provider,
            progress,
            cancellationToken);

        return new LlamaServerRerankerModel(
            modelId,
            modelPath,
            serverLease,
            ct => GpuMemoryFallback.LeaseAsync(serverPath, serverConfig, backend, options.Provider, null, ct),
            options,
            maxSequenceLength);
    }

    /// <summary>
    /// The longest context taken from a file's trained length when the options set none: a longer one costs memory most
    /// passages never use. Set <see cref="RerankerOptions.MaxSequenceLength"/> to go higher.
    /// </summary>
    internal const int MaxAutomaticContextLength = 8192;

    /// <summary>The length of a file that does not say what it was trained to.</summary>
    internal const int FallbackSequenceLength = 512;

    /// <summary>
    /// The sequence length a load serves: the caller's, else the file's trained length up to
    /// <see cref="MaxAutomaticContextLength"/>, else <see cref="FallbackSequenceLength"/>.
    /// </summary>
    internal static int SequenceLengthFor(int? requested, int? trained) =>
        requested ?? (trained is > 0 ? Math.Min(trained.Value, MaxAutomaticContextLength) : FallbackSequenceLength);

    /// <inheritdoc />
    public string ModelId { get; }

    /// <inheritdoc />
    public long? EstimatedMemoryBytes => CacheManager.TryGetContentLength(_modelPath, out var length) ? length * 2 : null;

    /// <inheritdoc />
    public bool IsGpuActive => _lease.Current.Backend != LlamaServerBackend.Cpu;

    /// <inheritdoc />
    public IReadOnlyList<string> ActiveProviders => IsGpuActive
        ? [$"llama-server-{_lease.Current.Backend}", "CPU"]
        : ["llama-server-CPU"];

    /// <inheritdoc />
    public ExecutionProvider RequestedProvider => _options.Provider;

    /// <inheritdoc />
    public async Task<IReadOnlyList<RankedResult>> RerankAsync(
        string query,
        IEnumerable<string> documents,
        int? topK = null,
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();

        var docList = documents.ToList();
        if (docList.Count == 0)
        {
            return [];
        }

        var results = await RankAsync(query, docList, topK ?? docList.Count, cancellationToken);

        // Warn if all scores are near-zero — likely model incompatibility with --pooling rank
        // (e.g., generative rerankers like Qwen3-Reranker require prompt-based scoring, not rank pooling)
        if (AllLogitsNearZero(results))
        {
            Trace.TraceWarning(
                $"[LlamaServerReranker] All raw rerank scores are near-zero (max={results.Max(r => r.RelevanceScore):E2}). " +
                $"Model '{ModelId}' may be incompatible with llama-server's rank pooling mode. " +
                "Generative rerankers (e.g., Qwen3-Reranker) require prompt-based scoring, not --pooling rank. " +
                "Consider using a cross-encoder model (e.g., gpustack/bge-reranker-v2-m3-GGUF).");
        }

        return ToRankedResults(results, docList, topK);
    }

    /// <summary>The server's rows for the documents, each cut with the query to what the model reads.</summary>
    private async Task<IReadOnlyList<RerankResult>> RankAsync(
        string query, IReadOnlyList<string> documents, int topN, CancellationToken cancellationToken)
    {
        var client = (await _lease.GetAsync(cancellationToken).ConfigureAwait(false)).Client;
        var fitter = new PairFitter(client.CountPlainTextTokensAsync, _maxSequenceLength);
        var (fittedQuery, fittedDocuments) = await fitter.FitAsync(query, documents, cancellationToken);
        return await client.RerankAsync(fittedQuery, fittedDocuments, topN, cancellationToken);
    }

    /// <summary>
    /// The server's rows as ranked results: logit to 0..1 score, best first, cut to <paramref name="topK"/>.
    /// </summary>
    internal static IReadOnlyList<RankedResult> ToRankedResults(
        IReadOnlyList<RerankResult> serverResults,
        IReadOnlyList<string> documents,
        int? topK)
    {
        var ranked = serverResults
            .Select(r => new RankedResult(r.Index, ScoreNormalizer.Sigmoid(r.RelevanceScore), documents[r.Index]))
            .OrderByDescending(r => r.Score)
            .ToList();

        return topK.HasValue && topK.Value < ranked.Count
            ? ranked.Take(topK.Value).ToList()
            : ranked;
    }

    /// <summary>
    /// The server's rows as 0..1 scores in the order the documents were given.
    /// </summary>
    internal static float[] ToScores(IReadOnlyList<RerankResult> serverResults, int documentCount)
    {
        var scores = new float[documentCount];
        foreach (var result in serverResults)
        {
            scores[result.Index] = ScoreNormalizer.Sigmoid(result.RelevanceScore);
        }

        return scores;
    }

    /// <summary>
    /// A model that rank pooling cannot score answers every pair with a logit of about zero. The test is
    /// on the raw logits: after the sigmoid that signature reads 0.5, not 0.
    /// </summary>
    internal static bool AllLogitsNearZero(IReadOnlyList<RerankResult> serverResults)
        => serverResults.Count > 0 && serverResults.All(r => MathF.Abs(r.RelevanceScore) < 1e-4f);

    /// <inheritdoc />
    public async Task<float[]> ScoreAsync(
        string query,
        IEnumerable<string> documents,
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();

        var docList = documents.ToList();
        if (docList.Count == 0)
        {
            return [];
        }

        var results = await RankAsync(query, docList, docList.Count, cancellationToken);

        return ToScores(results, docList.Count);
    }

    /// <inheritdoc />
    public async Task<IReadOnlyList<IReadOnlyList<RankedResult>>> RerankBatchAsync(
        IEnumerable<string> queries,
        IEnumerable<IEnumerable<string>> documentSets,
        int? topK = null,
        CancellationToken cancellationToken = default)
    {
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
        // Perform a minimal rerank to warm up
        await RerankAsync("warmup query", ["warmup document"], cancellationToken: cancellationToken);
    }

    /// <inheritdoc />
    public RerankerModelInfo? GetModelInfo() => new()
    {
        Id = ModelId,
        AliasName = "gguf",
        DisplayName = Path.GetFileNameWithoutExtension(_modelPath),
        Parameters = 0, // Unknown for GGUF
        MaxSequenceLength = _maxSequenceLength,
        SizeBytes = EstimatedMemoryBytes ?? 0,
        OnnxFile = "", // N/A for GGUF
        TokenizerFile = "", // N/A - llama-server handles tokenization
        Description = $"GGUF reranker model via llama-server-{_lease.Current.Backend}"
    };

    private void ThrowIfDisposed()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
    }

    public async ValueTask DisposeAsync()
    {
        if (_disposed)
            return;

        _disposed = true;
        await _lease.DisposeAsync();
    }
}
