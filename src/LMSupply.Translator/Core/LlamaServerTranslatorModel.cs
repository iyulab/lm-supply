using System.Diagnostics;
using LMSupply.Core.Download;
using LMSupply.Download;
using LMSupply.Exceptions;
using LMSupply.Llama.Server;
using LMSupply.Translator.Models;

namespace LMSupply.Translator.Core;

/// <summary>
/// A multilingual translation model in one GGUF file, on llama-server: one chat completion per text, in the words the model's
/// family was trained on, decoded greedily.
/// </summary>
internal sealed class LlamaServerTranslatorModel : ITranslatorModel
{
    /// <summary>The quantization loaded when the caller names none.</summary>
    internal const string DefaultQuantization = "Q4_K_M";

    private readonly TranslatorModelInfo _info;
    private readonly TranslatorOptions _options;
    private readonly Func<CancellationToken, ValueTask<LlamaServerClient>> _client;
    private readonly RestartingLease<ServerLease>? _lease;
    private bool _disposed;

    /// <param name="info">The model, with its languages decided.</param>
    /// <param name="options">The load's options.</param>
    /// <param name="client">The client of the server, current when called (a restarted server has a new one).</param>
    /// <param name="lease">Disposed with the translator; null when the caller owns the server.</param>
    internal LlamaServerTranslatorModel(
        TranslatorModelInfo info,
        TranslatorOptions options,
        Func<CancellationToken, ValueTask<LlamaServerClient>> client,
        RestartingLease<ServerLease>? lease)
    {
        IndexTranslate.ThrowIfUnsupported(info);
        _info = info;
        _options = options;
        _client = client;
        _lease = lease;
    }

    internal static async Task<LlamaServerTranslatorModel> LoadAsync(
        TranslatorModelInfo info,
        TranslatorOptions options,
        IProgress<DownloadProgress>? progress,
        CancellationToken cancellationToken)
    {
        // Before the download: a pair the model cannot be asked for would only fail after it.
        IndexTranslate.ThrowIfUnsupported(info);

        var modelPath = await DownloadAsync(info, options, progress, cancellationToken).ConfigureAwait(false);

        progress?.Report(new DownloadProgress
        {
            FileName = "llama-server",
            Kind = DownloadKind.Runtime,
            Phase = DownloadPhase.Preparing
        });

        var preferredBackend = global::LMSupply.Llama.LlamaBackendSelector.MapProvider(
            options.Provider, Hardware.HardwareProfile.For(options.Provider).GpuInfo);
        // With downloads disabled the server comes from the cache only, with no update check: the load makes no request.
        var installation = await LlamaServerUpdateService.Resolve(options.ServerUpdateOptions)
            .AcquireServerAsync(preferredBackend, options.DisableAutoDownload, progress, cancellationToken).ConfigureAwait(false);

        var (serverPath, backend) = (installation.ServerPath, installation.Backend);
        var config = new LlamaServerConfig
        {
            ModelPath = modelPath,
            Port = 0, // Auto-assign
            ContextSize = IndexTranslate.ContextSize,
            GpuLayers = backend == LlamaServerBackend.Cpu ? 0 : -1,
            BatchSize = 512,
            Parallel = 1,
            Mode = ServerMode.Generation,
            ServerVersion = installation.Version,
            ShutdownTimeout = TimeSpan.FromSeconds(10)
        };
        var first = await GpuMemoryFallback.LeaseAsync(serverPath, config, backend, options.Provider, progress, cancellationToken).ConfigureAwait(false);
        var lease = RestartingServerLease.Create(
            first,
            ct => GpuMemoryFallback.LeaseAsync(serverPath, config, backend, options.Provider, null, ct),
            $"LocalTranslator '{Path.GetFileName(modelPath)}'");

        return new LlamaServerTranslatorModel(
            info, options, async ct => (await lease.GetAsync(ct).ConfigureAwait(false)).Client, lease);
    }

    /// <summary>The path of the GGUF file a load opens, fetched when it is not cached.</summary>
    internal static async Task<string> DownloadAsync(
        TranslatorModelInfo info, TranslatorOptions options, IProgress<DownloadProgress>? progress, CancellationToken cancellationToken)
    {
        if (LocalFile(info) is { } file)
        {
            progress?.Report(DownloadProgress.FileInPlace(Path.GetFileName(file), file));
            return file;
        }

        using var downloader = new GgufDownloader(OnnxTranslatorModel.CacheDirectory(options), options.DisableAutoDownload);
        return await downloader.DownloadAsync(info.Id, Quantization(options), progress, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>The plan of the file <see cref="DownloadAsync"/> fetches; null for a local file.</summary>
    internal static async Task<DownloadPlan?> PlanAsync(
        TranslatorModelInfo info, TranslatorOptions options, CancellationToken cancellationToken)
    {
        if (LocalFile(info) is not null)
            return null;

        using var downloader = new GgufDownloader(OnnxTranslatorModel.CacheDirectory(options), options.DisableAutoDownload);
        return await downloader.PlanAsync(info.Id, Quantization(options), cancellationToken).ConfigureAwait(false);
    }

    // A repository id never ends in .gguf; an id that does is a path.
    private static string? LocalFile(TranslatorModelInfo info)
    {
        if (!info.Id.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
            return null;
        return File.Exists(info.Id)
            ? info.Id
            : throw new ModelNotFoundException($"Translation model file not found: '{info.Id}'.", info.Id);
    }

    private static string Quantization(TranslatorOptions options) =>
        string.IsNullOrWhiteSpace(options.QuantizationHint) ? DefaultQuantization : options.QuantizationHint;

    /// <inheritdoc />
    public string ModelId => _info.Id;

    /// <inheritdoc />
    public bool IsGpuActive => _lease is { } lease && lease.Current.Backend != LlamaServerBackend.Cpu;

    /// <inheritdoc />
    public IReadOnlyList<string> ActiveProviders => IsGpuActive
        ? [$"llama-server-{_lease!.Current.Backend}", "CPU"]
        : ["llama-server-CPU"];

    /// <inheritdoc />
    public ExecutionProvider RequestedProvider => _options.Provider;

    /// <inheritdoc />
    public long? EstimatedMemoryBytes => _info.SizeBytes > 0 ? _info.SizeBytes * 2 : null;

    /// <inheritdoc />
    public string SourceLanguage => _info.SourceLanguage;

    /// <inheritdoc />
    public string TargetLanguage => _info.TargetLanguage;

    /// <inheritdoc />
    public TranslatorModelInfo? GetModelInfo() => _info;

    /// <inheritdoc />
    public async Task WarmupAsync(CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        await CompleteAsync("Hello.", maxTokens: 1, cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public async Task<TranslationResult> TranslateAsync(string text, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(text);

        var sw = Stopwatch.StartNew();
        var choice = await CompleteAsync(text, _options.MaxLength, cancellationToken).ConfigureAwait(false);
        return new TranslationResult
        {
            SourceText = text,
            TranslatedText = choice.Message?.Content?.Trim() ?? "",
            SourceLanguage = SourceLanguage,
            TargetLanguage = TargetLanguage,
            IsTruncated = choice.FinishReason == "length",
            InferenceTimeMs = sw.Elapsed.TotalMilliseconds
        };
    }

    /// <inheritdoc />
    public async Task<IReadOnlyList<TranslationResult>> TranslateBatchAsync(
        IEnumerable<string> texts, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(texts);

        var results = new List<TranslationResult>();
        foreach (var text in texts)
            results.Add(await TranslateAsync(text, cancellationToken).ConfigureAwait(false));
        return results;
    }

    private async Task<ChatCompletionFullChoice> CompleteAsync(string text, int maxTokens, CancellationToken cancellationToken)
    {
        var client = await _client(cancellationToken).ConfigureAwait(false);
        var response = await client.GenerateChatWithToolsAsync(
            [ChatCompletionMessage.User(IndexTranslate.Prompt(text, SourceLanguage, TargetLanguage))],
            RequestOptions(maxTokens),
            cancellationToken).ConfigureAwait(false);
        return response.Choices?.FirstOrDefault()
               ?? throw new InvalidOperationException("llama-server answered the translation request with no choice.");
    }

    /// <summary>Greedy, with no penalty that would change a word the text repeats, and without a reasoning block.</summary>
    internal static ChatCompletionOptions RequestOptions(int maxTokens) => new()
    {
        MaxTokens = maxTokens,
        Temperature = 0,
        TopP = 1,
        TopK = 0,
        MinP = 0,
        RepeatPenalty = 1,
        EnableThinking = false
    };

    /// <inheritdoc />
    public async ValueTask DisposeAsync()
    {
        if (_disposed)
            return;

        _disposed = true;
        if (_lease is not null)
            await _lease.DisposeAsync().ConfigureAwait(false);
    }

    private sealed class GgufDownloader(string cacheDirectory, bool localFilesOnly)
        : SingleFileGgufDownloader(cacheDirectory, legacyTreeName: null, localFilesOnly, handler: null);
}
