using System.Diagnostics;
using LMSupply.Core.Download;
using LMSupply.Decider.Internal;
using LMSupply.Llama.Gguf;
using LMSupply.Llama.Server;

namespace LMSupply.Decider;

/// <summary>
/// Main entry point for loading a model that answers typed decisions.
/// </summary>
/// <remarks>
/// Any GGUF model llama-server can run is a decider. A native decision model (one llama-server reports with the
/// <c>decisions</c> output modality) answers through the server's decision endpoint; an instruct model answers through
/// one-token chat completions whose answer-label probabilities are read and renormalized
/// (<see cref="IDeciderModel.Path"/> says which).
/// </remarks>
public static class LocalDecider
{
    /// <summary>
    /// The quantization a GGUF repository is loaded at when it offers several and the caller names none.
    /// </summary>
    internal const string DefaultGgufQuantization = "Q4_K_M";

    /// <summary>
    /// Loads a decider.
    /// </summary>
    /// <param name="modelIdOrPath">
    /// A local <c>.gguf</c> file, or a HuggingFace repository holding GGUF files (<c>org/repo</c>, optionally prefixed
    /// <c>gguf:</c>). From a repository the file at <see cref="LMSupplyOptionsBase.QuantizationHint"/> is loaded
    /// (<c>Q4_K_M</c> when not set), or the largest that fits when there is none.
    /// </param>
    /// <param name="options">Optional configuration.</param>
    /// <param name="progress">Optional progress reporting for downloads and the server start.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>A loaded decider.</returns>
    /// <exception cref="ModelNotFoundException">The model is neither a local file nor a repository, or (downloads disabled) is not cached.</exception>
    public static async Task<IDeciderModel> LoadAsync(
        string modelIdOrPath,
        DeciderOptions? options = null,
        IProgress<DownloadProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        progress = LoadProgress.Begin(progress);
        ArgumentException.ThrowIfNullOrWhiteSpace(modelIdOrPath);
        options = options?.Clone() ?? new DeciderOptions();
        options.Validate();
        ExecutionProviderSupport.ThrowIfUnsupported(options.Provider);

        var (modelId, modelPath) = await ResolveModelFileAsync(modelIdOrPath, options, progress, cancellationToken)
            .ConfigureAwait(false);

        var metadata = await ReadMetadataAsync(modelPath, cancellationToken).ConfigureAwait(false);
        var lease = await LeaseServerAsync(modelPath, metadata, options, progress, cancellationToken).ConfigureAwait(false);
        try
        {
            return await LlamaServerDeciderModel.CreateAsync(
                modelId,
                async ct => (await lease.GetAsync(ct).ConfigureAwait(false)).Client,
                lease,
                options.Temperature,
                cancellationToken).ConfigureAwait(false);
        }
        catch
        {
            await lease.DisposeAsync().ConfigureAwait(false);
            throw;
        }
    }

    /// <summary>
    /// The minimum-build key for a model with <paramref name="decisionType"/> and <paramref name="architecture"/> (both from its
    /// GGUF metadata): native decision models need the build that serves <c>/v1/systemone</c>, and some types a later one.
    /// Null for other models.
    /// </summary>
    internal static string? VersionRequirementKey(string? decisionType, string? architecture) => decisionType switch
    {
        null or "" => null,
        _ when string.Equals(architecture, "clef2", StringComparison.OrdinalIgnoreCase) => "decisions-clef2",
        _ when string.Equals(decisionType, "nvidia-nemotron-decision", StringComparison.OrdinalIgnoreCase) => "decisions-nemotron",
        _ when string.Equals(decisionType, "clef", StringComparison.OrdinalIgnoreCase) => "decisions-clef",
        _ => "decisions",
    };

    /// <summary>The context size a load asks for: the caller's, else the default, capped at the model's own.</summary>
    internal static int ResolveContextSize(int? requested, int? modelContext)
    {
        if (requested is { } r)
            return r;
        return modelContext is > 0 and < DeciderOptions.DefaultContextSize ? modelContext.Value : DeciderOptions.DefaultContextSize;
    }

    private static async Task<RestartingLease<ServerLease>> LeaseServerAsync(
        string modelPath,
        GgufMetadata? metadata,
        DeciderOptions options,
        IProgress<DownloadProgress>? progress,
        CancellationToken cancellationToken)
    {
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
            cancellationToken).ConfigureAwait(false);

        var native = metadata?.DecisionType is not null;
        installation = await EnsureServesAsync(
            metadata, installation, updateService, preferredBackend, options.DisableAutoDownload, progress, cancellationToken).ConfigureAwait(false);
        var serverPath = installation.ServerPath;
        var backend = installation.Backend;

        var contextSize = ResolveContextSize(options.ContextSize, metadata?.ContextLength);
        var serverConfig = new LlamaServerConfig
        {
            ModelPath = modelPath,
            Port = 0, // Auto-assign
            ContextSize = contextSize,
            GpuLayers = backend == LlamaServerBackend.Cpu ? 0 : -1,
            // Native decision models evaluate a whole question prompt in one physical batch, so the batch is the
            // context; generation keeps the default batches.
            BatchSize = native ? contextSize : 512,
            UBatchSize = native ? contextSize : null,
            // One slot: the emulated path sends a call's questions one after another, and they share the state's
            // prompt prefix only within a slot. The native path depends on it too: llama-server builds before b12023
            // answer a /v1/systemone request whose questions share their instructions and first option with HTTP 500
            // ("must fit in one batch") when the server has more than one slot (ggml-org/llama.cpp#30482, fixed by
            // #30710). With one slot that request is fine on every build, so the "decisions" build floors stay as
            // they are; raising this value means raising them to b12023 first.
            Parallel = 1,
            Mode = ServerMode.Generation,
            ServerVersion = installation.Version,
            ShutdownTimeout = TimeSpan.FromSeconds(10)
        };

        var serverLease = await GpuMemoryFallback.LeaseAsync(
            serverPath,
            serverConfig,
            backend,
            options.Provider,
            progress,
            cancellationToken).ConfigureAwait(false);

        return RestartingServerLease.Create(
            serverLease,
            ct => GpuMemoryFallback.LeaseAsync(serverPath, serverConfig, backend, options.Provider, null, ct),
            $"LocalDecider '{Path.GetFileName(modelPath)}'");
    }

    // The file's GGUF metadata, or null when it cannot be read; the load then goes on without it
    private static async Task<GgufMetadata?> ReadMetadataAsync(string modelPath, CancellationToken cancellationToken)
    {
        try
        {
            return await GgufMetadataReader.ReadAsync(modelPath, false, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is not OperationCanceledException || !cancellationToken.IsCancellationRequested)
        {
            Trace.TraceInformation($"[LocalDecider] GGUF metadata reading failed: {ex.Message}");
            return null;
        }
    }

    /// <summary>The metadata of the GGUF file a load picks, read from the cache (or the local file) only.</summary>
    /// <exception cref="ModelNotFoundException">The file is not cached.</exception>
    internal static async Task<GgufMetadata?> ReadCachedMetadataAsync(string modelIdOrPath, DeciderOptions options, CancellationToken cancellationToken)
    {
        options = options.Clone();
        options.DisableAutoDownload = true;
        var (_, path) = await ResolveModelFileAsync(modelIdOrPath, options, progress: null, cancellationToken).ConfigureAwait(false);
        return await ReadMetadataAsync(path, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Whether llama-server <paramref name="serverVersion"/> is new enough for the model with <paramref name="metadata"/>.</summary>
    internal static bool Serves(string? serverVersion, GgufMetadata? metadata) =>
        VersionRequirementKey(metadata?.DecisionType, metadata?.Architecture) is not { } requirement
        || LlamaServerVersionRequirements.MeetsMinimum(serverVersion, requirement);

    /// <summary>
    /// The server to run the model with <paramref name="metadata"/> on: <paramref name="installation"/> when it is new enough,
    /// otherwise the result of updating it once (a pinned version is never exceeded; with <paramref name="localFilesOnly"/>
    /// nothing is updated).
    /// </summary>
    /// <exception cref="InferenceBackendVersionException">The server is still older than the model needs.</exception>
    internal static async Task<LlamaServerInstallation> EnsureServesAsync(
        GgufMetadata? metadata,
        LlamaServerInstallation installation,
        LlamaServerUpdateService updateService,
        LlamaServerBackend preferredBackend,
        bool localFilesOnly,
        IProgress<DownloadProgress>? progress,
        CancellationToken cancellationToken)
    {
        if (VersionRequirementKey(metadata?.DecisionType, metadata?.Architecture) is not { } requirement)
            return installation;

        if (!localFilesOnly && !LlamaServerVersionRequirements.MeetsMinimum(installation.Version, requirement))
        {
            var retry = await updateService.CheckAndApplyUpdateAsync(preferredBackend, progress, cancellationToken).ConfigureAwait(false);
            installation = new LlamaServerInstallation(retry.ServerPath, retry.Backend, retry.NewVersion ?? retry.PreviousVersion);
        }

        LlamaServerVersionRequirements.Validate(installation.Version, requirement);
        return installation;
    }

    private static async Task<(string ModelId, string ModelPath)> ResolveModelFileAsync(
        string modelIdOrPath,
        DeciderOptions options,
        IProgress<DownloadProgress>? progress,
        CancellationToken cancellationToken)
    {
        var (localFile, repoId) = ResolveTarget(modelIdOrPath);
        if (localFile is not null)
        {
            progress?.Report(DownloadProgress.FileInPlace(Path.GetFileName(localFile), localFile));
            return (Path.GetFileNameWithoutExtension(localFile), localFile);
        }

        using var downloader = new GgufDownloader(CacheDirectory(options), localFilesOnly: options.DisableAutoDownload);
        var path = await downloader.DownloadAsync(repoId!, Quantization(options), progress, cancellationToken).ConfigureAwait(false);
        return (repoId!.Split('/').Last(), path);
    }

    /// <summary>
    /// Bytes <see cref="LoadAsync"/> would download for the same id and options into an empty cache: the GGUF file it picks
    /// from the repository (at <see cref="LMSupplyOptionsBase.QuantizationHint"/>, Q4_K_M by default), at the length the
    /// repository lists. 0 for a local file.
    /// </summary>
    /// <remarks>
    /// Reads the repository listing; downloads and loads nothing. The llama-server build a first load also provisions is not
    /// counted — <see cref="DeciderArtifacts"/> counts it.
    /// </remarks>
    /// <exception cref="ModelNotFoundException">The model is neither a local file nor a repository, or (downloads disabled) is not cached.</exception>
    public static async Task<long> GetDownloadSizeBytesAsync(
        string modelIdOrPath, DeciderOptions? options = null, CancellationToken cancellationToken = default)
        => (await PlanAsync(modelIdOrPath, options, cancellationToken).ConfigureAwait(false))?.Plan.TotalBytes ?? 0;

    /// <summary>
    /// Bytes a load with the same id and options would still download now: the file of <see cref="GetDownloadSizeBytesAsync"/>
    /// when the cache does not hold it at the length the repository lists; 0 when cached or a local file. A partly downloaded
    /// file counts in full. The llama-server build is not counted.
    /// </summary>
    public static async Task<long> GetRemainingDownloadBytesAsync(
        string modelIdOrPath, DeciderOptions? options = null, CancellationToken cancellationToken = default)
        => await PlanAsync(modelIdOrPath, options, cancellationToken).ConfigureAwait(false) is { } planned
            ? planned.Plan.GetRemainingBytes(planned.CacheDirectory)
            : 0;

    /// <summary>
    /// Whether a load with the same id and options would open a cached file only: the GGUF file it picks is in the cache at
    /// the length the repository lists, or the model is a local file. Makes no network request; never errs toward
    /// <see langword="true"/>. The llama-server build is not checked — <see cref="DeciderArtifacts"/> checks it.
    /// </summary>
    /// <exception cref="UnknownModelException">The name stands for no model, so there is nothing to download.</exception>
    public static async Task<bool> IsModelDownloadedAsync(
        string modelIdOrPath, DeciderOptions? options = null, CancellationToken cancellationToken = default)
    {
        options = options?.Clone() ?? new DeciderOptions();
        // Plan from the cached listing only: the check must not reach the network.
        options.DisableAutoDownload = true;
        try
        {
            return await PlanAsync(modelIdOrPath, options, cancellationToken).ConfigureAwait(false) is not { } planned
                   || planned.Plan.GetRemainingBytes(planned.CacheDirectory) == 0;
        }
        catch (Exception ex) when (ex is (ModelNotFoundException and not UnknownModelException) or ModelDownloadException)
        {
            return false;
        }
    }

    /// <summary>
    /// Downloads the GGUF file a load with the same id and options opens, without loading anything, so a load with downloads
    /// disabled opens a cached file only. A cached file is not fetched again; a local file downloads nothing. The load
    /// downloads through the same path. The llama-server build is not fetched — <see cref="DeciderArtifacts"/> fetches it.
    /// </summary>
    /// <exception cref="ModelNotFoundException">The model is neither a local file nor a repository, or (downloads disabled) is not cached.</exception>
    public static async Task DownloadModelAsync(
        string modelIdOrPath, DeciderOptions? options = null, IProgress<DownloadProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelIdOrPath);
        options = options?.Clone() ?? new DeciderOptions();
        await ResolveModelFileAsync(modelIdOrPath, options, progress, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Deletes what LMSupply downloaded of the model's repository from the cache — every quantization of it, and nothing
    /// another tool put in the shared cache — so the next load downloads it again. A local file is kept.
    /// </summary>
    /// <returns>Whether anything was deleted.</returns>
    /// <exception cref="IOException">A file is open, for example by a running llama-server (Windows).</exception>
    public static bool DeleteModel(string modelIdOrPath, DeciderOptions? options = null)
    {
        var (localFile, repoId) = ResolveTarget(modelIdOrPath);
        return localFile is null && CacheManager.DeleteModel(CacheDirectory(options ?? new DeciderOptions()), repoId!);
    }

    // The plan of the file a load picks, with the cache it goes to; null for a local file
    private static async Task<(DownloadPlan Plan, string CacheDirectory)?> PlanAsync(
        string modelIdOrPath, DeciderOptions? options, CancellationToken cancellationToken)
    {
        options = options?.Clone() ?? new DeciderOptions();
        var (localFile, repoId) = ResolveTarget(modelIdOrPath);
        if (localFile is not null)
            return null;

        var cacheDir = CacheDirectory(options);
        using var downloader = new GgufDownloader(cacheDir, localFilesOnly: options.DisableAutoDownload);
        return (await downloader.PlanAsync(repoId!, Quantization(options), cancellationToken).ConfigureAwait(false), cacheDir);
    }

    // A local .gguf file, or the repository a load downloads from
    private static (string? LocalFile, string? RepoId) ResolveTarget(string modelIdOrPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelIdOrPath);
        var target = modelIdOrPath.StartsWith("gguf:", StringComparison.OrdinalIgnoreCase) ? modelIdOrPath[5..] : modelIdOrPath;

        if (File.Exists(target))
            return (target, null);

        if (!target.Contains('/') || target.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
        {
            throw NoSuchModel(
                $"Decider model not found: '{modelIdOrPath}'. Provide a local path to a .gguf file or a HuggingFace " +
                "repository holding GGUF files (e.g. 'org/model-GGUF').",
                modelIdOrPath);
        }

        return (null, target);
    }

    private static string Quantization(DeciderOptions options) =>
        string.IsNullOrWhiteSpace(options.QuantizationHint) ? DefaultGgufQuantization : options.QuantizationHint;

    private static string CacheDirectory(DeciderOptions options) =>
        options.CacheDirectory ?? CacheManager.GetDefaultCacheDirectory();

    // A missing local file is a file that is not there; any other name without a repository stands for no model.
    private static ModelNotFoundException NoSuchModel(string message, string modelIdOrPath) =>
        modelIdOrPath.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)
            ? new ModelNotFoundException(message, modelIdOrPath)
            : new UnknownModelException(message, modelIdOrPath);
}
