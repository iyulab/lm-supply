using System.Diagnostics;
using LMSupply;
using LMSupply.Core.Download;
using LMSupply.Hardware;
using LMSupply.Download;
using LMSupply.Exceptions;
using LMSupply.Generator.Internal.Llama;

namespace LMSupply.Generator.Gguf;

/// <summary>
/// Downloads GGUF model files from HuggingFace with automatic quantization selection.
/// </summary>
public sealed class GgufModelDownloader : IDisposable
{
    private readonly HttpClient _httpClient;
    private readonly ModelDiscoveryService _discoveryService;
    private readonly string _cacheDirectory;
    private readonly bool _localFilesOnly;
    private bool _disposed;

    // The revision GGUF files are read at; a loader names no other.
    private const string Revision = "main";

    /// <summary>
    /// Default quantization preference order (best balance of quality vs size first).
    /// </summary>
    private static readonly string[] DefaultQuantizationPriority =
    [
        "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q5_K_S",
        "Q6_K", "Q8_0", "Q3_K_M", "Q3_K_L", "Q2_K",
        "IQ4_XS", "IQ4_NL"
    ];

    public GgufModelDownloader() : this(null)
    {
    }

    /// <param name="cacheDirectory">Where downloaded GGUF files are kept. Null uses the default.</param>
    /// <param name="hfToken">
    /// HuggingFace access token. Null falls back to the <c>HF_TOKEN</c> environment variable, the
    /// same source the ONNX download path reads.
    /// </param>
    /// <remarks>
    /// Until 2026-08-06 this path sent no credentials at all, while the sibling ONNX path
    /// (<c>ModelDiscoveryService</c>, <c>ModelMetadataService</c>) authenticated with the very same
    /// <c>HF_TOKEN</c> — and the error text there tells the caller to set it. Following that advice
    /// did nothing for GGUF downloads, which are the large ones: unauthenticated requests share a
    /// per-IP rate limit, so a cold pull on a shared CI runner gets 429, and a failed download never
    /// creates the cache directory, so nothing is cached and the next run starts in the same place.
    ///
    /// Deliberately NOT copied from the sibling: its 30-second timeout and automatic decompression.
    /// Those are tuned for small JSON responses; this client streams multi-gigabyte files.
    /// </remarks>
    /// <param name="localFilesOnly">
    /// True: serve from the cache only — no repository listing, no download; a file that is not cached fails
    /// with <see cref="ModelNotFoundException"/>. <c>GeneratorOptions.DisableAutoDownload</c> maps here.
    /// </param>
    public GgufModelDownloader(string? cacheDirectory, string? hfToken = null, bool localFilesOnly = false)
        : this(cacheDirectory, hfToken, localFilesOnly, handler: null)
    {
    }

    /// <summary>Test seam: the same downloader over a caller-supplied transport, listing included.</summary>
    internal GgufModelDownloader(string? cacheDirectory, string? hfToken, bool localFilesOnly, HttpMessageHandler? handler)
    {
        _cacheDirectory = cacheDirectory ?? CacheManager.GetDefaultCacheDirectory();
        _localFilesOnly = localFilesOnly;
        _httpClient = handler is null
            ? new HttpClient { Timeout = TimeSpan.FromMinutes(30) }
            : new HttpClient(handler) { Timeout = TimeSpan.FromMinutes(30) };
        _httpClient.DefaultRequestHeaders.Add("User-Agent", "LMSupply/1.0");

        var token = hfToken ?? Environment.GetEnvironmentVariable("HF_TOKEN");
        if (!string.IsNullOrEmpty(token))
        {
            _httpClient.DefaultRequestHeaders.Authorization =
                new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", token);
        }

        _discoveryService = handler is null
            ? new ModelDiscoveryService(_cacheDirectory, hfToken)
            : new ModelDiscoveryService(_cacheDirectory, hfToken, handler);
    }

    /// <summary>
    /// The Authorization scheme this downloader will send, or null when it sends none.
    /// Exists so a test can observe that credentials are actually attached — the defect this
    /// replaces was invisible from the outside: requests simply went out unauthenticated and
    /// succeeded until a rate limit was reached.
    /// </summary>
    internal string? AuthorizationScheme => _httpClient.DefaultRequestHeaders.Authorization?.Scheme;

    /// <summary>
    /// Downloads a GGUF model file from HuggingFace.
    /// </summary>
    /// <param name="repoId">HuggingFace repository ID (e.g., "bartowski/Llama-3.2-3B-Instruct-GGUF").</param>
    /// <param name="filename">Specific file to download. If null, auto-selects based on quantization.</param>
    /// <param name="preferredQuantization">Preferred quantization (e.g., "Q4_K_M"). If null, uses default priority.</param>
    /// <param name="progress">Optional progress reporter.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>Path to the downloaded GGUF file.</returns>
    public async Task<string> DownloadAsync(
        string repoId,
        string? filename = null,
        string? preferredQuantization = null,
        IProgress<DownloadProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(repoId);

        filename = await ResolveFileAsync(repoId, filename, preferredQuantization, cancellationToken);

        // Check cache: a cached file counts only at the length the repository lists (when the listing is
        // available); one of another length is not this file and is fetched again.
        // A copy in a snapshot another tool owns is read, never deleted; when it is not usable, the copy in
        // snapshots/main (where earlier versions wrote) is checked as before.
        var cachedPath = GetCachedPath(repoId, filename);
        var legacyPath = GetLegacyDownloadPath(repoId, filename);
        var foreign = CacheManager.IsForeignSnapshot(_cacheDirectory, repoId, Revision, Path.GetDirectoryName(cachedPath)!);
        var otherThanLegacy = !string.Equals(cachedPath, legacyPath, StringComparison.OrdinalIgnoreCase);
        var listed = _localFilesOnly ? null : await TryGetListedFileAsync(repoId, filename, cancellationToken);
        var expectedSize = listed?.Size;
        var usablePath =
            ResumableFileDownload.IsUsableCachedFile(cachedPath, expectedSize, readOnly: _localFilesOnly || foreign) ? cachedPath
            : otherThanLegacy && ResumableFileDownload.IsUsableCachedFile(legacyPath, expectedSize, readOnly: _localFilesOnly) ? legacyPath
            : null;
        if (usablePath is not null)
        {
            // A cache hit, not a transfer: Downloading is reserved for moving bytes (DownloadProgress.Phase).
            progress?.Report(DownloadProgress.FileInPlace(filename, usablePath));
            return usablePath;
        }

        if (_localFilesOnly)
            throw NotCached(repoId, filename);

        // Download the file
        progress?.Report(new DownloadProgress
        {
            FileName = filename,
            BytesDownloaded = 0,
            TotalBytes = 0
        });

        var downloaded = await DownloadFileAsync(repoId, filename, expectedSize, listed?.BlobId, progress, cancellationToken);
        progress?.Report(DownloadProgress.FileInPlace(filename, downloaded));
        return downloaded;
    }

    // The file DownloadAsync fetches — the named one, else the best fit (offline, only a cached file can be chosen).
    // Shared with PlanAsync so that the plan and the download cannot disagree.
    private async Task<string> ResolveFileAsync(
        string repoId, string? filename, string? preferredQuantization, CancellationToken cancellationToken)
    {
        if (!string.IsNullOrEmpty(filename))
            return filename;

        return _localFilesOnly
            ? TrySelectFromLocalCache(repoId, preferredQuantization)
                ?? throw NotCached(repoId, preferredQuantization is null ? "*.gguf" : $"*{preferredQuantization}*.gguf")
            : await SelectBestGgufFileAsync(repoId, preferredQuantization, cancellationToken);
    }

    /// <summary>
    /// The files <see cref="DownloadAsync"/> would fetch for a raw repository (no file named), with their listed
    /// lengths — the same pick, so the plan and the download cannot disagree. Downloads nothing.
    /// </summary>
    /// <exception cref="ModelNotFoundException">No GGUF in the repository, or (local files only) nothing listed or cached.</exception>
    /// <exception cref="ModelDownloadException">The listing gives no length for the picked file.</exception>
    /// <exception cref="ModelTooLargeException">No file of the repository fits this machine's memory.</exception>
    internal async Task<DownloadPlan> PlanAsync(string repoId, CancellationToken cancellationToken = default)
        => await PlanFilesAsync(repoId, [await ResolveFileAsync(repoId, null, null, cancellationToken)], cancellationToken);

    /// <summary>The plan of one named file of a repository.</summary>
    internal Task<DownloadPlan> PlanFileAsync(string repoId, string fileName, CancellationToken cancellationToken)
        => PlanFilesAsync(repoId, [fileName], cancellationToken);

    /// <summary>
    /// The files <see cref="DownloadFromRegistryAsync"/> would fetch for this registry model on this host (every shard
    /// of a split model, otherwise the quantization the memory budget picks), with their listed lengths. Downloads nothing.
    /// </summary>
    /// <exception cref="ModelNotFoundException">(Local files only) the repository was never listed into this cache.</exception>
    /// <exception cref="ModelDownloadException">The listing gives no length for a picked file.</exception>
    internal async Task<DownloadPlan> PlanFromRegistryAsync(
        GgufModelInfo modelInfo,
        ExecutionProvider provider = ExecutionProvider.Auto,
        int? contextLength = null,
        CancellationToken cancellationToken = default)
        => await PlanFilesAsync(
            modelInfo.RepoId,
            await ResolveRegistryFilesAsync(modelInfo, provider, preferredQuantization: null, contextLength, cancellationToken),
            cancellationToken);

    /// <summary>
    /// Downloads the image projector of a repository: <paramref name="fileName"/>, else the one
    /// <see cref="Internal.ImageInput.ChooseProjector"/> picks — among the cached ones when any is cached, as for the model.
    /// </summary>
    /// <exception cref="ModelNotFoundException">The repository has none, or (local files only) none is cached.</exception>
    internal async Task<string> DownloadProjectorAsync(
        string repoId, string? fileName, IProgress<DownloadProgress>? progress, CancellationToken cancellationToken)
        => await DownloadAsync(repoId, await ResolveProjectorAsync(repoId, fileName, cancellationToken), preferredQuantization: null, progress, cancellationToken);

    /// <summary><paramref name="plan"/> with the projector <see cref="DownloadProjectorAsync"/> would fetch; the model's files come first.</summary>
    internal async Task<DownloadPlan> PlanWithProjectorAsync(DownloadPlan plan, string? fileName, CancellationToken cancellationToken)
    {
        var projector = await ResolveProjectorAsync(plan.RepoId, fileName, cancellationToken);
        var projectorPlan = await PlanFilesAsync(plan.RepoId, [projector], cancellationToken);
        return new DownloadPlan { RepoId = plan.RepoId, Revision = plan.Revision, Files = [.. plan.Files, .. projectorPlan.Files] };
    }

    /// <summary>Whether the projector a load would use is cached.</summary>
    internal bool IsProjectorCached(string repoId, string? fileName)
        => (fileName ?? CachedProjector(repoId)) is { } name && IsCachedFile(repoId, name);

    private string? CachedProjector(string repoId) => Internal.ImageInput.ChooseProjector(
        EnumerateCachedGgufFiles(repoId).Select(p => (Path.GetFileName(p), CacheManager.GetContentLength(p))));

    private async Task<string> ResolveProjectorAsync(string repoId, string? fileName, CancellationToken cancellationToken)
    {
        if (!string.IsNullOrEmpty(fileName))
            return fileName;

        if (CachedProjector(repoId) is { } cached)
            return cached;

        if (_localFilesOnly)
            throw NotCached(repoId, "mmproj-*.gguf");

        var files = await ListRepositoryFilesAsync(repoId, cancellationToken);
        return Internal.ImageInput.ChooseProjector(files.Where(f => f.IsFile).Select(f => (Path.GetFileName(f.Path), f.Size)))
            ?? throw new NoLoadableFilesException(
                $"Repository '{repoId}' has no image projector (mmproj-*.gguf), so the model cannot be loaded for image input.", repoId);
    }

    private async Task<DownloadPlan> PlanFilesAsync(
        string repoId, IReadOnlyList<string> files, CancellationToken cancellationToken)
    {
        // Offline, the listing comes from the cache only, as the download's choice does — and a file the cache holds
        // needs no listing: its length on disk is the plan, as for the single-file loaders.
        var cachedListing = _localFilesOnly ? _discoveryService.TryReadCachedListing(repoId) : null;
        var listing = _localFilesOnly ? cachedListing : await ListRepositoryFilesAsync(repoId, cancellationToken);
        var listed = (listing ?? []).Where(f => f.IsFile).ToList();

        return new DownloadPlan
        {
            RepoId = repoId,
            Revision = "main",
            Files = [.. files.Select(f => new PlannedFile(f, SizeOf(f)))]
        };

        // By repository path, else by file name — the match TryGetListedSizeAsync makes for the download.
        long SizeOf(string file)
        {
            var match = listed.FirstOrDefault(f => string.Equals(f.Path, file, StringComparison.Ordinal))
                        ?? listed.FirstOrDefault(f => string.Equals(Path.GetFileName(f.Path), file, StringComparison.Ordinal));
            if (match is { Size: > 0 })
                return match.Size;

            if (_localFilesOnly)
            {
                var cachedPath = GetCachedPath(repoId, file);
                if (ResumableFileDownload.IsUsableCachedFile(cachedPath, expectedSize: null, readOnly: true))
                    return CacheManager.GetContentLength(cachedPath);

                if (cachedListing is null)
                    throw new ModelNotFoundException(
                        $"Model '{repoId}' has no repository listing in the local cache, '{file}' is not cached, and downloads are disabled.", repoId);
            }

            throw new ModelDownloadException(
                $"The listing of '{repoId}' gives no length for '{file}', so the download size is unknown.", repoId);
        }
    }

    /// <summary>
    /// The length the repository lists for <paramref name="filename"/> and its hub-cache blob id, each null when
    /// the listing cannot be fetched or does not carry it. The listing is cached by the discovery service.
    /// </summary>
    private async Task<(long? Size, string? BlobId)?> TryGetListedFileAsync(string repoId, string filename, CancellationToken cancellationToken)
    {
        try
        {
            var files = await ListRepositoryFilesAsync(repoId, cancellationToken);
            var match = files.FirstOrDefault(f => f.IsFile && string.Equals(Path.GetFileName(f.Path), filename, StringComparison.Ordinal));
            if (match is null)
                return null;

            return (match.Size > 0 ? match.Size : null, HubCache.BlobIdsOf(files).GetValueOrDefault(match.Path));
        }
        catch (Exception ex) when (ex is HttpRequestException or ModelNotFoundException or IOException or InvalidOperationException or UnauthorizedAccessException)
        {
            Trace.TraceWarning($"[GgufModelDownloader] Could not list '{repoId}' ({ex.GetType().Name}: {ex.Message}); the file length is unknown for this download.");
            return null;
        }
    }

    /// <summary>
    /// Downloads a model using registry information.
    /// </summary>
    public async Task<string> DownloadFromRegistryAsync(
        GgufModelInfo modelInfo,
        ExecutionProvider provider = ExecutionProvider.Auto,
        string? preferredQuantization = null,
        IProgress<DownloadProgress>? progress = null,
        int? contextLength = null,
        CancellationToken cancellationToken = default)
    {
        var files = await ResolveRegistryFilesAsync(modelInfo, provider, preferredQuantization, contextLength, cancellationToken);

        // Split GGUF models (multiple shards) — downscaling not applicable to shards.
        if (modelInfo.ShardCount is > 1)
            return await DownloadSplitModelAsync(modelInfo.RepoId, files, progress, cancellationToken);

        return await DownloadAsync(modelInfo.RepoId, files[0], preferredQuantization, progress, cancellationToken);
    }

    // The files DownloadFromRegistryAsync fetches: every shard of a split model, otherwise the one file.
    // Shared with PlanFromRegistryAsync so that the plan and the download cannot disagree.
    private async Task<IReadOnlyList<string>> ResolveRegistryFilesAsync(
        GgufModelInfo modelInfo,
        ExecutionProvider provider,
        string? preferredQuantization,
        int? contextLength,
        CancellationToken cancellationToken)
    {
        // Use registry default file unless a different quantization is explicitly preferred.
        var filename = modelInfo.DefaultFile;

        if (!string.IsNullOrEmpty(preferredQuantization) &&
            !modelInfo.DefaultFile.Contains(preferredQuantization, StringComparison.OrdinalIgnoreCase))
        {
            // Explicit quantization request: try to find that file — in the cache only when offline.
            var alternateFile = _localFilesOnly
                ? TrySelectFromLocalCache(modelInfo.RepoId, preferredQuantization)
                : await TryFindQuantizedFileAsync(modelInfo.RepoId, preferredQuantization, cancellationToken);

            if (alternateFile != null)
            {
                filename = alternateFile;
            }
        }
        else if (string.IsNullOrEmpty(preferredQuantization) && modelInfo.ShardCount is not > 1)
        {
            // Auto path (no explicit quant, single-file model): pick a quantization that fits the
            // backend-consistent memory budget — keep the registry default when it fits, otherwise
            // downscale to a smaller quant so low-spec/integrated-GPU hosts load instead of OOMing.
            filename = await SelectRegistryFileAsync(modelInfo, provider, contextLength, cancellationToken);
        }

        return modelInfo.ShardCount is > 1
            ? GenerateShardFilenames(filename, modelInfo.ShardCount.Value)
            : [filename];
    }

    /// <summary>
    /// Auto-selects the GGUF quantization file for a registry model under a backend-consistent memory
    /// budget. Cache-first (offline-friendly); on repo-listing failure degrades to the registry default.
    /// </summary>
    private async Task<string> SelectRegistryFileAsync(
        GgufModelInfo modelInfo,
        ExecutionProvider provider,
        int? contextLength,
        CancellationToken cancellationToken)
    {
        var budget = SelectionBudgetFor(provider, contextLength, out var vramOnly);

        // Offline-first, but budget-aware: reuse a cached quant only where the load would have chosen it.
        var cachedGroups = ListCachedGroups(modelInfo.RepoId);
        var planned = PlanFromCachedGroups(modelInfo, cachedGroups, budget, vramOnly);
        if (planned is not null)
            return planned;

        // Offline: never list. A cached quant stands in only when the default would not fit this host
        // either; a default that fits but is not cached is refused (DownloadAsync throws NotCached)
        // rather than silently replaced by another alias's file.
        if (_localFilesOnly)
        {
            return cachedGroups.Count > 0 && !DefaultFitsByEstimate(modelInfo, budget, vramOnly)
                ? DecideRegistryFile(modelInfo, cachedGroups, budget, vramOnly).FileName
                : modelInfo.DefaultFile;
        }

        IReadOnlyList<GgufFileGroup> groups;
        try
        {
            groups = await ListGgufGroupsAsync(modelInfo.RepoId, cancellationToken);
        }
        catch (Exception ex) when (ex is not OperationCanceledException || !cancellationToken.IsCancellationRequested)
        {
            Trace.TraceWarning(
                $"[GgufModelDownloader] Repo listing failed for {modelInfo.RepoId} ({ex.Message}); " +
                $"using registry default '{modelInfo.DefaultFile}'.");
            return modelInfo.DefaultFile;
        }

        var decision = DecideRegistryFile(modelInfo, groups, budget, vramOnly);
        if (CachedWithinEstimate(cachedGroups, groups, decision) is { } cached)
        {
            Trace.TraceInformation(
                $"[GgufModelDownloader] Reusing cached '{cached}' for '{modelInfo.AliasName}' instead of downloading " +
                $"'{decision.FileName}': the sizes are within the fit estimate's resolution.");
            return cached;
        }

        switch (decision.Reason)
        {
            case RegistryFileReason.FallbackSmallest:
                Trace.TraceWarning(
                    $"[GgufModelDownloader] No quantization of '{modelInfo.AliasName}' fits the memory budget; " +
                    $"using smallest '{decision.FileName}' (OOM risk). Free memory or choose a smaller model.");
                break;
            case RegistryFileReason.Downscaled:
                Trace.TraceInformation(
                    $"[GgufModelDownloader] Downscaled '{modelInfo.AliasName}' quantization to fit the memory budget: " +
                    $"'{decision.FileName}' (registry default '{modelInfo.DefaultFile}' did not fit).");
                break;
        }

        return decision.FileName;
    }

    /// <summary>
    /// Whether a load of this registry model opens only files already in the cache: every shard of a
    /// split model, otherwise the file the load picks for this host. Read-only and network-free; the
    /// same plan <see cref="DownloadFromRegistryAsync"/> follows.
    /// </summary>
    /// <remarks>
    /// When the cached files alone do not settle the pick (<see cref="PlanFromCachedGroups"/> is
    /// <see langword="null"/>), the load lists the repository and decides over every quantization. The
    /// probe makes that decision over the listing cached at the last download, at any age. With no
    /// cached listing the answer is <see langword="false"/>.
    /// </remarks>
    internal bool IsRegistryModelCached(GgufModelInfo modelInfo, ExecutionProvider provider, int? contextLength = null)
    {
        var files = PlanRegistryFiles(modelInfo, provider, contextLength);
        return files.Count > 0 && files.All(f => IsCachedFile(modelInfo.RepoId, f));
    }

    /// <summary>
    /// The files a load of this registry model opens — every shard of a split model, otherwise the file the load picks for
    /// this host — decided as <see cref="IsRegistryModelCached"/> decides it, read-only and network-free. Empty when the cache
    /// and the cached listing cannot settle the pick.
    /// </summary>
    internal IReadOnlyList<string> PlanRegistryFiles(GgufModelInfo modelInfo, ExecutionProvider provider, int? contextLength = null)
    {
        if (modelInfo.ShardCount is > 1)
            return [.. GenerateShardFilenames(modelInfo.DefaultFile, modelInfo.ShardCount.Value)];

        var budget = SelectionBudgetFor(provider, contextLength, out var vramOnly);
        var listing = _discoveryService.TryReadCachedListing(modelInfo.RepoId);
        var planned = PlanRegistryFile(
            modelInfo, ListCachedGroups(modelInfo.RepoId), listing is null ? null : ToGgufGroups(listing), budget, vramOnly);

        return planned is null ? [] : [planned];
    }

    /// <summary>
    /// Bytes <see cref="PlanFromRegistryAsync"/> would state for this registry model on this host, without a request: the
    /// same pick over the repository listing this cache holds (at any age), else over the recorded
    /// <see cref="GgufCatalogListing"/>.
    /// </summary>
    internal long? EstimateRegistryDownloadBytes(GgufModelInfo modelInfo, ExecutionProvider provider, int? contextLength)
    {
        var budget = SelectionBudgetFor(provider, contextLength, out var vramOnly);
        var listing = _discoveryService.TryReadCachedListing(modelInfo.RepoId);
        var listed = listing is null ? GgufCatalogListing.Find(modelInfo.RepoId) : ToGgufGroups(listing);
        return EstimateRegistryDownloadBytes(modelInfo, ListCachedGroups(modelInfo.RepoId), listed, budget, vramOnly);
    }

    /// <summary>The pure half of the estimate: the groups and the budget are passed in.</summary>
    internal static long? EstimateRegistryDownloadBytes(
        GgufModelInfo modelInfo,
        IReadOnlyList<GgufFileGroup> cachedGroups,
        IReadOnlyList<GgufFileGroup>? listedGroups,
        AvailableMemory budget,
        bool vramOnly)
    {
        // Every shard of a split model is fetched; downscaling does not apply to it.
        var file = modelInfo.ShardCount is > 1
            ? modelInfo.DefaultFile
            : PlanRegistryFile(modelInfo, cachedGroups, listedGroups, budget, vramOnly) ?? modelInfo.DefaultFile;

        return SizeIn(listedGroups) ?? SizeIn(cachedGroups)
            ?? (string.Equals(file, modelInfo.DefaultFile, StringComparison.OrdinalIgnoreCase) ? modelInfo.EstimatedSizeBytes : null);

        long? SizeIn(IReadOnlyList<GgufFileGroup>? groups)
            => groups?.FirstOrDefault(g => string.Equals(
                Path.GetFileName(g.PrimaryFileName), Path.GetFileName(file), StringComparison.OrdinalIgnoreCase))?.TotalSizeBytes is > 0 and var size
                ? size
                : null;
    }

    /// <summary>
    /// The file a load of this registry model opens: the cache's answer when it settles the pick,
    /// otherwise the decision over the repository listing, or <see langword="null"/> without one.
    /// Pure — the groups and the budget are passed in.
    /// </summary>
    internal static string? PlanRegistryFile(
        GgufModelInfo modelInfo,
        IReadOnlyList<GgufFileGroup> cachedGroups,
        IReadOnlyList<GgufFileGroup>? listedGroups,
        AvailableMemory budget,
        bool vramOnly)
    {
        if (PlanFromCachedGroups(modelInfo, cachedGroups, budget, vramOnly) is { } fromCache)
            return fromCache;
        if (listedGroups is not { Count: > 0 })
            return null;

        var decision = DecideRegistryFile(modelInfo, listedGroups, budget, vramOnly);
        return CachedWithinEstimate(cachedGroups, listedGroups, decision) ?? decision.FileName;
    }

    /// <summary>
    /// A cached file of this repository that a load takes instead of downloading the file
    /// <paramref name="decision"/> chose from the listing, or <see langword="null"/>.
    /// </summary>
    /// <remarks>
    /// Applies only when the registry default did not fit (a downscale or the smallest-file fallback), so a
    /// cached file never replaces a default that fits — that file may be another alias's. The cached file
    /// must be within the fit estimate's own runtime-overhead allowance
    /// (<see cref="AvailableMemory.RuntimeOverheadFactor"/>) of the chosen one, in either direction: within it
    /// the estimate cannot say the chosen file fits where the cached one does not, nor that it is the better
    /// file, and fetching a second quantization of the same model for that difference costs a download and
    /// the disk it takes. A cached file further below is a lower quality the download would improve on.
    /// Of several such files the largest is kept.
    /// </remarks>
    internal static string? CachedWithinEstimate(
        IReadOnlyList<GgufFileGroup> cachedGroups,
        IReadOnlyList<GgufFileGroup> listedGroups,
        RegistryFileDecision decision)
    {
        if (cachedGroups.Count == 0
            || decision.Reason is not (RegistryFileReason.Downscaled or RegistryFileReason.FallbackSmallest))
            return null;

        if (cachedGroups.Any(g => SameFile(g, decision.FileName)))
            return null;

        var chosen = listedGroups.FirstOrDefault(g => SameFile(g, decision.FileName));
        if (chosen is not { TotalSizeBytes: > 0 })
            return null;

        var ceiling = (long)(chosen.TotalSizeBytes * AvailableMemory.RuntimeOverheadFactor);
        var floor = (long)(chosen.TotalSizeBytes / AvailableMemory.RuntimeOverheadFactor);
        return cachedGroups
            .Where(g => g.TotalSizeBytes >= floor && g.TotalSizeBytes <= ceiling)
            .OrderByDescending(g => g.TotalSizeBytes)
            .FirstOrDefault()?.PrimaryFileName;

        static bool SameFile(GgufFileGroup g, string fileName)
            => string.Equals(Path.GetFileName(g.PrimaryFileName), Path.GetFileName(fileName), StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>
    /// Whether a load of a raw HuggingFace GGUF repository (no file named) opens a cached file:
    /// that load takes a cached GGUF before it lists the repository.
    /// </summary>
    internal bool IsRepositoryModelCached(string repoId)
    {
        var file = TrySelectFromLocalCache(repoId, preferredQuantization: null);
        return file is not null && IsCachedFile(repoId, file);
    }

    private bool IsCachedFile(string repoId, string filename)
        => ResumableFileDownload.IsUsableCachedFile(GetCachedPath(repoId, filename), expectedSize: null, readOnly: true);

    /// <summary>
    /// The registry file a load settles on from the cache alone, or <see langword="null"/> when only the
    /// repository listing can settle it — nothing is cached, or the default fits this host but is not cached.
    /// </summary>
    /// <remarks>
    /// A smaller cached quantization stands in for the default only when the default would not fit either.
    /// Otherwise it is another alias's file: <c>gguf:gemma4-e4b-q8_0</c> (Q8_0) and <c>gguf:gemma4-e4b</c>
    /// (Q4_0) share one repository, and a cache holding only Q4_0 must not turn the first into the second.
    /// </remarks>
    internal static string? PlanFromCachedGroups(
        GgufModelInfo modelInfo,
        IReadOnlyList<GgufFileGroup> cachedGroups,
        AvailableMemory budget,
        bool vramOnly)
    {
        if (cachedGroups.Count == 0)
            return null;

        var decision = DecideRegistryFile(modelInfo, cachedGroups, budget, vramOnly);
        return decision.Reason switch
        {
            RegistryFileReason.DefaultFits => decision.FileName,
            RegistryFileReason.Downscaled when !DefaultFitsByEstimate(modelInfo, budget, vramOnly) => decision.FileName,
            _ => null,
        };
    }

    /// <summary>
    /// Whether the registry default fits the budget by the registry's size estimate — known without
    /// listing the repository. An entry without an estimate is not known to fit.
    /// </summary>
    internal static bool DefaultFitsByEstimate(GgufModelInfo modelInfo, AvailableMemory budget, bool vramOnly)
        => modelInfo.EstimatedSizeBytes is > 0 and var size && FitsBudget(modelInfo, size, budget, vramOnly);

    /// <summary>
    /// Whether a file of <paramref name="sizeBytes"/> of <paramref name="model"/> fits the budget: with the KV cache the
    /// registry entry records for the budget's context when it has one (the quantizations of one model share it),
    /// otherwise a file-size estimate.
    /// </summary>
    private static bool FitsBudget(GgufModelInfo model, long sizeBytes, AvailableMemory budget, bool vramOnly)
    {
        var gpu = vramOnly && budget.VramBytes > 0;
        return model.EstimateKvCacheBytes(budget.ContextLength) is { } kvCacheBytes
            ? gpu ? budget.FitsInGpu(sizeBytes, kvCacheBytes) : budget.FitsInMemory(sizeBytes, kvCacheBytes)
            : gpu ? budget.FitsInGpu(sizeBytes) : budget.FitsInMemory(sizeBytes);
    }

    private static AvailableMemory SelectionBudgetFor(ExecutionProvider provider, int? contextLength, out bool vramOnly)
    {
        var profile = HardwareProfile.For(provider);
        return SelectionBudgetFor(provider, profile.GpuInfo, profile.SystemMemoryBytes, contextLength, out vramOnly);
    }

    /// <summary>The file-choice budget for a provider on a GPU snapshot (pure; see the overload above).</summary>
    internal static AvailableMemory SelectionBudgetFor(
        ExecutionProvider provider, LMSupply.Runtime.GpuInfo probedGpu, long systemRamBytes, int? contextLength, out bool vramOnly)
    {
        // The file is chosen for the host, not for the memory free right now: every process on the host and every
        // read-only answer (IsModelDownloadedAsync, GetRemainingDownloadAsync) then name the same file. The load
        // reads free memory later, for layer placement and the CPU fallback.
        var gpu = VramBudget.SelectionView(probedGpu);
        var cpuBackend = global::LMSupply.Llama.LlamaBackendSelector.MapProvider(provider, gpu)
            == global::LMSupply.Llama.Server.LlamaServerBackend.Cpu;
        return BuildSelectionBudget(
            cpuBackend, gpu, systemRamBytes,
            contextLength ?? GgufModelRegistry.DefaultBudgetContextLength, out vramOnly);
    }

    /// <summary>
    /// Downloads all shards of a split GGUF model.
    /// Returns the path to the first shard (llama-server auto-loads the rest).
    /// </summary>
    private async Task<string> DownloadSplitModelAsync(
        string repoId,
        IReadOnlyList<string> shardFilenames,
        IProgress<DownloadProgress>? progress,
        CancellationToken cancellationToken)
    {
        var shardCount = shardFilenames.Count;
        string? firstShardPath = null;

        for (int i = 0; i < shardFilenames.Count; i++)
        {
            var shardFile = shardFilenames[i];
            // Before the cache check: nothing is moving yet (DownloadAsync reports Complete for a cached shard).
            progress?.Report(new DownloadProgress
            {
                FileName = $"{Path.GetFileName(shardFile)} ({i + 1}/{shardCount})",
                BytesDownloaded = 0,
                TotalBytes = 0,
                Phase = DownloadPhase.Preparing
            });

            var path = await DownloadAsync(repoId, shardFile, preferredQuantization: null,
                progress, cancellationToken);

            firstShardPath ??= path;
        }

        return firstShardPath!;
    }

    /// <summary>
    /// Generates all shard filenames from the first shard filename.
    /// E.g., "Q4_K_M/model-00001-of-00003.gguf" → ["...00001...", "...00002...", "...00003..."]
    /// </summary>
    internal static IReadOnlyList<string> GenerateShardFilenames(string firstShardFilename, int shardCount)
    {
        var filenames = new List<string>(shardCount);

        // Find the shard number pattern in the filename
        var match = System.Text.RegularExpressions.Regex.Match(
            firstShardFilename, @"-(\d{5})-of-(\d{5})\.gguf$",
            System.Text.RegularExpressions.RegexOptions.IgnoreCase);

        if (!match.Success)
        {
            // Not a split pattern — return as single file
            return [firstShardFilename];
        }

        var prefix = firstShardFilename[..match.Index];
        var totalStr = match.Groups[2].Value;

        for (int i = 1; i <= shardCount; i++)
        {
            filenames.Add($"{prefix}-{i:D5}-of-{totalStr}.gguf");
        }

        return filenames;
    }

    /// <summary>
    /// Lists available GGUF files in a repository.
    /// </summary>
    public async Task<IReadOnlyList<GgufFileInfo>> ListGgufFilesAsync(
        string repoId,
        CancellationToken cancellationToken = default)
    {
        var groups = await ListGgufGroupsAsync(repoId, cancellationToken);

        return groups.Select(g => new GgufFileInfo
        {
            FileName = g.PrimaryFileName,
            Path = g.PrimaryFileName,
            SizeBytes = g.TotalSizeBytes,
            Quantization = null
        }).ToList();
    }

    /// <summary>
    /// Lists available GGUF files in a repository, grouped for split-file support.
    /// </summary>
    public async Task<IReadOnlyList<GgufFileGroup>> ListGgufGroupsAsync(
        string repoId,
        CancellationToken cancellationToken = default)
    {
        return ToGgufGroups(await ListRepositoryFilesAsync(repoId, cancellationToken));
    }

    private static List<GgufFileGroup> ToGgufGroups(IEnumerable<RepoFile> files)
    {
        var rawFiles = files
            .Where(f => f.Path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
            .Where(f => !IsCompanionFile(Path.GetFileName(f.Path)))
            .Select(f => new GgufRawFile(Path.GetFileName(f.Path), f.Size))
            .ToList();

        return GgufFileGroup.GroupFiles(rawFiles).ToList();
    }

    /// <summary>Why a particular registry file/quantization was chosen by <see cref="DecideRegistryFile"/>.</summary>
    internal enum RegistryFileReason
    {
        /// <summary>The registry's default quantization fits the budget — used unchanged (capable host).</summary>
        DefaultFits,
        /// <summary>Default did not fit; a smaller quantization that fits was chosen (low-end downscale).</summary>
        Downscaled,
        /// <summary>No quantization fits the budget; the smallest was returned as best-effort (OOM risk).</summary>
        FallbackSmallest,
        /// <summary>Repository file listing was unavailable; degraded to the registry default file.</summary>
        GroupsUnavailable,
    }

    /// <summary>Result of <see cref="DecideRegistryFile"/>: the chosen file name and the reason.</summary>
    internal readonly record struct RegistryFileDecision(string FileName, RegistryFileReason Reason);

    /// <summary>
    /// Builds the memory budget for quant file selection consistent with the resolved llama.cpp backend.
    /// On a CPU backend (including integrated-GPU demotion) VRAM is zeroed so an unreliable iGPU VRAM
    /// reading is never used and selection is RAM-driven; on a GPU backend the GPU VRAM is used and
    /// <paramref name="vramOnly"/> is set so a variant is not chosen merely because system RAM is large.
    /// </summary>
    internal static AvailableMemory BuildSelectionBudget(
        bool cpuBackend,
        LMSupply.Runtime.GpuInfo gpu,
        long systemRamBytes,
        int contextLength,
        out bool vramOnly)
    {
        if (cpuBackend)
        {
            vramOnly = false;
            return new AvailableMemory(VramBytes: 0, RamBytes: systemRamBytes, contextLength);
        }

        vramOnly = true;
        return new AvailableMemory(
            VramBytes: gpu.EffectiveAvailableBytes ?? 0,
            RamBytes: systemRamBytes,
            contextLength);
    }

    /// <summary>
    /// Pure, HW/network-free decision: picks which GGUF quantization file to download for a registry
    /// model under a memory budget. Keeps the registry default quant when it fits (capable host),
    /// otherwise downscales to the largest smaller quant that fits, otherwise returns the smallest.
    /// <paramref name="vramOnly"/> selects the VRAM fit predicate (GPU backend) vs the RAM/total
    /// predicate (CPU backend) — callers pass <c>false</c> when the resolved backend is CPU so a
    /// large-but-irrelevant integrated-GPU VRAM reading is not used.
    /// </summary>
    internal static RegistryFileDecision DecideRegistryFile(
        GgufModelInfo model,
        IReadOnlyList<GgufFileGroup> availableGroups,
        AvailableMemory budget,
        bool vramOnly)
    {
        if (availableGroups.Count == 0)
            return new RegistryFileDecision(model.DefaultFile, RegistryFileReason.GroupsUnavailable);

        bool Fits(long sizeBytes) => FitsBudget(model, sizeBytes, budget, vramOnly);

        // Prefer the registry's intended quant if it fits — capable hosts stay on the default.
        var registryQuant = GgufQuantizationLabel.FromFileName(model.DefaultFile);
        var defaultGroup =
            availableGroups.FirstOrDefault(g =>
                g.PrimaryFileName.Equals(model.DefaultFile, StringComparison.OrdinalIgnoreCase))
            ?? (registryQuant is not null
                ? availableGroups.FirstOrDefault(g =>
                    GgufFileSelector.MatchesQuantization(g.PrimaryFileName, registryQuant))
                : null);

        if (defaultGroup is not null && Fits(defaultGroup.TotalSizeBytes))
            return new RegistryFileDecision(defaultGroup.PrimaryFileName, RegistryFileReason.DefaultFits);

        // Default doesn't fit → largest quant that fits (downscale to a smaller quant).
        var largestFitting = availableGroups
            .Where(g => Fits(g.TotalSizeBytes))
            .OrderByDescending(g => g.TotalSizeBytes)
            .FirstOrDefault();
        if (largestFitting is not null)
            return new RegistryFileDecision(largestFitting.PrimaryFileName, RegistryFileReason.Downscaled);

        // Nothing fits → smallest as best-effort (caller warns about OOM risk).
        var smallest = availableGroups.OrderBy(g => g.TotalSizeBytes).First();
        return new RegistryFileDecision(smallest.PrimaryFileName, RegistryFileReason.FallbackSmallest);
    }

    /// <summary>
    /// Selects the best GGUF file based on hardware memory constraints and quantization preference.
    /// </summary>
    private async Task<string> SelectBestGgufFileAsync(
        string repoId,
        string? preferredQuantization,
        CancellationToken cancellationToken)
    {
        // Prefer local cache over network: avoids HF API calls when the model is already downloaded.
        // A host that runs offline after the initial download must still load; a live API call at boot would fail there.
        var localFile = TrySelectFromLocalCache(repoId, preferredQuantization);
        if (localFile != null)
            return localFile;

        var groups = await ListGgufGroupsAsync(repoId, cancellationToken);

        if (groups.Count == 0)
            throw new NoLoadableFilesException(
                $"No GGUF files found in repository '{repoId}'.",
                repoId);

        var profile = HardwareProfile.Current;
        // Backend-consistent budget: when the resolved llama.cpp backend is CPU (incl. integrated-GPU
        // demotion), VRAM is zeroed so an unreliable iGPU VRAM reading is not used (RAM-driven). On a
        // GPU backend, the VRAM budget is enforced (vramOnly) so a variant is not picked merely because
        // system RAM is large. Raw repo-ID path runs under Auto provider.
        var gpu = VramBudget.SelectionView(profile.GpuInfo);
        var cpuBackend = global::LMSupply.Llama.LlamaBackendSelector.MapProvider(ExecutionProvider.Auto, gpu)
            == global::LMSupply.Llama.Server.LlamaServerBackend.Cpu;
        var memory = BuildSelectionBudget(
            cpuBackend, gpu, profile.SystemMemoryBytes,
            GgufModelRegistry.DefaultBudgetContextLength, out var vramOnly);
        try
        {
            return GgufFileSelector.Select(groups, memory, preferredQuantization, vramOnly).PrimaryFileName;
        }
        catch (ModelTooLargeException ex)
        {
            throw new ModelTooLargeException($"'{repoId}': {ex.Message}", ex.FileName, ex.RequiredBytes, ex.AvailableBytes, repoId);
        }
    }

    /// <summary>
    /// Enumerates GGUF quantization variants already present in the local cache for a repo, grouped
    /// (split-file aware) with their on-disk sizes. Returns an empty list when nothing is cached.
    /// Used to reuse a cached quant that fits the budget without a network call.
    /// </summary>
    private List<GgufFileGroup> ListCachedGroups(string repoId)
    {
        var rawFiles = EnumerateCachedGgufFiles(repoId)
            .Select(p => new GgufRawFile(Path.GetFileName(p), CacheManager.GetContentLength(p)))
            .Where(f => !IsCompanionFile(f.FileName))
            .ToList();

        return rawFiles.Count == 0 ? [] : GgufFileGroup.GroupFiles(rawFiles).ToList();
    }

    /// <summary>
    /// Tries to find a file with specific quantization, checking local cache before the HF API.
    /// </summary>
    private async Task<string?> TryFindQuantizedFileAsync(
        string repoId,
        string quantization,
        CancellationToken cancellationToken)
    {
        // Local cache first
        var localMatch = EnumerateCachedGgufFiles(repoId)
            .Select(Path.GetFileName)
            .FirstOrDefault(f => f != null &&
                f.Contains(quantization, StringComparison.OrdinalIgnoreCase) &&
                !IsCompanionFile(f));
        if (localMatch != null)
            return localMatch;

        try
        {
            var files = await ListGgufFilesAsync(repoId, cancellationToken);
            var match = files.FirstOrDefault(f =>
                f.FileName.Contains(quantization, StringComparison.OrdinalIgnoreCase));

            return match?.FileName;
        }
        catch (Exception ex) when (ex is not OperationCanceledException || !cancellationToken.IsCancellationRequested)
        {
            Trace.TraceInformation($"[GgufModelDownloader] GGUF file search failed: {ex.Message}");
            return null;
        }
    }

    /// <summary>
    /// Scans the local cache directory for an existing GGUF file that matches the quantization preference.
    /// Returns the filename (not full path) of the best match, or null if cache is empty or absent.
    /// </summary>
    internal string? TrySelectFromLocalCache(string repoId, string? preferredQuantization)
    {
        var ggufFiles = EnumerateCachedGgufFiles(repoId)
            .Select(Path.GetFileName)
            .Where(f => f != null && !IsCompanionFile(f))
            .ToList();

        if (ggufFiles.Count == 0)
            return null;

        if (!string.IsNullOrEmpty(preferredQuantization))
        {
            var preferred = ggufFiles.FirstOrDefault(f =>
                f!.Contains(preferredQuantization, StringComparison.OrdinalIgnoreCase));
            if (preferred != null)
                return preferred;
        }

        foreach (var quant in DefaultQuantizationPriority)
        {
            var match = ggufFiles.FirstOrDefault(f =>
                f!.Contains(quant, StringComparison.OrdinalIgnoreCase));
            if (match != null)
                return match;
        }

        return ggufFiles[0];
    }

    /// <summary>
    /// Lists all files in a HuggingFace repository using the Tree API (includes file sizes).
    /// </summary>
    private Task<IReadOnlyList<RepoFile>> ListRepositoryFilesAsync(
        string repoId,
        CancellationToken cancellationToken)
    {
        return _discoveryService.ListRepositoryFilesAsync(repoId, Revision, cancellationToken);
    }

    private ModelNotFoundException NotCached(string repoId, string file) =>
        new($"'{file}' of model '{repoId}' is not in the local cache ({CacheManager.GetModelDirectory(_cacheDirectory, repoId)}) and downloads are disabled.", repoId);

    /// <summary>
    /// Downloads a single file with resume support, into the hub cache layout (blobs, snapshots/{commit}, refs) —
    /// or, when the commit of "main" cannot be resolved, into snapshots/main as earlier versions did.
    /// </summary>
    /// <returns>The file's path in the snapshot.</returns>
    private Task<string> DownloadFileAsync(
        string repoId,
        string filename,
        long? expectedSize,
        string? blobId,
        IProgress<DownloadProgress>? progress,
        CancellationToken cancellationToken)
    {
        Trace.TraceInformation($"[GgufModelDownloader] Download started: {filename} from {repoId}");
        return HubCache.DownloadFileAsync(
            _httpClient, _cacheDirectory, repoId, Revision, filename, expectedSize, blobId,
            (url, destination) => new ResumableFileDownload.Request
            {
                Url = url,
                DestinationPath = destination,
                FileName = filename,
                ModelId = repoId,
                ExpectedSize = expectedSize,
                Progress = progress,
            },
            cancellationToken);
    }

    // Where the cache holds the file — in any snapshot for "main" (see CacheManager.GetSnapshotDirectories) — else
    // snapshots/main.
    private string GetCachedPath(string repoId, string filename)
        => CacheManager.GetModelFilePath(_cacheDirectory, repoId, filename, Revision);

    // Where earlier versions wrote the file, and where a download still writes it when the commit cannot be resolved.
    private string GetLegacyDownloadPath(string repoId, string filename)
        => Path.Combine(CacheManager.GetModelDirectory(_cacheDirectory, repoId, Revision), filename);

    // The cached GGUF files of the repository across its snapshots for "main", one per file name (the first snapshot
    // that holds it), each with real content.
    private IEnumerable<string> EnumerateCachedGgufFiles(string repoId)
        => CacheManager.GetSnapshotDirectories(_cacheDirectory, repoId)
            .SelectMany(dir => Directory.EnumerateFiles(dir, "*.gguf", SearchOption.TopDirectoryOnly))
            .Where(CacheManager.IsCachedFile)
            .DistinctBy(Path.GetFileName, StringComparer.OrdinalIgnoreCase);

    private static int GetQuantizationPriority(string? quantization)
    {
        if (string.IsNullOrEmpty(quantization))
            return -1;

        var index = Array.FindIndex(DefaultQuantizationPriority,
            q => q.Equals(quantization, StringComparison.OrdinalIgnoreCase));

        return index >= 0 ? DefaultQuantizationPriority.Length - index : -1;
    }

    internal static bool IsMmprojFile(string filename) =>
        SingleFileGgufDownloader.IsProjectorSidecar(filename);

    /// <summary>
    /// Multi-token-prediction (MTP) speculative-decoding draft/assistant companion file
    /// (llama.cpp "gemma4_assistant" architecture and similar). Not a standalone chat model —
    /// must never be selected as the main model (ggml-org/llama.cpp#24343: loading one directly
    /// crashes with "requires ctx_other to be set" during llama.cpp's memory fitting).
    /// </summary>
    internal static bool IsMtpFile(string filename) =>
        filename.StartsWith("mtp", StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// DFlash block-diffusion speculative-decoding draft companion file (ggml-org/llama.cpp#22105).
    /// Same class as <see cref="IsMtpFile"/> — a drafter for the target model, not usable standalone.
    /// </summary>
    internal static bool IsDflashFile(string filename) =>
        filename.StartsWith("dflash", StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// Importance-matrix data that quantizers publish next to their quants (<c>*-imatrix.gguf</c>, <c>imatrix_*.gguf</c>).
    /// A GGUF container, but calibration data, not a model — and small, so a "smallest file" fallback
    /// would otherwise pick it.
    /// </summary>
    internal static bool IsImatrixFile(string filename) =>
        filename.StartsWith("imatrix", StringComparison.OrdinalIgnoreCase) ||
        Path.GetFileNameWithoutExtension(filename).EndsWith("imatrix", StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// True for any file that is not a standalone model — a multimodal projector, a speculative-decoding
    /// draft/assistant, or importance-matrix data — and must therefore never be selected as the main
    /// model in quantization/size-based auto-selection.
    /// </summary>
    internal static bool IsCompanionFile(string filename) =>
        IsMmprojFile(filename) || IsMtpFile(filename) || IsDflashFile(filename) || IsImatrixFile(filename);

    public void Dispose()
    {
        if (!_disposed)
        {
            _httpClient.Dispose();
            _discoveryService.Dispose();
            _disposed = true;
        }
    }
}

/// <summary>
/// Information about a GGUF file in a repository.
/// </summary>
public sealed record GgufFileInfo
{
    /// <summary>File name (e.g., "Llama-3.2-3B-Instruct-Q4_K_M.gguf").</summary>
    public required string FileName { get; init; }

    /// <summary>Full path within repository.</summary>
    public required string Path { get; init; }

    /// <summary>File size in bytes.</summary>
    public long SizeBytes { get; init; }

    /// <summary>Detected quantization type (e.g., "Q4_K_M").</summary>
    public string? Quantization { get; init; }

    /// <summary>File size in gigabytes.</summary>
    public double SizeGB => SizeBytes / (1024.0 * 1024.0 * 1024.0);
}
