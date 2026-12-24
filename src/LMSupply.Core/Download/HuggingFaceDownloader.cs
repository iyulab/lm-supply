using System.Diagnostics;
using System.Net;
using System.Net.Http.Headers;
using LMSupply.Core.Download;
using LMSupply.Exceptions;

namespace LMSupply.Download;

/// <summary>
/// Downloads models from HuggingFace Hub with resume support and HuggingFace-compatible caching.
/// </summary>
public sealed class HuggingFaceDownloader : IDisposable
{
    private readonly HttpClient _httpClient;
    private readonly string _cacheDir;
    private readonly bool _localFilesOnly;
    // Set only through the test seam, so that discovery goes through the same fake transport and a
    // test can count every request the downloader causes.
    private readonly HttpMessageHandler? _discoveryHandler;
    private bool _disposed;

    private const int MaxRetries = 3;

    /// <summary>
    /// Gets the cache directory being used.
    /// </summary>
    public string CacheDirectory => _cacheDir;

    /// <summary>
    /// Gets whether this downloader only reads the local cache. When true it makes no network request:
    /// a model already in the cache is returned as usual, and one that is not throws
    /// <see cref="ModelNotFoundException"/>.
    /// </summary>
    public bool LocalFilesOnly => _localFilesOnly;

    /// <summary>
    /// Initializes a new HuggingFace downloader.
    /// </summary>
    /// <param name="cacheDir">Custom cache directory, or null to use default HuggingFace cache location.</param>
    public HuggingFaceDownloader(string? cacheDir = null)
        : this(cacheDir, localFilesOnly: false)
    {
    }

    /// <summary>
    /// Initializes a new HuggingFace downloader that may be restricted to the local cache.
    /// </summary>
    /// <param name="cacheDir">Custom cache directory, or null to use default HuggingFace cache location.</param>
    /// <param name="localFilesOnly">
    /// When true, never download — the <c>local_files_only</c> mode of <c>huggingface_hub</c>. Files and
    /// the repository's file list come from the cache alone; anything missing throws
    /// <see cref="ModelNotFoundException"/> without a network request.
    /// </param>
    public HuggingFaceDownloader(string? cacheDir, bool localFilesOnly)
        : this(cacheDir, new HttpClientHandler
        {
            AllowAutoRedirect = true,
            MaxAutomaticRedirections = 10,
            AutomaticDecompression = DecompressionMethods.All
        }, localFilesOnly, discoveryUsesHandler: false)
    {
    }

    /// <summary>Test seam: the same downloader over a caller-supplied transport, discovery included.</summary>
    internal HuggingFaceDownloader(string? cacheDir, HttpMessageHandler handler, bool localFilesOnly = false)
        : this(cacheDir, handler, localFilesOnly, discoveryUsesHandler: true)
    {
    }

    private HuggingFaceDownloader(string? cacheDir, HttpMessageHandler handler, bool localFilesOnly, bool discoveryUsesHandler)
    {
        _cacheDir = cacheDir ?? CacheManager.GetDefaultCacheDirectory();
        _localFilesOnly = localFilesOnly;
        _discoveryHandler = discoveryUsesHandler ? handler : null;

        _httpClient = new HttpClient(handler)
        {
            Timeout = TimeSpan.FromMinutes(30)
        };

        _httpClient.DefaultRequestHeaders.UserAgent.Add(
            new ProductInfoHeaderValue("LMSupply", "1.0"));
    }

    /// <summary>
    /// Downloads a model from HuggingFace using automatic file discovery.
    /// This eliminates the need to specify subfolder or file list manually.
    /// </summary>
    /// <param name="repoId">The HuggingFace repository ID (e.g., "microsoft/Phi-3-mini-4k-instruct-onnx").</param>
    /// <param name="preferences">Optional preferences for model selection (quantization, device, etc.).</param>
    /// <param name="revision">The revision/branch (default: "main").</param>
    /// <param name="progress">Optional progress reporter.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>Discovery result with local directory path and file information.</returns>
    public async Task<(string LocalPath, ModelDiscoveryResult Discovery)> DownloadWithDiscoveryAsync(
        string repoId,
        ModelPreferences? preferences = null,
        string revision = "main",
        IProgress<DownloadProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(repoId);

        using var discoveryService = CreateDiscoveryService();
        var discovery = await discoveryService.DiscoverModelAsync(repoId, preferences, revision, cancellationToken);

        // Download all discovered files, preserving directory structure (the same list PlanWithDiscoveryAsync answers)
        var allFiles = DiscoveredFiles(discovery);
        long? ListedSize(string file) => discovery.FileSizes.TryGetValue(file, out var size) && size > 0 ? size : null;

        // A snapshot another Hugging Face tool wrote for this revision, holding every file at its listed length,
        // is used where it is.
        if (TryFindForeignSnapshot(repoId, revision, subfolder: null, allFiles, ListedSize) is { } foreign)
        {
            ReportInPlace(progress, foreign, allFiles, new OverallBytes(allFiles.Select(ListedSize)));
            return (foreign, discovery);
        }

        // The snapshot this library already has for the revision; the commit is looked up only when a file must be
        // fetched, so a warm load makes no request for it.
        var target = OwnSnapshotTarget(repoId, revision);
        if (!_localFilesOnly && allFiles.Any(file => NeedsFetch(target, target.SnapshotDir, file, ListedSize(file))))
            target = await ResolveWriteTargetAsync(repoId, revision, target, cancellationToken);

        // With local files only the cache is read, never written: an offline load must work from a
        // read-only cache, and a miss must not leave an empty snapshot directory behind.
        var modelDir = target.SnapshotDir;
        if (!_localFilesOnly)
            Directory.CreateDirectory(modelDir);
        var totalFileCount = allFiles.Count;
        var fileIndex = 0;
        var manifestFiles = new List<ManifestFileEntry>();
        var bytes = new OverallBytes(allFiles.Select(f =>
            discovery.FileSizes.TryGetValue(f, out var s) && s > 0 ? s : (long?)null));

        foreach (var file in allFiles)
        {
            fileIndex++;

            // Preserve the full relative path structure (e.g., "unet/model.onnx_data"); refuse one that resolves
            // outside the model directory (e.g., "../../../etc/passwd").
            var localPath = PathContainment.Resolve(modelDir, file)
                ?? throw new InvalidOperationException($"Path traversal detected in file path: {file}");

            // The listing discovery just fetched says how long every file must be.
            var expectedSize = discovery.FileSizes.TryGetValue(file, out var listed) && listed > 0 ? listed : (long?)null;

            if (!IsUsableCachedFile(localPath, expectedSize, repoId)
                && !(target.Commit is null && TryAdoptSiblingCopy(localPath, expectedSize, snapshotDir: modelDir, repoId)))
            {
                // Every discovered file is part of the model (graph, external weights, config).
                if (_localFilesOnly)
                    throw NotCached(repoId, file, modelDir);

                // Ensure parent directory exists
                var parentDir = Path.GetDirectoryName(localPath);
                if (!string.IsNullOrEmpty(parentDir))
                {
                    Directory.CreateDirectory(parentDir);
                }

                // Wrap progress to include multi-file context
                var wrappedProgress = WrapProgress(progress, fileIndex, totalFileCount, bytes);

                // Download using the full file path (includes subfolder)
                try
                {
                    await DownloadFileWithRetryAsync(
                        repoId, file, localPath, revision, subfolder: null, expectedSize,
                        wrappedProgress, target, discovery.BlobIds, cancellationToken);
                }
                catch (Exception ex) when (ResumableFileDownload.IsNetworkFailure(ex, cancellationToken))
                {
                    throw Unreachable(repoId, file, modelDir, ex);
                }
            }

            // Downloaded or found in the cache, the file is in place: its one Complete report, under the name its
            // download and its load are reported by (the path within the repository).
            WrapProgress(progress, fileIndex, totalFileCount, bytes)?.Report(DownloadProgress.FileInPlace(CacheManager.ReportedFileName(localPath), localPath));

            if (CacheManager.ContentExists(localPath))
                manifestFiles.Add(new ManifestFileEntry { Path = file, Size = expectedSize ?? CacheManager.GetContentLength(localPath) });
        }

        if (_localFilesOnly)
            return (modelDir, discovery);

        // The manifest records what the repository listed, not what landed on disk — a length the
        // validator can hold the files to. Without a listing it records the disk and says so (version 1).
        var manifest = new DownloadManifest
        {
            Version = discovery.FileSizes.Count > 0 ? DownloadManifest.VerifiedVersion : 1,
            RepoId = repoId,
            Revision = revision,
            Files = manifestFiles
        };
        await WriteManifestAsync(target, revision, modelDir, subfolder: null, manifest);

        return (modelDir, discovery);
    }

    /// <summary>
    /// The files <see cref="DownloadWithDiscoveryAsync"/> would fetch for the same arguments, with their listed
    /// lengths — chosen by the same discovery, so the plan and the download cannot disagree. Downloads nothing; the
    /// repository listing it reads is cached, so a download that follows makes no second listing request. With
    /// local files only it answers from the cached listing or the download manifest, like the download.
    /// </summary>
    /// <exception cref="ModelNotFoundException">The repository does not exist, or (local files only) was never listed into this cache.</exception>
    public async Task<DownloadPlan> PlanWithDiscoveryAsync(
        string repoId,
        ModelPreferences? preferences = null,
        string revision = "main",
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(repoId);

        using var discoveryService = CreateDiscoveryService();
        var discovery = await discoveryService.DiscoverModelAsync(repoId, preferences, revision, cancellationToken);

        return new DownloadPlan
        {
            RepoId = repoId,
            Revision = revision,
            Files = [.. DiscoveredFiles(discovery).Select(f => new PlannedFile(f, SizeOf(discovery, f, repoId)))]
        };

        static long SizeOf(ModelDiscoveryResult discovery, string file, string repoId) =>
            discovery.FileSizes.TryGetValue(file, out var size) && size > 0
                ? size
                : throw new ModelDownloadException(
                    $"The listing of '{repoId}' gives no length for '{file}', so the download size is unknown.", repoId);
    }

    /// <summary>
    /// The files <see cref="DownloadModelAsync"/> would fetch for the same arguments, with their listed lengths: each
    /// file where the download would take it from (the subfolder, or the repository root for a tokenizer or config
    /// file the subfolder lacks) and where it would store it (<see cref="PlannedFile.CachePath"/>: always the subfolder, where
    /// the load reads it). A file the repository does not have is left out, as the download skips it; a
    /// missing ONNX graph throws, as the download does. Downloads nothing; the listing it reads is cached.
    /// </summary>
    /// <exception cref="ModelDownloadException">A required file is not in the repository.</exception>
    /// <exception cref="ModelNotFoundException">The repository does not exist, or (local files only) was never listed into this cache.</exception>
    public async Task<DownloadPlan> PlanModelAsync(
        string repoId,
        IEnumerable<string>? files = null,
        string revision = "main",
        string? subfolder = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(repoId);

        // Unlike the download, a failed listing is not tolerated: the answer would be a guess.
        using var discoveryService = CreateDiscoveryService();
        var listing = (await discoveryService.ListRepositoryFilesAsync(repoId, revision, cancellationToken))
            .Where(f => f.IsFile)
            .GroupBy(f => f.Path, StringComparer.Ordinal)
            .ToDictionary(g => g.Key, g => g.First().Size, StringComparer.Ordinal);

        var planned = new List<PlannedFile>();
        foreach (var file in files ?? GetDefaultModelFiles())
        {
            var inLocation = string.IsNullOrEmpty(subfolder) ? file : $"{subfolder}/{file}";
            if (listing.TryGetValue(inLocation, out var size))
                planned.Add(new PlannedFile(inLocation, size));
            else if (!string.IsNullOrEmpty(subfolder) && IsTokenizerOrConfigFile(file) && listing.TryGetValue(file, out var rootSize))
                planned.Add(new PlannedFile(file, rootSize) { CachePath = inLocation }); // fetched from the root, stored beside the model
            else if (IsCriticalFile(file))
            {
                var location = string.IsNullOrEmpty(subfolder) ? "root" : $"'{subfolder}/' and root";
                throw new ModelDownloadException(
                    $"Required file '{file}' not found in repository '{repoId}' (searched in {location}).", repoId);
            }
        }

        return new DownloadPlan { RepoId = repoId, Revision = revision, Files = planned };
    }

    private static List<string> DiscoveredFiles(ModelDiscoveryResult discovery) => [.. discovery.GetAllFiles()];

    /// <summary>
    /// Downloads a model from HuggingFace and returns the local directory path.
    /// </summary>
    /// <param name="repoId">The HuggingFace repository ID (e.g., "sentence-transformers/all-MiniLM-L6-v2").</param>
    /// <param name="files">List of files to download. If null, downloads common model files.</param>
    /// <param name="revision">The revision/branch (default: "main").</param>
    /// <param name="subfolder">
    /// Optional subfolder within the repository (e.g., "onnx"). Its files are stored under the same
    /// subfolder locally. Tokenizer and config files missing from the subfolder are fetched from the
    /// repository root into that same directory, so it holds everything requested.
    /// </param>
    /// <param name="progress">Optional progress reporter.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>
    /// The local directory containing the requested files — the subfolder's own directory when
    /// <paramref name="subfolder"/> is given, otherwise the snapshot root.
    /// </returns>
    public async Task<string> DownloadModelAsync(
        string repoId,
        IEnumerable<string>? files = null,
        string revision = "main",
        string? subfolder = null,
        IProgress<DownloadProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(repoId);

        // A subfolder's files are stored under that subfolder. Repositories keep several models under
        // the same file names (one recognizer per script, one variant per execution provider); writing
        // them all to the snapshot root let the second find the first's file, skip its own download,
        // and run the wrong model.
        var target = OwnSnapshotTarget(repoId, revision);
        var modelDir = CacheManager.GetSubfolderDirectory(target.SnapshotDir, subfolder);

        // Default files if not specified
        var fileList = (files ?? GetDefaultModelFiles()).ToList();

        // A snapshot another Hugging Face tool wrote for this revision is used where it is when it holds every
        // requested file in the one directory the caller reads (the rule CacheManager.GetMissingFiles answers by).
        if (TryFindForeignSnapshot(repoId, revision, subfolder, fileList, _ => null) is { } foreign)
        {
            ReportInPlace(progress, foreign, fileList, new OverallBytes(fileList.Select(_ => (long?)null)));
            return foreign;
        }

        var totalFileCount = fileList.Count;
        var fileIndex = 0;

        // How long each file must be. A manifest written from the repository listing (version 2) answers
        // for cached files without a request; when a file is missing, or the manifest is absent or
        // predates verification, the listing is fetched once — it is cached by the discovery service, so
        // a warm load still makes no request. Unknown lengths only mean the byte-count check in
        // DownloadFileCoreAsync stands alone. A file the manifest records as absent from the repository (an
        // optional file of the default list) needs neither: a warm load whose other files are cached makes no
        // request at all, so it works without a network.
        var manifest = await ReadManifestAsync(modelDir);
        var needsListing = !_localFilesOnly && fileList.Any(f =>
            !manifest.Absent.Contains(f)
            && (!manifest.Sizes.ContainsKey(f) || !CacheManager.IsCachedFile(Path.Combine(modelDir, f))));
        var listing = needsListing
            ? await TryListRepositoryAsync(repoId, revision, cancellationToken)
            : null;

        long? ListedAt(string? location, string file) =>
            listing is not null && listing.Sizes.TryGetValue(string.IsNullOrEmpty(location) ? file : $"{location}/{file}", out var size)
                ? size
                : null;

        // A cached file came from the subfolder when the repository has it there, else from the root.
        long? ExpectedOnDisk(string file) =>
            manifest.Sizes.TryGetValue(file, out var recorded) ? recorded : ListedAt(subfolder, file) ?? ListedAt(null, file);

        // An optional file the repository does not have — by the listing just fetched, or, without one, by the
        // manifest's record — is not requested. Where the download would look: the subfolder, and the root for a
        // tokenizer or config file. A required file always goes the download's way (and fails there when absent).
        bool InRepository(string file, RepositoryListing fetched) =>
            fetched.Paths.Contains(string.IsNullOrEmpty(subfolder) ? file : $"{subfolder}/{file}")
            || (!string.IsNullOrEmpty(subfolder) && IsTokenizerOrConfigFile(file) && fetched.Paths.Contains(file));
        bool KnownAbsent(string file) =>
            !IsCriticalFile(file)
            && (listing is { Paths.Count: > 0 } fetched ? !InRepository(file, fetched) : manifest.Absent.Contains(file));

        // A file the repository does not list is not fetched (it is skipped, or fails as before), so it does not
        // call for a commit lookup.
        bool MayFetch(string file) =>
            !KnownAbsent(file)
            && (listing is not { Sizes.Count: > 0 } || ListedAt(subfolder, file) is not null || ListedAt(null, file) is not null);

        // The commit is looked up only when a file must be fetched; the download may then move to its snapshot.
        if (!_localFilesOnly && fileList.Any(f => MayFetch(f) && NeedsFetch(target, modelDir, f, ExpectedOnDisk(f))))
        {
            var resolved = await ResolveWriteTargetAsync(repoId, revision, target, cancellationToken);
            if (!SamePath(resolved.SnapshotDir, target.SnapshotDir))
            {
                modelDir = CacheManager.GetSubfolderDirectory(resolved.SnapshotDir, subfolder);
                manifest = await ReadManifestAsync(modelDir);
            }

            target = resolved;
        }

        // Whether a file is in the cache at its expected length (read-only: nothing is deleted here).
        bool IsCached(string file) =>
            ResumableFileDownload.IsUsableCachedFile(Path.Combine(modelDir, file), ExpectedOnDisk(file), readOnly: true);

        // The requested files the repository does not have, recorded in the manifest so the next load skips them.
        var absent = new List<string>();

        // With local files only the cache is read, never written (see DownloadWithDiscoveryAsync).
        if (!_localFilesOnly)
            Directory.CreateDirectory(modelDir);
        var snapshotDir = target.SnapshotDir;
        var blobIds = listing?.BlobIds ?? new Dictionary<string, string>(StringComparer.Ordinal);

        // A file the listing does not have is not downloaded (or fails), so it adds nothing; without a listing or
        // manifest entry its size is unknown and the overall byte figures stay null.
        var bytes = new OverallBytes(fileList.Select(f =>
            ExpectedOnDisk(f) ?? ListedAt(subfolder, f) ?? ListedAt(null, f) ?? (listing is not null ? 0L : (long?)null)));

        foreach (var file in fileList)
        {
            fileIndex++;
            var localPath = Path.Combine(modelDir, file);
            if (!IsUsableCachedFile(localPath, ExpectedOnDisk(file), repoId)
                && !(target.Commit is null && TryAdoptSiblingCopy(localPath, ExpectedOnDisk(file), snapshotDir, repoId)))
            {
                if (_localFilesOnly)
                {
                    if (IsCriticalFile(file))
                        throw NotCached(repoId, file, modelDir);

                    Trace.TraceWarning(
                        $"[HuggingFaceDownloader] Optional file '{file}' for '{repoId}' is not in the local cache " +
                        "and downloads are disabled; skipping it.");
                    continue;
                }

                if (KnownAbsent(file))
                {
                    absent.Add(file);
                    Trace.TraceInformation(
                        $"[HuggingFaceDownloader] Optional file '{file}' is not in repository '{repoId}'; not requesting it.");
                    continue;
                }

                var wrappedProgress = WrapProgress(progress, fileIndex, totalFileCount, bytes);

                bool downloaded;
                try
                {
                    downloaded = await TryDownloadFileWithFallbackAsync(
                        repoId, file, localPath, revision, subfolder,
                        expectedInSubfolder: ListedAt(subfolder, file), expectedInRoot: ListedAt(null, file),
                        wrappedProgress, target, blobIds, cancellationToken);
                }
                catch (Exception ex) when (ResumableFileDownload.IsNetworkFailure(ex, cancellationToken))
                {
                    // The hub cannot be reached. A required file the cache lacks cannot be had; an optional one is
                    // skipped when the model's required files are all cached — the cached model is used, as
                    // huggingface_hub does. Not recorded as absent: the repository may well have it.
                    if (IsCriticalFile(file))
                        throw Unreachable(repoId, file, modelDir, ex);
                    if (fileList.Where(IsCriticalFile).FirstOrDefault(f => !IsCached(f)) is { } missing)
                        throw Unreachable(repoId, missing, modelDir, ex);

                    Trace.TraceWarning(
                        $"[HuggingFaceDownloader] Could not fetch optional file '{file}' of '{repoId}' ({ex.GetType().Name}: {ex.Message}); " +
                        "the model's required files are cached, so it is used without it.");
                    continue;
                }

                if (!downloaded)
                {
                    var location = string.IsNullOrEmpty(subfolder) ? "root" : $"'{subfolder}/' and root";
                    if (IsCriticalFile(file))
                    {
                        throw new ModelDownloadException(
                            $"Required file '{file}' not found in repository '{repoId}' (searched in {location}).",
                            repoId);
                    }

                    // Non-critical (a tokenizer asset another tokenizer family uses, an external data
                    // file a single-file model does not have): its absence is the normal case for most
                    // models, so it is recorded at Information for cache diagnostics. Whether a file is
                    // actually required is the tokenizer factory's call, and it throws when one is.
                    Trace.TraceInformation(
                        $"[HuggingFaceDownloader] Optional file '{file}' not present for '{repoId}' (searched in {location}).");
                    absent.Add(file);
                    continue;
                }
            }

            // Downloaded or found in the cache, the file is in place: its one Complete report, under the name its
            // download and its load are reported by (the path within the repository).
            WrapProgress(progress, fileIndex, totalFileCount, bytes)?.Report(DownloadProgress.FileInPlace(CacheManager.ReportedFileName(localPath), localPath));
        }

        if (_localFilesOnly)
            return modelDir;

        // Write manifest from the requested files that exist, at the length the repository listed
        // (or the manifest already held). When neither was available the entry records the disk and the
        // manifest stays version 1, so the next load verifies against the listing. A listing that could not be
        // fetched verifies nothing.
        var verified = listing is { Sizes.Count: > 0 } || manifest.Sizes.Count > 0;
        var downloadedFiles = fileList
            .Select(file =>
            {
                var filePath = Path.Combine(modelDir, file);
                return new ManifestFileEntry
                {
                    Path = file,
                    Size = CacheManager.ContentExists(filePath) ? ExpectedOnDisk(file) ?? CacheManager.GetContentLength(filePath) : 0
                };
            })
            .Where(e => e.Size > 0)
            .ToList();

        var downloadedManifest = new DownloadManifest
        {
            Version = verified ? DownloadManifest.VerifiedVersion : 1,
            RepoId = repoId,
            Revision = revision,
            Files = downloadedFiles,
            AbsentFiles = absent
        };
        await WriteManifestAsync(target, revision, modelDir, subfolder, downloadedManifest);

        return modelDir;
    }

    /// <summary>
    /// Where a download writes: a snapshot directory, and the commit it holds when it is written in the hub layout
    /// (blobs, links, refs) — <see langword="null"/> for <c>snapshots/{revision}</c>, the layout of earlier versions.
    /// </summary>
    private readonly record struct WriteTarget(string RepoDir, string SnapshotDir, string? Commit);

    /// <summary>
    /// The snapshot this library already has for <paramref name="revision"/> (see
    /// <see cref="CacheManager.FindOwnSnapshot"/>), else <c>snapshots/{revision}</c>. Makes no request.
    /// </summary>
    private WriteTarget OwnSnapshotTarget(string repoId, string revision)
    {
        var repoDir = CacheManager.GetRepositoryDirectory(_cacheDir, repoId);
        var named = CacheManager.GetModelDirectory(_cacheDir, repoId, revision);
        if (HubCache.IsFullCommitId(revision))
            return new WriteTarget(repoDir, named, revision);

        var own = CacheManager.FindOwnSnapshot(_cacheDir, repoId, revision);
        return own is null || SamePath(own, named)
            ? new WriteTarget(repoDir, named, null)
            : new WriteTarget(repoDir, own, Path.GetFileName(Path.TrimEndingDirectorySeparator(own)));
    }

    /// <summary>
    /// The snapshot a download that must fetch files writes to: the snapshot of the commit <paramref name="revision"/>
    /// resolves to, in the hub layout. A <c>snapshots/{revision}</c> directory an earlier version wrote stays the
    /// target (its files are not moved), and when the commit cannot be resolved <paramref name="current"/> is kept —
    /// <c>snapshots/{revision}</c>, as before, unless this library already has a commit snapshot for the revision.
    /// </summary>
    private async Task<WriteTarget> ResolveWriteTargetAsync(
        string repoId, string revision, WriteTarget current, CancellationToken cancellationToken)
    {
        if (current.Commit is not null && HubCache.IsFullCommitId(revision))
            return current;
        if (current.Commit is null && Directory.Exists(current.SnapshotDir))
            return current;

        var commit = await HubCache.TryResolveCommitAsync(_httpClient, repoId, revision, cancellationToken);
        return commit is null
            ? current
            : new WriteTarget(current.RepoDir, CacheManager.GetModelDirectory(_cacheDir, repoId, commit), commit);
    }

    /// <summary>
    /// Whether <paramref name="file"/> in <paramref name="directory"/> would have to be fetched: it is not cached at
    /// the expected length and (in the layout of earlier versions) no sibling copy can be adopted. Changes nothing.
    /// </summary>
    private static bool NeedsFetch(WriteTarget target, string directory, string file, long? expectedSize)
    {
        var path = Path.Combine(directory, file.Replace('/', Path.DirectorySeparatorChar));
        if (CacheManager.IsCachedFile(path) && (expectedSize is not { } expected || CacheManager.GetContentLength(path) == expected))
            return false;

        return target.Commit is not null || FindSiblingCopy(path, expectedSize, target.SnapshotDir) is null;
    }

    /// <summary>What a verified manifest says: the listed length of each file, and the requested files the repository lacks.</summary>
    private sealed record ManifestRecord(Dictionary<string, long> Sizes, HashSet<string> Absent);

    private static async Task<ManifestRecord> ReadManifestAsync(string modelDir)
    {
        var manifest = await DownloadManifest.ReadAsync(modelDir);
        return manifest is { Version: >= DownloadManifest.VerifiedVersion }
            ? new ManifestRecord(
                manifest.Files.Where(f => f.Size > 0).ToDictionary(f => f.Path, f => f.Size, StringComparer.Ordinal),
                new HashSet<string>(manifest.AbsentFiles ?? [], StringComparer.Ordinal))
            : new ManifestRecord(new Dictionary<string, long>(StringComparer.Ordinal), new HashSet<string>(StringComparer.Ordinal));
    }

    /// <summary>
    /// Writes the manifest: for a hub-layout snapshot to the repository's private directory, with
    /// <c>refs/{revision}</c> naming the commit; for <c>snapshots/{revision}</c> inside the directory, as before.
    /// </summary>
    private static async Task WriteManifestAsync(
        WriteTarget target, string revision, string modelDir, string? subfolder, DownloadManifest manifest)
    {
        if (target.Commit is null)
        {
            await DownloadManifest.WriteAsync(modelDir, manifest);
            return;
        }

        await DownloadManifest.WriteForSnapshotAsync(target.RepoDir, target.SnapshotDir, subfolder, manifest);
        HubCache.WriteRef(target.RepoDir, revision, target.Commit);
    }

    private static bool SamePath(string a, string b) =>
        string.Equals(
            Path.TrimEndingDirectorySeparator(Path.GetFullPath(a)),
            Path.TrimEndingDirectorySeparator(Path.GetFullPath(b)),
            StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// A cached file is usable when it holds real content and — when the repository listing or a verified
    /// manifest says how long it must be — is exactly that long. A final file of any other length has no
    /// known provenance (an interrupted copy, another revision, a rename that clobbered a complete file),
    /// so it is not a prefix to resume from: only a ".part" is. It is deleted so the download starts over.
    /// With local files only nothing is deleted; the file is simply not cached.
    /// </summary>
    /// <summary>
    /// Before a file is downloaded to <paramref name="localPath"/>, looks for the same file elsewhere in
    /// the same snapshot — at the root when the target is in a subfolder, in an immediate subfolder when
    /// the target is at the root — and moves it there when it is a real file of the listed length.
    /// </summary>
    /// <remarks>
    /// 0.63.0 moved a subfolder's files from the snapshot root into the subfolder, and the new path
    /// looked in one place only: every existing cache downloaded the model again (about 1 GB for the
    /// default embedder) and kept both copies. A repository loaded once by alias (files under its
    /// subfolder) and once by id (repository layout) produced the same pair the other way round. A
    /// move keeps one copy and costs no request. Nothing is moved in read-only mode, and a copy whose
    /// length differs from the listing is left where it is — it is not the file the repository lists.
    /// Only the layout of earlier versions (<c>snapshots/{revision}</c>) is adopted from: in the hub layout the two
    /// locations are two repository files, and the same content is already shared through one blob.
    /// </remarks>
    private bool TryAdoptSiblingCopy(string localPath, long? expectedSize, string snapshotDir, string repoId)
    {
        if (_localFilesOnly || File.Exists(localPath))
            return false;

        if (FindSiblingCopy(localPath, expectedSize, snapshotDir) is not { } candidate)
            return false;

        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(localPath)!);
            File.Move(candidate, localPath);
            Trace.TraceInformation(
                $"[HuggingFaceDownloader] Adopted '{candidate}' as '{localPath}' for '{repoId}' instead of downloading it again.");
            return true;
        }
        catch (IOException ex)
        {
            Trace.TraceWarning($"[HuggingFaceDownloader] Could not move '{candidate}' to '{localPath}': {ex.Message}");
            return false;
        }
    }

    /// <summary>
    /// The copy <see cref="TryAdoptSiblingCopy"/> would move to <paramref name="localPath"/>, or
    /// <see langword="null"/>. Changes nothing. A link is never a candidate: moving a relative link to another depth
    /// would break it.
    /// </summary>
    private static string? FindSiblingCopy(string localPath, long? expectedSize, string snapshotDir)
    {
        var fileName = Path.GetFileName(localPath);
        var targetDir = Path.GetDirectoryName(localPath)!;
        var root = Path.TrimEndingDirectorySeparator(Path.GetFullPath(snapshotDir));
        var targetIsRoot = string.Equals(Path.TrimEndingDirectorySeparator(Path.GetFullPath(targetDir)), root, StringComparison.OrdinalIgnoreCase);

        IEnumerable<string> candidates = targetIsRoot
            ? Directory.Exists(root)
                ? Directory.EnumerateDirectories(root).Select(d => Path.Combine(d, fileName))
                : []
            : [Path.Combine(root, fileName)];

        foreach (var candidate in candidates)
        {
            if (!CacheManager.IsCachedFile(candidate) || new FileInfo(candidate).LinkTarget is not null)
                continue;
            if (expectedSize is { } expected && CacheManager.GetContentLength(candidate) != expected)
                continue;

            return candidate;
        }

        return null;
    }

    /// <summary>
    /// The directory, in a snapshot another tool wrote for <paramref name="revision"/> (the commit its
    /// <c>refs/</c> entry names, see <see cref="CacheManager.GetSnapshotDirectories"/>), that holds every one of
    /// <paramref name="files"/> with real content and, where <paramref name="expectedSize"/> knows it, at that
    /// length; <see langword="null"/> when there is none. Nothing in such a snapshot is moved, deleted or written.
    /// </summary>
    private string? TryFindForeignSnapshot(
        string repoId, string revision, string? subfolder, List<string> files, Func<string, long?> expectedSize)
    {
        if (files.Count == 0)
            return null;

        foreach (var snapshot in CacheManager.GetSnapshotDirectories(_cacheDir, repoId, revision))
        {
            if (!CacheManager.IsForeignSnapshot(_cacheDir, repoId, revision, snapshot))
                continue;

            var directory = CacheManager.GetSubfolderDirectory(snapshot, subfolder);
            if (files.All(file => ResumableFileDownload.IsUsableCachedFile(
                    Path.Combine(directory, file.Replace('/', Path.DirectorySeparatorChar)), expectedSize(file), readOnly: true)))
            {
                Trace.TraceInformation(
                    $"[HuggingFaceDownloader] '{repoId}' ({revision}) is in the cache at '{directory}'; nothing to download.");
                return directory;
            }
        }

        return null;
    }

    private bool IsUsableCachedFile(string localPath, long? expectedSize, string repoId)
    {
        if (!CacheManager.IsCachedFile(localPath) || expectedSize is not { } expected)
            return ResumableFileDownload.IsUsableCachedFile(localPath, expectedSize, readOnly: _localFilesOnly);

        var actual = CacheManager.GetContentLength(localPath);
        if (actual == expected)
            return true;

        Trace.TraceWarning(
            $"[HuggingFaceDownloader] '{localPath}' of '{repoId}' is {actual} bytes but the repository lists {expected}; " +
            (_localFilesOnly ? "treating it as not cached." : "discarding it and downloading again."));
        return ResumableFileDownload.IsUsableCachedFile(localPath, expectedSize, readOnly: _localFilesOnly);
    }

    /// <summary>What the repository listing says about its files, keyed by repository path.</summary>
    /// <param name="Sizes">The byte length of every file with a known length.</param>
    /// <param name="BlobIds">The hub-cache blob id of every file (see <see cref="HubCache.BlobIdsOf"/>).</param>
    /// <param name="Paths">Every file the repository has, empty files included; empty when the listing could not be fetched.</param>
    private sealed record RepositoryListing(
        IReadOnlyDictionary<string, long> Sizes, IReadOnlyDictionary<string, string> BlobIds, IReadOnlySet<string> Paths);

    /// <summary>
    /// The byte length and blob id of every file the repository lists. Empty when the listing cannot be
    /// fetched — the download then proceeds as before, checked against the server's own content length only,
    /// and writes no blobs. Never an older cached list standing in for an unreachable hub: what this listing
    /// lacks is recorded as absent from the repository.
    /// </summary>
    private async Task<RepositoryListing> TryListRepositoryAsync(
        string repoId, string revision, CancellationToken cancellationToken)
    {
        try
        {
            using var discoveryService = CreateDiscoveryService();
            var files = await discoveryService.ListRepositoryFilesCoreAsync(repoId, revision, cancellationToken);
            var sizes = files
                .Where(f => f.IsFile && f.Size > 0)
                .GroupBy(f => f.Path, StringComparer.Ordinal)
                .ToDictionary(g => g.Key, g => g.First().Size, StringComparer.Ordinal);
            var paths = files.Where(f => f.IsFile).Select(f => f.Path).ToHashSet(StringComparer.Ordinal);
            return new RepositoryListing(sizes, HubCache.BlobIdsOf(files), paths);
        }
        catch (Exception ex) when (ex is HttpRequestException or ModelNotFoundException or IOException
                                      or InvalidOperationException or UnauthorizedAccessException
                                   || ResumableFileDownload.IsNetworkFailure(ex, cancellationToken))
        {
            Trace.TraceWarning(
                $"[HuggingFaceDownloader] Could not list '{repoId}' ({ex.GetType().Name}: {ex.Message}); " +
                "file lengths are unknown for this download.");
            return new RepositoryListing(
                new Dictionary<string, long>(StringComparer.Ordinal), new Dictionary<string, string>(StringComparer.Ordinal),
                new HashSet<string>(StringComparer.Ordinal));
        }
    }

    /// <summary>
    /// The failure of a download the network could not serve: the file is not in the cache and the hub cannot be
    /// reached. Says what to do next.
    /// </summary>
    private static ModelHostUnreachableException Unreachable(string repoId, string file, string directory, Exception inner)
    {
        // The shared download already typed the failure; say it once, with the Hub's advice, over the network error.
        if (inner is ModelHostUnreachableException { InnerException: { } network })
            inner = network;
        var host = HubEndpoint.Host;
        return new($"Could not download '{file}' of model '{repoId}': the model host {host} could not be reached ({inner.Message}) " +
            $"and the file is not in the local cache ({directory}). If this network cannot reach {host}, set {HubEndpoint.EnvironmentVariable} " +
            "to a mirror or an internal hub it can reach. Otherwise load the model once with network access to cache it; if it is " +
            "already cached in another directory, point the cache directory there and load with downloads disabled " +
            "(DisableAutoDownload, or a downloader created with localFilesOnly).",
            repoId, host, inner);
    }

    /// <summary>
    /// Attempts to download a file, with fallback to root directory for tokenizer files.
    /// </summary>
    /// <returns>True if the file was downloaded successfully, false if not found.</returns>
    private async Task<bool> TryDownloadFileWithFallbackAsync(
        string repoId,
        string filename,
        string localPath,
        string revision,
        string? subfolder,
        long? expectedInSubfolder,
        long? expectedInRoot,
        IProgress<DownloadProgress>? progress,
        WriteTarget target,
        IReadOnlyDictionary<string, string> blobIds,
        CancellationToken cancellationToken)
    {
        // First, try downloading from the specified location (subfolder or root)
        try
        {
            await DownloadFileWithRetryAsync(
                repoId, filename, localPath, revision, subfolder,
                string.IsNullOrEmpty(subfolder) ? expectedInRoot : expectedInSubfolder,
                progress, target, blobIds, cancellationToken);
            return true;
        }
        catch (HttpRequestException ex) when (ex.StatusCode == HttpStatusCode.NotFound)
        {
            // If subfolder is specified and this is a tokenizer/config file, try root
            if (!string.IsNullOrEmpty(subfolder) && IsTokenizerOrConfigFile(filename))
            {
                try
                {
                    await DownloadFileWithRetryAsync(
                        repoId, filename, localPath, revision, subfolder: null, expectedInRoot,
                        progress, target, blobIds, cancellationToken);
                    return true;
                }
                catch (HttpRequestException rootEx) when (rootEx.StatusCode == HttpStatusCode.NotFound)
                {
                    // Not found in root either
                    return false;
                }
            }

            // Not found and no fallback applicable
            return false;
        }
    }

    /// <summary>
    /// Downloads a file with retry on transient failures, resuming a body that ended early — the shared
    /// <see cref="ResumableFileDownload"/> rules, with this source's own checks: the resolve URL and the
    /// Git LFS pointer test. In the hub layout the file is fetched at the target's commit into its blob and
    /// linked (or moved) to <paramref name="destinationPath"/> (see <see cref="HubCache.DownloadAsync"/>).
    /// </summary>
    private Task DownloadFileWithRetryAsync(
        string repoId,
        string filename,
        string destinationPath,
        string revision,
        string? subfolder,
        long? expectedSize,
        IProgress<DownloadProgress>? progress,
        WriteTarget target,
        IReadOnlyDictionary<string, string> blobIds,
        CancellationToken cancellationToken)
    {
        var repoPath = string.IsNullOrEmpty(subfolder) ? filename : $"{subfolder}/{filename}";
        if (target.Commit is not { } commit)
        {
            return ResumableFileDownload.DownloadAsync(
                _httpClient,
                BuildRequest(repoId, filename, destinationPath, revision, subfolder, expectedSize, progress) with
                {
                    ExpectedDigest = ContentDigest.Sha256(blobIds.GetValueOrDefault(repoPath)),
                },
                cancellationToken);
        }

        return HubCache.DownloadAsync(
            _httpClient, target.RepoDir, destinationPath, blobIds.GetValueOrDefault(repoPath), expectedSize,
            destination => BuildRequest(repoId, filename, destination, commit, subfolder, expectedSize, progress),
            cancellationToken);
    }

    /// <summary>
    /// Downloads a single file with resume support — one attempt, no retry.
    /// </summary>
    public Task DownloadFileAsync(
        string repoId,
        string filename,
        string destinationPath,
        string revision = "main",
        string? subfolder = null,
        IProgress<DownloadProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(repoId);
        ArgumentException.ThrowIfNullOrWhiteSpace(filename);
        ArgumentException.ThrowIfNullOrWhiteSpace(destinationPath);

        // This method always goes to the network; with local files only there is nothing it may do.
        if (_localFilesOnly)
            throw NotCached(repoId, filename, Path.GetDirectoryName(destinationPath) ?? destinationPath);

        return ResumableFileDownload.AttemptAsync(_httpClient, BuildRequest(repoId, filename, destinationPath, revision, subfolder, expectedSize: null, progress), cancellationToken);
    }

    private static ResumableFileDownload.Request BuildRequest(
        string repoId, string filename, string destinationPath, string revision, string? subfolder, long? expectedSize, IProgress<DownloadProgress>? progress)
    {
        // Build URL using resolve endpoint (handles LFS automatically)
        var filePath = string.IsNullOrEmpty(subfolder) ? filename : $"{subfolder}/{filename}";
        return new ResumableFileDownload.Request
        {
            Url = $"{HubEndpoint.BaseUrl}/{repoId}/resolve/{revision}/{filePath}",
            DestinationPath = destinationPath,
            FileName = filePath,
            ModelId = repoId,
            ExpectedSize = expectedSize,
            MaxRetries = MaxRetries,
            Progress = progress,
            InspectResponse = async (response, ct) =>
            {
                // Check if this is an LFS pointer (small file masquerading as a large binary asset).
                // Applies to ONNX model files AND SentencePiece protobufs (.spm / .bpe.model / .model),
                // both of which are stored in LFS on HuggingFace and would render the model unusable
                // if the resolve endpoint returns a pointer instead of the actual binary.
                var contentLength = response.Content.Headers.ContentLength ?? 0;
                if (contentLength < 1024 && IsLfsBinaryAsset(filename))
                {
                    var content = await response.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
                    if (content.StartsWith("version https://git-lfs.github.com/spec/v1", StringComparison.Ordinal))
                    {
                        throw new ModelDownloadException(
                            $"Received LFS pointer for '{filename}'. This may indicate a network or redirect issue.",
                            repoId);
                    }
                }
            },
        };
    }

    /// <summary>
    /// Wraps a progress reporter to include multi-file context (file index and total count, and the bytes done
    /// across the whole download when every file's size is known).
    /// </summary>
    private static MultiFileProgress? WrapProgress(
        IProgress<DownloadProgress>? progress, int currentFileIndex, int totalFileCount, OverallBytes bytes)
    {
        if (progress is null)
            return null;

        return new MultiFileProgress(progress, currentFileIndex, totalFileCount, bytes.Before(currentFileIndex), bytes.Total);
    }

    /// <summary>The Complete report of each file of <paramref name="files"/> that <paramref name="directory"/> holds.</summary>
    private static void ReportInPlace(
        IProgress<DownloadProgress>? progress, string directory, List<string> files, OverallBytes bytes)
    {
        for (var i = 0; i < files.Count; i++)
        {
            var path = Path.Combine(directory, files[i].Replace('/', Path.DirectorySeparatorChar));
            if (CacheManager.ContentExists(path))
                WrapProgress(progress, i + 1, files.Count, bytes)?.Report(DownloadProgress.FileInPlace(CacheManager.ReportedFileName(path), path));
        }
    }

    internal sealed class MultiFileProgress(
        IProgress<DownloadProgress> inner, int currentFileIndex, int totalFileCount, long? bytesBefore, long? overallTotal)
        : IProgress<DownloadProgress>
    {
        public void Report(DownloadProgress value)
        {
            var overallDone = bytesBefore + value.BytesDownloaded;

            inner.Report(value with
            {
                CurrentFileIndex = currentFileIndex,
                TotalFileCount = totalFileCount,
                OverallBytesDownloaded = overallDone,
                OverallTotalBytes = overallTotal,
                // Across several files the time left is the whole download's, not the current file's — the last
                // small file of a model would otherwise promise seconds for minutes of work.
                EstimatedRemaining = value.BytesPerSecond is > 0 && overallTotal is { } total && overallDone is { } done && total > done
                    ? TimeSpan.FromSeconds((total - done) / value.BytesPerSecond.Value)
                    : value.EstimatedRemaining
            });
        }
    }

    /// <summary>
    /// Sizes of the files of one multi-file download, in download order. <see cref="Total"/> and
    /// <see cref="Before"/> are <c>null</c> as soon as one size is unknown — a partial sum would report a percentage
    /// that jumps backwards when the unknown file starts.
    /// </summary>
    internal sealed class OverallBytes
    {
        private readonly long?[] _sizes;

        public OverallBytes(IEnumerable<long?> sizes)
        {
            _sizes = sizes.ToArray();
            Total = _sizes.All(s => s.HasValue) ? _sizes.Sum(s => s!.Value) : null;
        }

        public long? Total { get; }

        /// <summary>Bytes of the files before the 1-based <paramref name="fileIndex"/>.</summary>
        public long? Before(int fileIndex) =>
            Total is null ? null : _sizes.Take(Math.Max(0, fileIndex - 1)).Sum(s => s!.Value);    }

    private ModelDiscoveryService CreateDiscoveryService() =>
        _discoveryHandler is null
            ? new ModelDiscoveryService(_cacheDir) { LocalFilesOnly = _localFilesOnly }
            : new ModelDiscoveryService(_cacheDir, hfToken: null, _discoveryHandler) { LocalFilesOnly = _localFilesOnly };

    private static ModelNotFoundException NotCached(string repoId, string file, string directory) =>
        new($"'{file}' of model '{repoId}' is not in the local cache ({directory}) and downloads are disabled.", repoId);

    internal static IEnumerable<string> GetDefaultModelFiles()
    {
        return
        [
            "model.onnx",
            // External-weight companions. Models whose ONNX graph stores weights in an
            // external data file (e.g. BAAI/bge-m3 — the 'default'/'quality' embedder
            // alias) ship model.onnx as a small graph shell; without the companion the
            // session crashes at init ("file_size: ... model.onnx_data"). Both naming
            // conventions exist on HF. Repos without one simply skip it (non-critical
            // → Trace warning only). Chunked variants (model.onnx_data_0…) are not
            // covered here — the discovery path (DownloadWithDiscoveryAsync) owns those.
            "model.onnx_data",
            "model.onnx.data",
            "config.json",
            "vocab.txt",
            "vocab.json",
            "merges.txt",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "sentencepiece.bpe.model",
            // sentence-transformers' own settings (max_seq_length). Optional: most repos lack it.
            "sentence_bert_config.json"
        ];
    }

    private static bool IsCriticalFile(string filename)
    {
        // ONNX model files are critical
        return filename.EndsWith(".onnx", StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>
    /// Returns true for files that are stored as Git LFS binary assets on HuggingFace and
    /// must therefore be guarded against pointer-file responses (small text content).
    /// </summary>
    private static bool IsLfsBinaryAsset(string filename)
    {
        return filename.EndsWith(".onnx", StringComparison.OrdinalIgnoreCase) ||
               filename.EndsWith(".onnx_data", StringComparison.OrdinalIgnoreCase) ||
               filename.EndsWith(".spm", StringComparison.OrdinalIgnoreCase) ||
               filename.EndsWith(".bpe.model", StringComparison.OrdinalIgnoreCase) ||
               filename.Equals("sentencepiece.bpe.model", StringComparison.OrdinalIgnoreCase) ||
               filename.Equals("tokenizer.model", StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>
    /// Checks if a file is a tokenizer or config file that may be located in the root
    /// even when the model files are in a subfolder.
    /// </summary>
    private static bool IsTokenizerOrConfigFile(string filename)
    {
        return filename.Equals("vocab.txt", StringComparison.OrdinalIgnoreCase) ||
               filename.Equals("vocab.json", StringComparison.OrdinalIgnoreCase) ||
               filename.Equals("merges.txt", StringComparison.OrdinalIgnoreCase) ||
               filename.Equals("tokenizer.json", StringComparison.OrdinalIgnoreCase) ||
               filename.Equals("tokenizer_config.json", StringComparison.OrdinalIgnoreCase) ||
               filename.Equals("special_tokens_map.json", StringComparison.OrdinalIgnoreCase) ||
               filename.Equals("config.json", StringComparison.OrdinalIgnoreCase) ||
               filename.Equals("sentence_bert_config.json", StringComparison.OrdinalIgnoreCase) ||
               filename.Equals("sentencepiece.bpe.model", StringComparison.OrdinalIgnoreCase);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _httpClient.Dispose();
        _disposed = true;
    }
}
