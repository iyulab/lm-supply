using System.Diagnostics;
using System.IO.Compression;
using LMSupply.Download;
using LMSupply.Exceptions;

namespace LMSupply.Runtime;

/// <summary>
/// Downloads ONNX Runtime packages from NuGet.org and extracts native binaries.
/// Implements LMSupply's on-demand philosophy: binaries are downloaded only when first needed.
/// Supports both standard ONNX Runtime and ONNX Runtime GenAI packages.
/// </summary>
public sealed class OnnxNuGetDownloader : IDisposable
{
    private readonly HttpClient _httpClient;
    private readonly NuGetPackageResolver _packageResolver;
    private readonly string _cacheDirectory;
    private readonly bool _ownsHttpClient;

    /// <summary>
    /// Process-wide gate around fetching a runtime into the cache. Loads that start together on a cold cache (an image
    /// generator creating its sessions in parallel, an application loading two models with Task.WhenAll) converge on
    /// one download: the first fetches, the others wait and then find it in the cache. It is taken only on a cache
    /// miss, so it is contended only during the one-time provisioning window — the same reasoning as the llama-server
    /// downloader's CUDA runtime gate.
    /// </summary>
    private static readonly SemaphoreSlim s_provisionGate = new(1, 1);

    public OnnxNuGetDownloader() : this(null)
    {
    }

    public OnnxNuGetDownloader(string? cacheDirectory)
        : this(cacheDirectory, handler: null)
    {
    }

    /// <summary>Test seam: the same downloader over a caller-supplied transport.</summary>
    internal OnnxNuGetDownloader(string? cacheDirectory, HttpMessageHandler? handler)
    {
        _cacheDirectory = cacheDirectory ?? LMSupplyCachePaths.GetRuntimesDirectory();

        // Create HttpClient first, then wrap in try-catch to ensure cleanup on failure
        var httpClient = handler is null ? new HttpClient() : new HttpClient(handler);
        try
        {
            httpClient.DefaultRequestHeaders.Add("User-Agent", "LMSupply/1.0");
            _packageResolver = new NuGetPackageResolver(httpClient);
            _httpClient = httpClient;
            _ownsHttpClient = true;
        }
        catch
        {
            httpClient.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Downloads runtime binaries for the specified package type and provider.
    /// </summary>
    /// <param name="provider">The execution provider (cpu, cuda12, etc.).</param>
    /// <param name="platform">The target platform info.</param>
    /// <param name="version">Optional version. If null, uses the latest stable version.</param>
    /// <param name="progress">Optional progress reporter.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <param name="packageType">The package type: "onnxruntime" (default) or "onnxruntime-genai".</param>
    /// <returns>Path to the extracted native binaries directory.</returns>
    public async Task<string> DownloadAsync(
        string provider,
        PlatformInfo platform,
        string? version = null,
        IProgress<DownloadProgress>? progress = null,
        string packageType = RuntimePackageRegistry.PackageTypes.OnnxRuntime,
        CancellationToken cancellationToken = default)
    {
        progress = RuntimeDownloadProgress.Wrap(progress);

        // Get package configuration from registry
        var config = RuntimePackageRegistry.GetPackageConfig(
            packageType,
            provider,
            platform.RuntimeIdentifier);

        if (config is null)
        {
            throw new InvalidOperationException(
                $"No package configuration found for {packageType}/{provider}");
        }

        // The version to serve is the one the loaded managed assembly expects (verified against the feed,
        // falling back to the package line's latest when that exact number does not exist for it) or the
        // one the caller named. A cached binary of some OTHER version is only ever a stand-in for an
        // unreachable feed - never a substitute for a download that would succeed. Preferring "whatever
        // is cached" ran managed 1.30.0 on a native 1.24.4 for as long as the cache existed.
        string? requestedVersion = version ?? config.PinnedVersion;
        Exception? feedFailure = null;
        if (requestedVersion is null)
        {
            try
            {
                requestedVersion = await ResolveVersionAsync(config.PackageId, cancellationToken);
            }
            catch (Exception ex) when (IsFeedUnreachable(ex, cancellationToken))
            {
                feedFailure = ex;
            }
        }

        if (requestedVersion is not null)
        {
            var cachePath = GetCachePath(packageType, provider, requestedVersion, platform);
            if (Directory.Exists(cachePath) && IsValidCache(cachePath, config, platform))
            {
                Trace.TraceInformation($"[OnnxNuGetDownloader] Using cached binaries: {cachePath}");
                ReportCacheHit(progress, config.NativeLibraryName);
                return cachePath;
            }

            try
            {
                await s_provisionGate.WaitAsync(cancellationToken).ConfigureAwait(false);
                try
                {
                    // A caller that waited here usually finds the runtime the one before it fetched.
                    if (Directory.Exists(cachePath) && IsValidCache(cachePath, config, platform))
                    {
                        ReportCacheHit(progress, config.NativeLibraryName);
                        return cachePath;
                    }

                    return await DownloadAndExtractAsync(
                        config,
                        requestedVersion,
                        platform,
                        cachePath,
                        progress,
                        cancellationToken);
                }
                finally
                {
                    s_provisionGate.Release();
                }
            }
            catch (Exception ex) when (IsFeedUnreachable(ex, cancellationToken))
            {
                feedFailure = ex;
            }
        }

        // Feed unreachable: the newest cached version of this package is the only thing that can run.
        // Say so - a consumer that pinned a newer managed runtime is now on a different native.
        var existingCache = FindExistingCache(packageType, provider, platform, config);
        if (existingCache is not null)
        {
            var wanted = requestedVersion is null ? "the version the loaded runtime expects" : $"the requested {requestedVersion}";
            Trace.TraceWarning(
                $"[OnnxNuGetDownloader] Package feed unreachable ({feedFailure?.Message}); using cached {existingCache} instead of {wanted}. " +
                $"The managed and native ONNX Runtime versions may differ until the feed is reachable again.");
            ReportCacheHit(progress, config.NativeLibraryName);
            return existingCache;
        }

        // The feed host could not be reached at all: the same typed failure every model download raises, naming the
        // host, so a host can tell «this network cannot reach the source» from a feed that answered with an error.
        if (feedFailure is not null && ResumableFileDownload.IsNetworkFailure(feedFailure, cancellationToken))
        {
            var host = (feedFailure as ModelHostUnreachableException)?.Host ?? NuGetPackageResolver.FeedHost;
            throw new ModelHostUnreachableException(
                $"Cannot provision {config.PackageId}: the package feed host {host} could not be reached " +
                $"({(feedFailure as ModelHostUnreachableException)?.InnerException?.Message ?? feedFailure.Message}) and no cached version exists.",
                config.PackageId, host, feedFailure is ModelHostUnreachableException { InnerException: { } network } ? network : feedFailure);
        }

        throw new InvalidOperationException(
            $"Cannot provision {config.PackageId}: the package feed is unreachable ({feedFailure?.Message}) and no cached version exists.");
    }

    /// <summary>
    /// A lookup/download failure caused by the network or the feed, as opposed to a caller cancellation
    /// or a bug - the only failures a stale cached version is allowed to paper over.
    /// </summary>
    private static bool IsFeedUnreachable(Exception ex, CancellationToken cancellationToken)
        => !cancellationToken.IsCancellationRequested
           && ex is HttpRequestException or TaskCanceledException or System.Net.Sockets.SocketException or IOException
               or ModelHostUnreachableException;

    /// <summary>
    /// Resolves the version to use, either from assembly or NuGet API.
    /// Validates that the version exists for the specific package before using it.
    /// </summary>
    private async Task<string> ResolveVersionAsync(
        string packageId,
        CancellationToken cancellationToken)
    {
        // First try to detect from loaded assembly
        var assemblyVersion = TryGetAssemblyVersion(packageId);
        if (!string.IsNullOrEmpty(assemblyVersion))
        {
            // Verify this version exists for the specific package
            // (e.g., a provider package on a different version line than base ONNX Runtime)
            var availableVersions = await _packageResolver.GetVersionsAsync(packageId, cancellationToken);
            if (availableVersions.Contains(assemblyVersion, StringComparer.OrdinalIgnoreCase))
            {
                Trace.TraceInformation($"[OnnxNuGetDownloader] Using assembly version: {assemblyVersion}");
                return assemblyVersion;
            }

            Trace.TraceInformation($"[OnnxNuGetDownloader] Assembly version {assemblyVersion} not found for {packageId}, falling back to latest");
        }

        // Get latest stable version from NuGet
        var latestVersion = await _packageResolver.GetLatestVersionAsync(
            packageId,
            includePrerelease: false,
            cancellationToken);

        if (string.IsNullOrEmpty(latestVersion))
        {
            throw new InvalidOperationException(
                $"Could not determine version for package {packageId}. " +
                "Please specify a version explicitly.");
        }

        Trace.TraceInformation($"[OnnxNuGetDownloader] Using latest NuGet version: {latestVersion}");
        return latestVersion;
    }

    /// <summary>
    /// Downloads a package and extracts native binaries.
    /// </summary>
    private async Task<string> DownloadAndExtractAsync(
        RuntimePackageRegistry.PackageConfig config,
        string version,
        PlatformInfo platform,
        string cachePath,
        IProgress<DownloadProgress>? progress,
        CancellationToken cancellationToken)
    {
        var downloadUrl = NuGetPackageResolver.GetPackageDownloadUrl(config.PackageId, version);

        var packageFile = $"{config.PackageId}.{version}.nupkg";
        progress?.Report(new DownloadProgress
        {
            FileName = packageFile,
            BytesDownloaded = 0,
            TotalBytes = 0,
            Phase = DownloadPhase.Preparing,
        });

        // Staged beside its final place, so the last step is a rename on the same volume: atomic, and possible at all
        // when the cache is on another drive than the system temp directory. A unique name keeps concurrent
        // processes (which the in-process gate cannot serialize) from colliding.
        var parentDir = Path.GetDirectoryName(cachePath)!;
        Directory.CreateDirectory(parentDir);
        SweepAbandonedStaging(parentDir, DateTime.UtcNow);
        var stagingDir = Path.Combine(parentDir, ".staging-" + Guid.NewGuid().ToString("N"));

        try
        {
            Directory.CreateDirectory(stagingDir);

            // Download .nupkg
            var nupkgPath = Path.Combine(stagingDir, $"{config.PackageId}.{version}.nupkg");
            var digest = await _packageResolver.TryGetPackageDigestAsync(config.PackageId, version, cancellationToken);
            await DownloadFileAsync(downloadUrl, nupkgPath, config.PackageId, digest, progress, cancellationToken);

            // Extract native binaries
            progress?.Report(new DownloadProgress
            {
                FileName = packageFile,
                BytesDownloaded = 0,
                TotalBytes = 0,
                Phase = DownloadPhase.Extracting,
            });

            var extractedPath = await ExtractNativeBinariesAsync(
                nupkgPath, platform, cancellationToken);

            if (extractedPath is null)
            {
                throw new InvalidOperationException(
                    $"No native binaries found for {platform.RuntimeIdentifier} in {config.PackageId}");
            }

            var published = PublishStagedRuntime(extractedPath, cachePath, dir => IsValidCache(dir, config, platform));

            progress?.Report(new DownloadProgress
            {
                FileName = packageFile,
                Phase = DownloadPhase.Complete,
            });

            return published;
        }
        finally
        {
            CleanupTempDirectory(stagingDir);
        }
    }

    /// <summary>
    /// Extracts native binaries from a .nupkg file for the specified platform.
    /// </summary>
    private static async Task<string?> ExtractNativeBinariesAsync(
        string nupkgPath,
        PlatformInfo platform,
        CancellationToken cancellationToken)
    {
        var tempExtract = Path.Combine(Path.GetDirectoryName(nupkgPath)!, "extracted");
        Directory.CreateDirectory(tempExtract);

        using var archive = ZipFile.OpenRead(nupkgPath);

        // NuGet package structure: runtimes/{rid}/native/
        var runtimeIdentifiers = GetRuntimeIdentifiers(platform);

        foreach (var rid in runtimeIdentifiers)
        {
            var nativePrefix = $"runtimes/{rid}/native/";

            var nativeEntries = archive.Entries
                .Where(e => e.FullName.StartsWith(nativePrefix, StringComparison.OrdinalIgnoreCase)
                            && !string.IsNullOrEmpty(e.Name))
                .ToList();

            if (nativeEntries.Count > 0)
            {
                var outputDir = Path.Combine(tempExtract, rid);
                Directory.CreateDirectory(outputDir);

                foreach (var entry in nativeEntries)
                {
                    var destPath = Path.Combine(outputDir, entry.Name);
                    entry.ExtractToFile(destPath, overwrite: true);

                    // Set executable permission on Unix
                    if (!platform.IsWindows)
                    {
                        await SetExecutableAsync(destPath, cancellationToken);
                    }
                }

                return outputDir;
            }
        }

        return null;
    }

    /// <summary>
    /// Gets runtime identifiers to search for in order of preference.
    /// </summary>
    private static string[] GetRuntimeIdentifiers(PlatformInfo platform)
    {
        var arch = platform.Architecture == System.Runtime.InteropServices.Architecture.Arm64 ? "arm64" : "x64";

        if (platform.IsWindows)
            return [$"win-{arch}", "win"];
        if (platform.IsLinux)
            return [$"linux-{arch}", "linux"];
        if (platform.IsMacOS)
            return [$"osx-{arch}", "osx"];

        return ["any"];
    }

    private string GetCachePath(string packageType, string provider, string version, PlatformInfo platform)
    {
        return Path.Combine(
            _cacheDirectory,
            packageType,
            provider.ToLowerInvariant(),
            version,
            platform.RuntimeIdentifier);
    }

    /// <summary>
    /// Scans for any existing valid cached version of the package, returning the newest one found.
    /// Used as a fallback when the requested version is not cached.
    /// </summary>
    /// <summary>
    /// The length of <paramref name="packageId"/> <paramref name="version"/>'s package as the feed states it, read without
    /// downloading it; null when the feed states none.
    /// </summary>
    /// <exception cref="HttpRequestException">The feed is unreachable or has no such package.</exception>
    internal async Task<long?> GetPackageBytesAsync(string packageId, string version, CancellationToken cancellationToken)
    {
        using var request = new HttpRequestMessage(HttpMethod.Head, NuGetPackageResolver.GetPackageDownloadUrl(packageId, version));
        using var response = await _httpClient.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancellationToken).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();
        return response.Content.Headers.ContentLength;
    }

    /// <summary>
    /// Finds a cached runtime without any network call. With <paramref name="version"/>, that version is preferred;
    /// unless <paramref name="exactOnly"/>, the newest cached version stands in when it is absent (or when no version
    /// is known). Returns null when nothing usable is cached.
    /// </summary>
    internal (string Path, string Version)? FindCached(
        string provider,
        PlatformInfo platform,
        string? version,
        string packageType = RuntimePackageRegistry.PackageTypes.OnnxRuntime,
        bool exactOnly = false)
    {
        var config = RuntimePackageRegistry.GetPackageConfig(packageType, provider, platform.RuntimeIdentifier);
        if (config is null)
            return null;

        if (version is not null)
        {
            var exact = GetCachePath(packageType, provider, version, platform);
            if (IsValidCache(exact, config, platform))
                return (exact, version);

            if (exactOnly)
                return null;
        }

        var newest = FindExistingCache(packageType, provider, platform, config);
        if (newest is null)
            return null;

        var newestVersion = Path.GetFileName(Path.GetDirectoryName(newest)!);
        if (version is not null)
        {
            Trace.TraceWarning(
                $"[OnnxNuGetDownloader] Downloads are disabled and {version} is not cached; using cached {newestVersion}. " +
                "The managed and native ONNX Runtime versions may differ.");
        }

        return (newest, newestVersion);
    }

    private string? FindExistingCache(
        string packageType,
        string provider,
        PlatformInfo platform,
        RuntimePackageRegistry.PackageConfig config)
    {
        var providerCacheDir = Path.Combine(_cacheDirectory, packageType, provider.ToLowerInvariant());
        if (!Directory.Exists(providerCacheDir))
            return null;

        // Prefer newest version - by version, not by string ("1.9.0" must not outrank "1.30.0").
        foreach (var versionDir in Directory.GetDirectories(providerCacheDir)
                     .OrderByDescending(dir => Version.TryParse(Path.GetFileName(dir), out var v) ? v : new Version(0, 0)))
        {
            var candidatePath = Path.Combine(versionDir, platform.RuntimeIdentifier);
            if (Directory.Exists(candidatePath) && IsValidCache(candidatePath, config, platform))
                return candidatePath;
        }

        return null;
    }

    private static bool IsValidCache(
        string path,
        RuntimePackageRegistry.PackageConfig config,
        PlatformInfo platform)
    {
        if (!Directory.Exists(path))
            return false;

        var expectedLib = RuntimePackageRegistry.GetNativeLibraryFileName(
            config.NativeLibraryName, platform);

        return Directory.EnumerateFiles(path, expectedLib + "*").Any();
    }

    // A package archive is only the archive at the length the feed announced and with the hash its catalog records; a body that ends early is
    // resumed from its ".part" rather than handed to the extractor as a corrupt zip.
    private Task DownloadFileAsync(
        string url,
        string destinationPath,
        string fileName,
        LMSupply.Download.ContentDigest? digest,
        IProgress<DownloadProgress>? progress,
        CancellationToken cancellationToken)
        => LMSupply.Download.ResumableFileDownload.DownloadAsync(_httpClient, new LMSupply.Download.ResumableFileDownload.Request
        {
            Url = url,
            DestinationPath = destinationPath,
            FileName = fileName,
            ExpectedDigest = digest,
            Progress = progress,
        }, cancellationToken);

    private static async Task SetExecutableAsync(string path, CancellationToken cancellationToken)
    {
        try
        {
            var process = Process.Start(new ProcessStartInfo
            {
                FileName = "chmod",
                Arguments = $"+x \"{path}\"",
                UseShellExecute = false,
                CreateNoWindow = true
            });

            if (process != null)
            {
                await process.WaitForExitAsync(cancellationToken);
            }
        }
        catch (Exception ex) when (ex is not OperationCanceledException || !cancellationToken.IsCancellationRequested)
        {
            Trace.TraceInformation($"[OnnxNuGetDownloader] dotnet command failed: {ex.Message}");
        }
    }

    private static string? TryGetAssemblyVersion(string packageId)
    {
        try
        {
            // Map package ID to assembly name
            var assemblyName = packageId.Replace(".ML.", ".ML.")
                .Replace("GenAI", "RuntimeGenAI");

            // Handle specific mappings
            if (packageId.Contains("OnnxRuntimeGenAI", StringComparison.OrdinalIgnoreCase))
            {
                assemblyName = "Microsoft.ML.OnnxRuntimeGenAI";
            }
            else if (packageId.Contains("OnnxRuntime", StringComparison.OrdinalIgnoreCase))
            {
                assemblyName = "Microsoft.ML.OnnxRuntime";
            }

            var assembly = AppDomain.CurrentDomain.GetAssemblies()
                .FirstOrDefault(a => a.GetName().Name?.Equals(assemblyName, StringComparison.OrdinalIgnoreCase) == true);

            if (assembly != null)
            {
                var infoAttr = assembly.GetCustomAttributes(typeof(System.Reflection.AssemblyInformationalVersionAttribute), false)
                    .OfType<System.Reflection.AssemblyInformationalVersionAttribute>()
                    .FirstOrDefault();

                if (infoAttr != null)
                {
                    var ver = infoAttr.InformationalVersion;
                    var plusIdx = ver.IndexOf('+');
                    if (plusIdx > 0)
                        ver = ver[..plusIdx];
                    if (!string.IsNullOrEmpty(ver) && ver != "0.0.0")
                        return ver;
                }

                var version = assembly.GetName().Version;
                if (version != null && version.Major > 0)
                {
                    return $"{version.Major}.{version.Minor}.{version.Build}";
                }
            }
        }
        catch (Exception ex)
        {
            Trace.TraceInformation($"[OnnxNuGetDownloader] Assembly version lookup failed: {ex.Message}");
        }

        return null;
    }

    // The runtime is already on disk: one Complete report names it, so a caller's progress view does not wait on it.
    internal static void ReportCacheHit(IProgress<DownloadProgress>? progress, string runtimeName)
    {
        progress?.Report(new DownloadProgress
        {
            FileName = runtimeName,
            Phase = DownloadPhase.Complete,
            Kind = DownloadKind.Runtime,
        });
    }

    /// <summary>
    /// Moves a fully extracted runtime into its cache directory. A valid runtime already there — another process
    /// finished first, and its native library may already be loaded — is kept as it is and the staged copy dropped;
    /// only a leftover that is not a valid runtime (an interrupted earlier attempt) is replaced.
    /// </summary>
    /// <returns><paramref name="cachePath"/>.</returns>
    internal static string PublishStagedRuntime(string stagedPath, string cachePath, Func<string, bool> isValid)
    {
        if (Directory.Exists(cachePath))
        {
            if (isValid(cachePath))
            {
                CleanupTempDirectory(stagedPath);
                return cachePath;
            }

            Directory.Delete(cachePath, recursive: true);
        }

        try
        {
            Directory.Move(stagedPath, cachePath);
        }
        catch (IOException) when (Directory.Exists(cachePath) && isValid(cachePath))
        {
            // Another process published between the check and the move.
            CleanupTempDirectory(stagedPath);
        }

        return cachePath;
    }

    /// <summary>How long a staging directory must be untouched before it is taken for abandoned.</summary>
    internal static readonly TimeSpan AbandonedStagingAge = TimeSpan.FromHours(24);

    /// <summary>
    /// Deletes the <c>.staging-*</c> directories beside the runtime cache that no download is writing any more. A
    /// process that ends while a background download runs (a short-lived program, a kill) never reaches the
    /// <c>finally</c> that removes its staging directory, and the half-fetched package stays in the cache for good.
    /// A directory counts as abandoned when nothing in it was written for <see cref="AbandonedStagingAge"/> — far
    /// longer than a live download goes without writing a byte — so a download of another process is left alone.
    /// </summary>
    internal static void SweepAbandonedStaging(string parentDir, DateTime utcNow)
    {
        try
        {
            foreach (var dir in Directory.EnumerateDirectories(parentDir, ".staging-*"))
            {
                var newest = Directory.EnumerateFileSystemEntries(dir, "*", SearchOption.AllDirectories)
                    .Select(File.GetLastWriteTimeUtc)
                    .Append(Directory.GetLastWriteTimeUtc(dir))
                    .Max();
                if (utcNow - newest >= AbandonedStagingAge)
                    CleanupTempDirectory(dir);
            }
        }
        catch (Exception ex)
        {
            // A sweep is housekeeping: a directory that cannot be listed or removed is tried again next time.
            Trace.TraceInformation($"[OnnxNuGetDownloader] Abandoned staging sweep failed: {ex.Message}");
        }
    }

    private static void CleanupTempDirectory(string tempDir)
    {
        try
        {
            if (Directory.Exists(tempDir))
            {
                Directory.Delete(tempDir, recursive: true);
            }
        }
        catch (Exception ex)
        {
            Trace.TraceInformation($"[OnnxNuGetDownloader] Temp directory cleanup failed: {ex.Message}");
        }
    }

    public void Dispose()
    {
        _packageResolver.Dispose();
        if (_ownsHttpClient)
        {
            _httpClient.Dispose();
        }
    }
}
