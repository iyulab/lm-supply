using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using LMSupply.Core.Download;
using LMSupply.Exceptions;

namespace LMSupply.Download;

/// <summary>
/// Downloads one file into place through a ".part" it owns, resuming an interrupted transfer with a range
/// request and treating the result as the file only when it is as long as the server announced and, when
/// known, as long as the repository listed and has the hash the source publishes for it. Every downloader in this library that writes a large binary
/// goes through here — the length check, the resume, and the rules for what escapes are made once.
/// </summary>
/// <remarks>
/// <para>
/// <b>Why the ".part" is opened before it is measured.</b> Its length is the resume offset, and a caller
/// that measured it while another was still writing would ask the server for a range it does not hold.
/// With <see cref="FileShare.None"/> the second caller waits in <see cref="FileIoRetry"/> instead and,
/// once it gets in, finds the finished file or an honest offset.
/// </para>
/// <para>
/// <b>Why a short final file is deleted rather than resumed.</b> A final file of an unexpected length has
/// no known provenance — an interrupted copy, another revision, a rename that clobbered a complete file —
/// so it is not a prefix; only a ".part" is. Appending the remainder after it would produce a file that
/// again passes every gate.
/// </para>
/// </remarks>
internal static class ResumableFileDownload
{
    private const int BufferSize = 81920;
    private const int MaxStalls = 3;

    // A resume that keeps making progress may take many attempts on a link that drops every few tens of
    // megabytes; this caps the total so a server that always answers with one short body cannot loop.
    private const int MaxResumeAttempts = 20;

    // One gate per destination path: same-process callers wanting the same file wait for one another
    // instead of racing for the ".part".
    private static readonly ConcurrentDictionary<string, SemaphoreSlim> s_fileGates = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>What one attempt needs to know about the file it is fetching.</summary>
    internal sealed record Request
    {
        /// <summary>The URL to GET.</summary>
        public required string Url { get; init; }

        /// <summary>Where the finished file goes; the ".part" lives beside it.</summary>
        public required string DestinationPath { get; init; }

        /// <summary>Name used in progress reports and messages (the repository path of the file).</summary>
        public required string FileName { get; init; }

        /// <summary>Identifies the model in exceptions.</summary>
        public string? ModelId { get; init; }

        /// <summary>
        /// The length the repository listed, when known. A cached final file of another length is not this
        /// file; a completed body of another length is a stale listing.
        /// </summary>
        public long? ExpectedSize { get; init; }

        /// <summary>
        /// The hash the source publishes for the file, when it does. The content is hashed as it arrives, the part held
        /// from an earlier attempt included; a file that does not have it is deleted and never put in place.
        /// </summary>
        public ContentDigest? ExpectedDigest { get; init; }

        /// <summary>
        /// Hash a file already in place before taking it for the finished download, instead of going by its length.
        /// For archives of programs; a model file of gigabytes is not read again for it.
        /// </summary>
        public bool VerifyExisting { get; init; }

        /// <summary>
        /// Runs after a successful response header set and before the body is read — the place for a
        /// source-specific check such as "is this a Git LFS pointer instead of the binary".
        /// </summary>
        public Func<HttpResponseMessage, CancellationToken, Task>? InspectResponse { get; init; }

        /// <summary>
        /// Whether a failed HTTP status is worth retrying. The default retries the statuses every source
        /// in this library treats as transient — a request timeout, a rate limit, and the gateway family —
        /// so a caller overrides it only to narrow or widen that set.
        /// </summary>
        public Func<HttpRequestException, bool> IsTransient { get; init; } = IsTransientStatus;

        /// <summary>The library-wide transient rule: 408, 429, 500, 502, 503, 504.</summary>
        public static bool IsTransientStatus(HttpRequestException ex) => ex.StatusCode is
            HttpStatusCode.RequestTimeout or
            HttpStatusCode.TooManyRequests or
            HttpStatusCode.InternalServerError or
            HttpStatusCode.BadGateway or
            HttpStatusCode.ServiceUnavailable or
            HttpStatusCode.GatewayTimeout;

        /// <summary>Total attempts for transient HTTP failures and timeouts.</summary>
        public int MaxRetries { get; init; } = 3;

        /// <summary>
        /// How many bytes are free for the file to be written into: given its directory, the free space of that
        /// directory's volume, or null when it cannot be told (then nothing is refused for want of room).
        /// </summary>
        public Func<string, long?> FreeBytes { get; init; } = DiskSpace.FreeBytes;

        public IProgress<DownloadProgress>? Progress { get; init; }
    }

    /// <summary>
    /// Whether <paramref name="exception"/> says the server could not be reached, rather than that it answered: a
    /// request that failed without an HTTP status (connection refused, name resolution, proxy, TLS), a body the
    /// connection dropped, or a timeout that is not the caller's own cancellation. A status answer (404, 403, 5xx)
    /// is not a network failure — the server is there and said something about the file.
    /// </summary>
    internal static bool IsNetworkFailure(Exception exception, CancellationToken cancellationToken) =>
        exception is ModelHostUnreachableException or HttpRequestException { StatusCode: null } or HttpIOException
        || (exception is OperationCanceledException && !cancellationToken.IsCancellationRequested);

    /// <summary>
    /// Downloads the file, retrying transient HTTP failures and resuming a body that ended early.
    /// Callers in the same process that want the same file wait here for one another; the one that
    /// arrives second finds the file complete and returns.
    /// </summary>
    public static async Task DownloadAsync(HttpClient httpClient, Request request, CancellationToken cancellationToken)
    {
        var gate = s_fileGates.GetOrAdd(Path.GetFullPath(request.DestinationPath), _ => new SemaphoreSlim(1, 1));
        await gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            if (await IsFinishedAsync(request, cancellationToken).ConfigureAwait(false))
                return;

            var tempPath = request.DestinationPath + ".part";
            var lastLength = PartLength(tempPath);
            var stalls = 0;
            var restarted = false;

            try
            {
                for (var attempt = 1; ; attempt++)
                {
                    try
                    {
                        await AttemptAsync(httpClient, request, cancellationToken).ConfigureAwait(false);
                        return;
                    }
                    catch (DownloadIntegrityException ex) when (ex.Resumed && !restarted)
                    {
                        // The ".part" may have been the start of another file (a revision that moved, a damaged disk
                        // write). It is gone; the whole file is fetched once before this is a failure.
                        Trace.TraceWarning($"[ResumableFileDownload] {ex.Message} Part of it came from an earlier attempt; downloading it again from the start.");
                        restarted = true;
                        lastLength = 0;
                        stalls = 0;
                        continue;
                    }
                    catch (HttpRequestException ex) when (request.IsTransient(ex) && attempt < request.MaxRetries)
                    {
                        // Exponential backoff below.
                    }
                    catch (TaskCanceledException) when (!cancellationToken.IsCancellationRequested && attempt < request.MaxRetries)
                    {
                        // Timeout, not user cancellation.
                    }
                    catch (IOException ex) when (DiskSpace.IsFull(ex))
                    {
                        // A full disk is not a stalled connection: the same write fails the same way until room is made, so
                        // retrying only delays the answer. The ".part" is kept as the resume point for when there is room.
                        var remaining = request.ExpectedSize is { } listed ? Math.Max(0, listed - PartLength(tempPath)) : (long?)null;
                        throw DiskSpace.Insufficient(request, remaining, ex);
                    }
                    catch (Exception ex) when (ex is IOException or TruncatedDownloadException)
                    {
                        // A body that ended early — EOF before the announced length, or a dropped connection —
                        // leaves a valid prefix in the ".part", and so does another process still writing it.
                        // Resuming that prefix is progress, so the budget counts stalls rather than attempts: an
                        // attempt after which the ".part" is no longer than before is a stall, and MaxStalls
                        // stalls in a row (or MaxResumeAttempts attempts overall) give up.
                        var length = PartLength(tempPath);
                        stalls = length > lastLength ? 0 : stalls + 1;
                        lastLength = length;
                        if (stalls >= MaxStalls || attempt >= MaxResumeAttempts)
                            throw;
                    }

                    var delay = TimeSpan.FromSeconds(Math.Pow(2, Math.Min(attempt, 4)));
                    await Task.Delay(delay, cancellationToken).ConfigureAwait(false);
                }
            }
            catch (Exception ex) when (ex is not ModelHostUnreachableException && IsNetworkFailure(ex, cancellationToken))
            {
                // Every download in this library comes through here — Hub files, GGUF models, llama-server builds —
                // so this is the one place a source that cannot be reached at all becomes a typed failure naming
                // the host, whichever host it is.
                throw HostUnreachable(request, ex);
            }
        }
        finally
        {
            gate.Release();
        }
    }

    /// <summary>
    /// The failure of a download whose source could not be reached at all (see <see cref="IsNetworkFailure"/>).
    /// </summary>
    internal static ModelHostUnreachableException HostUnreachable(Request request, Exception inner)
    {
        var host = Uri.TryCreate(request.Url, UriKind.Absolute, out var uri) ? uri.Host : request.Url;
        return new ModelHostUnreachableException(
            $"Could not download '{request.FileName}': the host {host} could not be reached ({inner.Message}).",
            request.ModelId, host, inner);
    }

    /// <summary>
    /// A file already in place is this file when it is as long as expected and holds real content. One of
    /// another length is deleted so the download starts over (see the class remarks); when
    /// <paramref name="readOnly"/> it is left alone and simply not counted as cached.
    /// </summary>
    public static bool IsUsableCachedFile(string path, long? expectedSize, bool readOnly = false)
    {
        if (!CacheManager.IsCachedFile(path))
            return false;
        if (expectedSize is not { } expected)
            return true;
        if (CacheManager.GetContentLength(path) == expected)
            return true;
        if (!readOnly)
            File.Delete(path);
        return false;
    }

    public static bool IsCompleteFile(string path, long? expectedSize) =>
        expectedSize is { } expected
        && CacheManager.IsCachedFile(path)
        && CacheManager.GetContentLength(path) == expected;

    // Whether the destination already holds the file; one that is asked to be verified and is not it is deleted.
    private static async Task<bool> IsFinishedAsync(Request request, CancellationToken cancellationToken)
    {
        if (!IsCompleteFile(request.DestinationPath, request.ExpectedSize))
            return false;
        if (!request.VerifyExisting || request.ExpectedDigest is not { } digest
            || await digest.MatchesAsync(request.DestinationPath, cancellationToken).ConfigureAwait(false))
            return true;

        File.Delete(request.DestinationPath);
        return false;
    }

    private static long PartLength(string tempPath) =>
        File.Exists(tempPath) ? new FileInfo(tempPath).Length : 0;

    /// <summary>
    /// One attempt. Resumes from the ".part" it owns; a body that ends early leaves the ".part" for the
    /// next attempt and throws <see cref="TruncatedDownloadException"/>.
    /// </summary>
    public static async Task AttemptAsync(HttpClient httpClient, Request request, CancellationToken cancellationToken)
    {
        var dir = Path.GetDirectoryName(request.DestinationPath);
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);

        var tempPath = request.DestinationPath + ".part";

        // Two callers racing to acquire the same ".part" (a caller bypassing a model pool's lock, or a
        // genuinely concurrent second process) hit this as IOException; FileIoRetry waits it out.
        await using var fileStream = await FileIoRetry.ExecuteAsync(
            () => new FileStream(tempPath, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None, BufferSize, true),
            cancellationToken).ConfigureAwait(false);

        try
        {
            await DownloadIntoPartAsync(httpClient, request, fileStream, tempPath, cancellationToken).ConfigureAwait(false);
        }
        catch
        {
            // Nothing landed (a 404, a refused request, a body that never started): an empty ".part" is not
            // a resume point, and the directory validator reads any ".part" as an unfinished download.
            //
            // The guard is on the handle, not just the length: the body closes the stream itself before it
            // moves the ".part" into place or deletes it, and the throws that follow those closes (a move
            // the retry could not complete, a listing that disagrees with what arrived) would otherwise
            // reach a disposed handle here and leave the caller holding "Cannot access a closed file"
            // instead of the failure that actually happened. A closed stream means the body already
            // decided what becomes of the ".part", so this handler has nothing to do.
            if (fileStream.CanRead && fileStream.Length == 0)
            {
                fileStream.Close();
                File.Delete(tempPath);
            }
            throw;
        }
    }

    private static async Task DownloadIntoPartAsync(
        HttpClient httpClient, Request request, FileStream fileStream, string tempPath, CancellationToken cancellationToken)
    {
        var destinationPath = request.DestinationPath;
        var expectedSize = request.ExpectedSize;

        // Whoever held the ".part" before us may have finished the download we came for.
        if (await IsFinishedAsync(request, cancellationToken).ConfigureAwait(false))
        {
            fileStream.Close();
            File.Delete(tempPath);
            return;
        }

        var startPosition = fileStream.Length;
        if (expectedSize is { } listedLength && startPosition >= listedLength)
        {
            // As long as the file: it is the file when the published hash says so (the process ended before the move).
            // Anything else at least that long cannot be a prefix of it.
            if (startPosition == listedLength && request.ExpectedDigest is { } digest)
            {
                using var held = await StartHashAsync(request, fileStream, startPosition, cancellationToken).ConfigureAwait(false);
                if (Convert.ToHexStringLower(held!.GetHashAndReset()) == digest.Hex)
                {
                    fileStream.Close();
                    await MoveIntoPlaceAsync(tempPath, destinationPath, cancellationToken).ConfigureAwait(false);
                    return;
                }
            }

            fileStream.SetLength(0);
            startPosition = 0;
        }

        using var httpRequest = new HttpRequestMessage(HttpMethod.Get, request.Url);
        if (startPosition > 0)
            httpRequest.Headers.Range = new RangeHeaderValue(startPosition, null);

        using var response = await httpClient.SendAsync(
            httpRequest, HttpCompletionOption.ResponseHeadersRead, cancellationToken).ConfigureAwait(false);

        // 416: the server has nothing past our offset, and the listing did not say we hold the whole file, so the
        // ".part" is not a prefix of this file and the next attempt starts over.
        if (response.StatusCode == HttpStatusCode.RequestedRangeNotSatisfiable)
        {
            fileStream.SetLength(0);
            throw new TruncatedDownloadException(
                $"Server has no bytes past offset {startPosition} of '{request.FileName}' (HTTP 416), " +
                "but the file is not known to be complete; restarting the download.",
                request.ModelId);
        }

        if (!response.IsSuccessStatusCode)
        {
            throw new HttpRequestException(
                $"Failed to download '{request.FileName}'. Status: {response.StatusCode}",
                inner: null,
                statusCode: response.StatusCode);
        }

        if (request.InspectResponse is { } inspect)
            await inspect(response, cancellationToken).ConfigureAwait(false);

        // Determine total size
        long totalBytes = response.Content.Headers.ContentLength ?? 0;
        if (response.StatusCode == HttpStatusCode.PartialContent)
        {
            var contentRange = response.Content.Headers.ContentRange;
            if (contentRange?.From is { } from && from != startPosition)
            {
                // The server resumed somewhere else; appending its bytes after ours would interleave two
                // offsets into one file.
                fileStream.SetLength(0);
                throw new TruncatedDownloadException(
                    $"Server resumed '{request.FileName}' at offset {from} while {startPosition} bytes were held; restarting the download.",
                    request.ModelId);
            }

            totalBytes = contentRange?.Length.HasValue == true
                ? contentRange.Length.Value
                : startPosition + (response.Content.Headers.ContentLength ?? 0);
        }
        else
        {
            // Full body (the server ignored the range, or none was sent): write from the start.
            fileStream.SetLength(0);
            startPosition = 0;
        }

        // The length the file must reach: what the server announced, else what the repository listed.
        var expectedTotal = totalBytes > 0 ? totalBytes : expectedSize ?? 0;

        // Refuse before a byte is written when the volume cannot hold what is still to come: a disk that fills halfway
        // leaves a ".part" that keeps it full and an I/O error that does not say why.
        if (expectedTotal > startPosition)
            DiskSpace.EnsureRoom(request, expectedTotal - startPosition);

        await using var contentStream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
        using var hash = await StartHashAsync(request, fileStream, startPosition, cancellationToken).ConfigureAwait(false);
        fileStream.Seek(0, SeekOrigin.End);

        var buffer = new byte[BufferSize];
        long bytesDownloaded = startPosition;
        int bytesRead;

        // One report per read is one per 80 KB — thousands of callbacks for a large model, each of which a
        // UI-bound Progress<T> posts to its thread. Coalesce here, once, to first/last/1%/250 ms.
        var progress = CoalescingProgress.Wrap(request.Progress);

        // Speed and time remaining are measured here, where the bytes arrive, so every download in the library —
        // model files, runtime packages, llama-server builds — reports them. Bytes held from an earlier attempt are
        // the baseline: they were not transferred in this one.
        var tracker = new DownloadProgressTracker();
        tracker.Start(startPosition);

        while ((bytesRead = await contentStream.ReadAsync(buffer, cancellationToken).ConfigureAwait(false)) > 0)
        {
            await fileStream.WriteAsync(buffer.AsMemory(0, bytesRead), cancellationToken).ConfigureAwait(false);
            hash?.AppendData(buffer, 0, bytesRead);
            bytesDownloaded += bytesRead;

            progress?.Report(tracker.CreateProgress(request.FileName, bytesDownloaded, expectedTotal));
        }

        await fileStream.FlushAsync(cancellationToken).ConfigureAwait(false);
        var length = fileStream.Length;

        // The body ended (end of stream, not an exception) before the announced length. The ".part" is a
        // valid prefix — keep it for the resume — but it is not the file.
        if (expectedTotal > 0 && length != expectedTotal)
        {
            throw new TruncatedDownloadException(
                $"Download of '{request.FileName}' ended after {length} of {expectedTotal} bytes " +
                $"(HTTP {(int)response.StatusCode}, content-length {response.Content.Headers.ContentLength?.ToString(CultureInfo.InvariantCulture) ?? "absent"}, " +
                $"content-range {response.Content.Headers.ContentRange?.ToString() ?? "absent"}, resumed from {startPosition}); " +
                "the partial file is kept for a resume.",
                request.ModelId);
        }

        // The server delivered everything it announced, but that is not the file the repository listed —
        // a stale listing or a revision that moved between the two requests. Not a prefix of anything.
        if (expectedSize is { } expected && length != expected)
        {
            fileStream.Close();
            File.Delete(tempPath);
            throw new ModelDownloadException(
                $"'{request.FileName}' is {length} bytes but the repository listing says {expected}; the listing may be stale.",
                request.ModelId);
        }

        VerifyPart(request, hash, fileStream, tempPath, resumed: startPosition > 0);
        fileStream.Close();
        await MoveIntoPlaceAsync(tempPath, destinationPath, cancellationToken).ConfigureAwait(false);
    }

    // The hash of what an earlier attempt left in the ".part"; null when the source publishes none to compare with.
    private static async Task<IncrementalHash?> StartHashAsync(
        Request request, FileStream part, long held, CancellationToken cancellationToken)
    {
        if (request.ExpectedDigest is not { } digest)
            return null;

        var hash = IncrementalHash.CreateHash(digest.Algorithm);
        if (held > 0)
        {
            part.Seek(0, SeekOrigin.Begin);
            await ContentDigest.AppendAsync(hash, part, cancellationToken).ConfigureAwait(false);
        }

        return hash;
    }

    private static void VerifyPart(Request request, IncrementalHash? hash, FileStream part, string tempPath, bool resumed)
    {
        if (request.ExpectedDigest is not { } digest || hash is null)
            return;

        var actual = Convert.ToHexStringLower(hash.GetHashAndReset());
        if (actual == digest.Hex)
            return;

        part.Close();
        File.Delete(tempPath);
        throw new DownloadIntegrityException(request.FileName, digest.Algorithm.Name!, digest.Hex, actual, request.ModelId) { Resumed = resumed };
    }

    // Move to final location atomically. Retry: the destination path may be transiently held open by
    // another process/AV scanner immediately after this rename.
    private static Task MoveIntoPlaceAsync(string tempPath, string destinationPath, CancellationToken cancellationToken) =>
        FileIoRetry.ExecuteAsync(
            () => File.Move(tempPath, destinationPath, overwrite: true),
            cancellationToken);
}
