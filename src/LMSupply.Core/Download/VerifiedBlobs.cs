using System.Diagnostics;
using System.Globalization;

namespace LMSupply.Download;

/// <summary>
/// Which blobs of a repository's hub cache are known to have the content their name states. A blob is named by the
/// SHA-256 its content should have; only a file whose content was hashed — while it was downloaded, or once later — is
/// recorded here, with its length and time, so a file that was replaced since is not taken for it.
/// </summary>
/// <remarks>Kept at <c>models--{org}--{name}/.lmsupply/verified/{blob id}</c>, outside what other Hugging Face tools read.</remarks>
internal static class VerifiedBlobs
{
    /// <summary>Whether the content of <paramref name="blobPath"/> was found to match its name and it did not change since.</summary>
    public static bool Contains(string blobPath)
    {
        try
        {
            return File.Exists(RecordPath(blobPath)) && File.ReadAllText(RecordPath(blobPath)) == Stamp(blobPath);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    /// <summary>Records that <paramref name="blobPath"/> has the content its name states. A cache that cannot be written stays unrecorded.</summary>
    public static void Add(string blobPath)
    {
        try
        {
            var record = RecordPath(blobPath);
            Directory.CreateDirectory(Path.GetDirectoryName(record)!);
            File.WriteAllText(record, Stamp(blobPath));
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            Trace.TraceInformation($"[VerifiedBlobs] Could not record '{blobPath}' as verified: {ex.Message}");
        }
    }

    private static string RecordPath(string blobPath) =>
        Path.Combine(
            Path.GetDirectoryName(Path.GetDirectoryName(Path.GetFullPath(blobPath)))!,
            DownloadManifest.PrivateDirectoryName, "verified", Path.GetFileName(blobPath).ToLowerInvariant());

    private static string Stamp(string blobPath)
    {
        var info = new FileInfo(blobPath);
        return string.Create(CultureInfo.InvariantCulture, $"{info.Length} {info.LastWriteTimeUtc.Ticks}");
    }
}
