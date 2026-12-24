namespace LMSupply.Exceptions;

/// <summary>
/// A downloaded file has the announced length but not the content its source publishes a hash for. The file was deleted
/// and nothing was installed.
/// </summary>
public sealed class DownloadIntegrityException : ModelDownloadException
{
    /// <summary>Initializes a new instance of the <see cref="DownloadIntegrityException"/> class.</summary>
    /// <param name="fileName">The file that was downloaded.</param>
    /// <param name="algorithm">The hash algorithm, such as <c>SHA256</c>.</param>
    /// <param name="expectedHash">The hash the source publishes, in lower-case hexadecimal.</param>
    /// <param name="actualHash">The hash of what arrived, in lower-case hexadecimal.</param>
    /// <param name="modelId">The model the file belongs to, when it is a model file.</param>
    public DownloadIntegrityException(string fileName, string algorithm, string expectedHash, string actualHash, string? modelId = null)
        : base(
            $"'{fileName}' arrived complete but its {algorithm} is {actualHash}, and its source publishes {expectedHash}. " +
            "The file was deleted. A proxy that rewrites downloads, or a file replaced at the source between the listing and the download, does this.",
            modelId)
    {
        FileName = fileName;
        Algorithm = algorithm;
        ExpectedHash = expectedHash;
        ActualHash = actualHash;
    }

    /// <summary>The file that was downloaded.</summary>
    public string FileName { get; }

    /// <summary>The hash algorithm, such as <c>SHA256</c>.</summary>
    public string Algorithm { get; }

    /// <summary>The hash the source publishes, in lower-case hexadecimal.</summary>
    public string ExpectedHash { get; }

    /// <summary>The hash of what arrived, in lower-case hexadecimal.</summary>
    public string ActualHash { get; }

    /// <summary>Part of the content came from an earlier attempt, so a download from the start may give another result.</summary>
    internal bool Resumed { get; init; }
}
