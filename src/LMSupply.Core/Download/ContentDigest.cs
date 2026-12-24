using System.Security.Cryptography;

namespace LMSupply.Download;

/// <summary>The hash a source publishes for a file, which the downloaded content must have.</summary>
/// <param name="Algorithm">SHA-256 (Hugging Face LFS files, GitHub release assets) or SHA-512 (NuGet packages).</param>
/// <param name="Hex">The hash in lower-case hexadecimal.</param>
internal sealed record ContentDigest(HashAlgorithmName Algorithm, string Hex)
{
    /// <summary>A SHA-256 in hexadecimal, or null when <paramref name="hex"/> is not one.</summary>
    public static ContentDigest? Sha256(string? hex) =>
        hex is { Length: 64 } && hex.All(char.IsAsciiHexDigit)
            ? new ContentDigest(HashAlgorithmName.SHA256, hex.ToLowerInvariant())
            : null;

    /// <summary>The digest GitHub gives a release asset (<c>sha256:…</c>), or null for none or another algorithm.</summary>
    public static ContentDigest? FromGitHub(string? digest) =>
        digest?.StartsWith("sha256:", StringComparison.OrdinalIgnoreCase) == true ? Sha256(digest[7..]) : null;

    /// <summary>The hash NuGet records for a package (Base64), or null when it is not a SHA-512.</summary>
    public static ContentDigest? FromNuGet(string? base64, string? algorithm)
    {
        Span<byte> hash = stackalloc byte[SHA512.HashSizeInBytes];
        return string.Equals(algorithm, "SHA512", StringComparison.OrdinalIgnoreCase)
               && base64 is not null
               && Convert.TryFromBase64String(base64, hash, out var written)
               && written == hash.Length
            ? new ContentDigest(HashAlgorithmName.SHA512, Convert.ToHexStringLower(hash))
            : null;
    }

    /// <summary>Whether the file at <paramref name="path"/> has this hash. Reads the whole file.</summary>
    public async Task<bool> MatchesAsync(string path, CancellationToken cancellationToken)
    {
        await using var stream = new FileStream(
            path, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 1 << 20, FileOptions.Asynchronous | FileOptions.SequentialScan);
        using var hash = IncrementalHash.CreateHash(Algorithm);
        await AppendAsync(hash, stream, cancellationToken).ConfigureAwait(false);
        return Convert.ToHexStringLower(hash.GetHashAndReset()) == Hex;
    }

    /// <summary>Adds what is left of <paramref name="stream"/> to <paramref name="hash"/>.</summary>
    internal static async Task AppendAsync(IncrementalHash hash, Stream stream, CancellationToken cancellationToken)
    {
        var buffer = new byte[1 << 20];
        int read;
        while ((read = await stream.ReadAsync(buffer, cancellationToken).ConfigureAwait(false)) > 0)
            hash.AppendData(buffer, 0, read);
    }
}
