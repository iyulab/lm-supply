using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using AwesomeAssertions;

namespace LMSupply.Embedder.Tests;

/// <summary>
/// The weights fingerprint of real loads. Runs only where the models are already in the cache — it never downloads.
/// </summary>
[Trait("Category", "Integration")]
[Trait("Category", "LocalOnly")]
public sealed class WeightsFingerprintLiveTests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    private static string CachedFile(string repository, string pattern)
    {
        var snapshots = Path.Combine(
            CacheManagerDirectory(), "models--" + repository.Replace("/", "--", StringComparison.Ordinal), "snapshots");
        var file = Directory.Exists(snapshots)
            ? Directory.EnumerateFiles(snapshots, pattern, SearchOption.AllDirectories).FirstOrDefault()
            : null;
        if (file is null)
            Assert.Skip($"{repository} is not in the local cache; this test never downloads.");
        return file;
    }

    private static string CacheManagerDirectory() => LMSupply.Download.CacheManager.GetDefaultCacheDirectory();

    [Fact]
    public async Task Two_models_of_one_structure_at_one_path_differ_in_the_fingerprint_only()
    {
        var source = Path.GetDirectoryName(CachedFile("intfloat/multilingual-e5-small", "model.onnx"))!;
        var dir = Directory.CreateTempSubdirectory("lmsupply-fingerprint-").FullName;
        try
        {
            foreach (var file in Directory.EnumerateFiles(source))
                File.WriteAllBytes(Path.Combine(dir, Path.GetFileName(file)), await File.ReadAllBytesAsync(file, Ct));
            var path = Path.Combine(dir, "model.onnx");

            var first = await LoadAsync(path);

            // One byte of a weight: the middle of the file is inside the word-embedding matrix.
            await using (var stream = new FileStream(path, FileMode.Open, FileAccess.ReadWrite))
            {
                stream.Position = stream.Length / 2;
                var old = stream.ReadByte();
                stream.Position--;
                stream.WriteByte((byte)(old ^ 1));
            }

            var second = await LoadAsync(path);

            second.Revision.Should().Be(first.Revision, "the revision does not cover the weights");
            second.Fingerprint.Should().NotBe(first.Fingerprint);
            await using var content = File.OpenRead(path);
            second.Fingerprint.Should().Be(Convert.ToHexStringLower(await SHA256.HashDataAsync(content, Ct)));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public async Task A_cached_model_with_external_data_is_answered_over_both_files_and_reads_them_at_most_once()
    {
        var graph = CachedFile("intfloat/multilingual-e5-large", "model.onnx");
        await using var model = await LocalEmbedder.LoadAsync(
            "multilingual-e5-large", new EmbedderOptions { DisableAutoDownload = true }, cancellationToken: Ct);

        // A file whose content was never checked is read now and recorded as checked.
        await model.GetWeightsFingerprintAsync(Ct);

        var clock = Stopwatch.StartNew();
        var fingerprint = await model.GetWeightsFingerprintAsync(Ct);
        clock.Stop();

        var digests = new List<string>();
        foreach (var file in (string[])[graph, graph + "_data"])
        {
            await using var content = File.OpenRead(file);
            digests.Add(Convert.ToHexStringLower(await SHA256.HashDataAsync(content, Ct)));
        }

        fingerprint.Should().Be(Convert.ToHexStringLower(SHA256.HashData(Encoding.ASCII.GetBytes(string.Join('\n', digests)))));
        clock.ElapsedMilliseconds.Should().BeLessThan(200, "both files were checked against the SHA-256 the hub cache names them by");
    }

    [Fact]
    public async Task A_GGUF_model_has_one_too()
    {
        CachedFile("nomic-ai/nomic-embed-text-v1.5-GGUF", "*.gguf");
        await using var model = await LocalEmbedder.LoadAsync(
            "gguf:nomic-ai/nomic-embed-text-v1.5-GGUF", new EmbedderOptions { DisableAutoDownload = true }, cancellationToken: Ct);

        (await model.GetWeightsFingerprintAsync(Ct)).Should().MatchRegex("^[0-9a-f]{64}$");
    }

    private static async Task<(string? Revision, string? Fingerprint)> LoadAsync(string path)
    {
        await using var model = await LocalEmbedder.LoadAsync(path, cancellationToken: Ct);
        return (model.RetrievalVectorSpaceRevision, await model.GetWeightsFingerprintAsync(Ct));
    }
}
