using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using AwesomeAssertions;
using LMSupply.Download;
using LMSupply.Exceptions;
using LMSupply.Runtime;

namespace LMSupply.Core.Tests.Download;

/// <summary>
/// A download whose source publishes a hash is taken only with that hash: one of the right length and other content is
/// deleted and reported, and is never put in place.
/// </summary>
public sealed class DownloadDigestTests : IDisposable
{
    private static readonly byte[] Content = [.. Enumerable.Range(0, 200_000).Select(i => (byte)(i * 31 >> 3))];
    private static readonly byte[] Altered = [.. Content.Select((b, i) => i == 150_000 ? (byte)~b : b)];
    private static readonly ContentDigest Digest = ContentDigest.Sha256(Hex(Content))!;

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "lmsupply-digest-" + Guid.NewGuid().ToString("N"));

    public DownloadDigestTests() => Directory.CreateDirectory(_dir);

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private static CancellationToken Ct => TestContext.Current.CancellationToken;
    private string Destination => Path.Combine(_dir, "server.zip");
    private string Part => Destination + ".part";

    private static string Hex(byte[] content) => Convert.ToHexStringLower(SHA256.HashData(content));

    private ResumableFileDownload.Request Request(ContentDigest? digest, bool verifyExisting = false) => new()
    {
        Url = "https://example.test/server.zip",
        DestinationPath = Destination,
        FileName = "server.zip",
        ExpectedSize = Content.Length,
        ExpectedDigest = digest,
        VerifyExisting = verifyExisting,
    };

    [Fact]
    public async Task The_published_content_is_put_in_place()
    {
        using var http = new HttpClient(new Server(Content));

        await ResumableFileDownload.DownloadAsync(http, Request(Digest), Ct);

        File.ReadAllBytes(Destination).Should().Equal(Content);
    }

    [Fact]
    public async Task Other_content_of_the_same_length_is_refused_and_deleted()
    {
        var server = new Server(Altered);
        using var http = new HttpClient(server);

        var thrown = await FluentActions.Awaiting(() => ResumableFileDownload.DownloadAsync(http, Request(Digest), Ct))
            .Should().ThrowAsync<DownloadIntegrityException>();

        thrown.Which.ExpectedHash.Should().Be(Hex(Content));
        thrown.Which.ActualHash.Should().Be(Hex(Altered));
        thrown.Which.Algorithm.Should().Be("SHA256");
        thrown.Which.FileName.Should().Be("server.zip");
        server.Requests.Should().Be(1, "the whole file came in one piece, so another download is no more likely to be right");
        Directory.GetFiles(_dir).Should().BeEmpty();
    }

    [Fact]
    public async Task Without_a_published_hash_the_length_is_all_there_is_to_check()
    {
        using var http = new HttpClient(new Server(Altered));

        await ResumableFileDownload.DownloadAsync(http, Request(digest: null), Ct);

        File.ReadAllBytes(Destination).Should().Equal(Altered);
    }

    [Theory]
    [InlineData(70_000, 1)]
    [InlineData(200_000, 0)] // complete, and not yet moved into place
    public async Task The_part_held_from_an_earlier_attempt_counts_toward_the_hash(int held, int requests)
    {
        File.WriteAllBytes(Part, Content[..held]);
        var server = new Server(Content);
        using var http = new HttpClient(server);

        await ResumableFileDownload.DownloadAsync(http, Request(Digest), Ct);

        File.ReadAllBytes(Destination).Should().Equal(Content);
        server.Requests.Should().Be(requests);
        if (requests > 0)
            server.FirstRangeStart.Should().Be(held);
    }

    [Theory]
    [InlineData(160_000, 2)] // resumed, refused, downloaded again
    [InlineData(200_000, 1)] // refused before anything is asked for
    public async Task A_held_part_of_another_file_is_dropped_and_the_file_downloaded_once_from_the_start(int held, int requests)
    {
        File.WriteAllBytes(Part, Altered[..held]);
        var server = new Server(Content);
        using var http = new HttpClient(server);

        await ResumableFileDownload.DownloadAsync(http, Request(Digest), Ct);

        File.ReadAllBytes(Destination).Should().Equal(Content);
        server.Requests.Should().Be(requests);
    }

    [Theory]
    [InlineData(true, 1)]
    [InlineData(false, 0)]
    public async Task A_file_already_in_place_is_hashed_when_the_request_asks_for_it(bool verifyExisting, int requests)
    {
        File.WriteAllBytes(Destination, Altered);
        var server = new Server(Content);
        using var http = new HttpClient(server);

        await ResumableFileDownload.DownloadAsync(http, Request(Digest, verifyExisting), Ct);

        server.Requests.Should().Be(requests);
        File.ReadAllBytes(Destination).Should().Equal(verifyExisting ? Content : Altered);
    }

    [Fact]
    public void Only_a_hash_of_a_known_kind_is_taken()
    {
        var sha = new string('A', 64);
        ContentDigest.FromGitHub("sha256:" + sha)!.Hex.Should().Be(new string('a', 64));
        ContentDigest.FromGitHub("sha512:" + sha).Should().BeNull();
        ContentDigest.FromGitHub(null).Should().BeNull();
        ContentDigest.Sha256(new string('1', 40)).Should().BeNull("a 40-digit id is Git's, over a header and the content");
        ContentDigest.Sha256(new string('z', 64)).Should().BeNull();

        var package = SHA512.HashData(Content);
        ContentDigest.FromNuGet(Convert.ToBase64String(package), "SHA512")!.Hex.Should().Be(Convert.ToHexStringLower(package));
        ContentDigest.FromNuGet(Convert.ToBase64String(package), "SHA256").Should().BeNull();
        ContentDigest.FromNuGet("not base64", "SHA512").Should().BeNull();
        ContentDigest.FromNuGet(null, null).Should().BeNull();
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task A_packages_hash_is_read_from_the_feeds_catalog(bool gzip)
    {
        var hash = SHA512.HashData(Content);
        using var http = new HttpClient(new Catalog(Convert.ToBase64String(hash), gzip));
        using var resolver = new NuGetPackageResolver(http);

        var digest = await resolver.TryGetPackageDigestAsync("Some.Package", "1.2.0", Ct);

        digest.Should().Be(new ContentDigest(HashAlgorithmName.SHA512, Convert.ToHexStringLower(hash)));
    }

    [Fact]
    public async Task A_catalog_that_cannot_be_read_gives_no_hash_and_no_failure()
    {
        using var http = new HttpClient(new Catalog(hash: null, gzip: false));
        using var resolver = new NuGetPackageResolver(http);

        (await resolver.TryGetPackageDigestAsync("Some.Package", "1.2.0", Ct)).Should().BeNull();
    }

    /// <summary>Serves one file, whole or from a range, and answers 416 past its end.</summary>
    private sealed class Server(byte[] content) : HttpMessageHandler
    {
        public int Requests { get; private set; }
        public long? FirstRangeStart { get; private set; }

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            var from = request.Headers.Range?.Ranges.FirstOrDefault()?.From ?? 0;
            if (Requests++ == 0)
                FirstRangeStart = from;

            if (from >= content.Length)
            {
                var past = new HttpResponseMessage(HttpStatusCode.RequestedRangeNotSatisfiable) { Content = new ByteArrayContent([]) };
                past.Content.Headers.ContentRange = new ContentRangeHeaderValue(content.Length);
                return Task.FromResult(past);
            }

            var response = new HttpResponseMessage(from > 0 ? HttpStatusCode.PartialContent : HttpStatusCode.OK)
            {
                Content = new ByteArrayContent(content[(int)from..]),
            };
            if (from > 0)
                response.Content.Headers.ContentRange = new ContentRangeHeaderValue(from, content.Length - 1, content.Length);
            return Task.FromResult(response);
        }
    }

    /// <summary>The two documents nuget.org keeps a package's hash behind; a null hash answers 404.</summary>
    private sealed class Catalog(string? hash, bool gzip) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            var body = request.RequestUri!.AbsoluteUri switch
            {
                "https://api.nuget.org/v3/registration5-semver1/some.package/1.2.0.json" =>
                    """{"catalogEntry":"https://api.nuget.org/v3/catalog0/data/some.package.1.2.0.json"}""",
                "https://api.nuget.org/v3/catalog0/data/some.package.1.2.0.json" when hash is not null =>
                    $$"""{"packageHash":"{{hash}}","packageHashAlgorithm":"SHA512"}""",
                _ => null,
            };
            if (body is null)
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.NotFound));

            var bytes = System.Text.Encoding.UTF8.GetBytes(body);
            if (!gzip)
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(bytes) });

            using var packed = new MemoryStream();
            using (var zip = new System.IO.Compression.GZipStream(packed, System.IO.Compression.CompressionMode.Compress))
                zip.Write(bytes);
            var content = new ByteArrayContent(packed.ToArray());
            content.Headers.ContentEncoding.Add("gzip");
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) { Content = content });
        }
    }
}
