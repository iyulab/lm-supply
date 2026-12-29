using System.Net;
using System.Text;
using System.Text.Json;
using AwesomeAssertions;
using LMSupply.Llama.Server;

namespace LMSupply.Llama.Tests.Server;

/// <summary>Several texts are sent as a JSON array whatever kind of list the caller holds them in.</summary>
public class LlamaServerClientEmbeddingRequestTests
{
    public static TheoryData<IReadOnlyList<string>> Lists() => [new[] { "a", "b" }, new List<string> { "a", "b" }, new List<string> { "a", "b" }.AsReadOnly()];

    [Theory]
    [MemberData(nameof(Lists), DisableDiscoveryEnumeration = true)]
    public async Task GenerateEmbeddingsBatchAsync_TakesAnyList(IReadOnlyList<string> inputs)
    {
        var handler = new Recorder();
        using var http = new HttpClient(handler);
        var client = new LlamaServerClient("http://localhost:9999", http, 4096);

        var embeddings = await client.GenerateEmbeddingsBatchAsync(inputs, TestContext.Current.CancellationToken);

        embeddings.Should().HaveCount(2);
        using var body = JsonDocument.Parse(handler.Body!);
        body.RootElement.GetProperty("input").EnumerateArray().Select(e => e.GetString()).Should().Equal("a", "b");
    }

    private sealed class Recorder : HttpMessageHandler
    {
        public string? Body { get; private set; }

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            Body = await request.Content!.ReadAsStringAsync(cancellationToken);
            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent("""{"data":[{"index":1,"embedding":[2]},{"index":0,"embedding":[1]}]}""", Encoding.UTF8, "application/json")
            };
        }
    }
}
