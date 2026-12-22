using AwesomeAssertions;

namespace LMSupply.Reranker.Tests;

/// <summary>A passage longer than an ONNX model reads is cut; the query beside it is not.</summary>
[Trait("Category", "LocalOnly")]
public sealed class OnnxLongPassageLiveTests
{
    [Fact]
    public async Task ALongPassageThatOpensWithTheAnswer_IsScoredAgainstTheWholeQuery()
    {
        const string Model = "default";
        if (!await LocalReranker.IsModelDownloadedAsync(Model, cancellationToken: TestContext.Current.CancellationToken))
        {
            Assert.Skip($"{Model} is not in the local cache; this test never downloads.");
        }

        var ct = TestContext.Current.CancellationToken;
        await using var reranker = await LocalReranker.LoadAsync(Model, new RerankerOptions { DisableAutoDownload = true }, cancellationToken: ct);
        var filler = string.Concat(Enumerable.Repeat("The committee met on Tuesday and adjourned without a decision. ", 300));

        var scores = await reranker.ScoreAsync(
            "What is the capital of France?",
            ["Paris is the capital and most populous city of France. " + filler, "The capital of Italy is Rome. " + filler],
            ct);

        TestContext.Current.TestOutputHelper!.WriteLine($"{scores[0]} {scores[1]}");
        scores[0].Should().BeGreaterThan(0.9f, "the passage answers the query in its first sentence");
        scores[1].Should().BeLessThan(0.5f, "the passage is about another country");
    }
}
