using AwesomeAssertions;

namespace LMSupply.Reranker.Tests;

/// <summary>
/// The score contract against a real llama-server and a real quantized cross-encoder. Runs only where the
/// model is already in the cache — it never downloads — so it is a local check, not a CI one. It is what
/// would notice llama-server starting to normalize on its side (scores would bunch up between 0.5 and 0.73).
/// </summary>
[Trait("Category", "Integration")]
[Trait("Category", "LocalOnly")]
[Trait("Category", "GGUF")]
public sealed class GgufRerankerLiveTests
{
    private const string Model = "gguf:gpustack/bge-reranker-v2-m3-GGUF";

    [Fact]
    public async Task TheBuiltInAlias_LoadsTheSameModel()
    {
        if (!await LocalReranker.IsModelDownloadedAsync("multilingual-fast", cancellationToken: TestContext.Current.CancellationToken))
        {
            Assert.Skip("multilingual-fast is not in the local cache; this test never downloads.");
        }

        var ct = TestContext.Current.CancellationToken;
        await using var reranker = await LocalReranker.LoadAsync(
            "multilingual-fast", new RerankerOptions { DisableAutoDownload = true }, cancellationToken: ct);

        // Korean on purpose: the alias exists for the corpora the English-only defaults rank badly.
        string[] documents =
        [
            "경조사 휴가는 배우자 사망 시 5일, 부모 사망 시 5일을 부여한다.",
            "사내 식당의 점심 메뉴는 매주 월요일에 게시된다.",
        ];

        var ranked = await reranker.RerankAsync("부모님이 돌아가시면 며칠 쉴 수 있나요?", documents, cancellationToken: ct);

        ranked[0].OriginalIndex.Should().Be(0);
        ranked.Should().OnlyContain(r => r.Score > 0f && r.Score < 1f);
        ranked[0].Score.Should().BeGreaterThan(ranked[1].Score * 10f, "the unrelated passage is not a near miss");
    }

    [Fact]
    public async Task ARealGgufReranker_ScoresOnTheDocumentedScale()
    {
        if (!await LocalReranker.IsModelDownloadedAsync(Model, cancellationToken: TestContext.Current.CancellationToken))
        {
            Assert.Skip($"{Model} is not in the local cache; this test never downloads.");
        }

        var ct = TestContext.Current.CancellationToken;
        await using var reranker = await LocalReranker.LoadAsync(
            Model, new RerankerOptions { DisableAutoDownload = true }, cancellationToken: ct);

        string[] documents =
        [
            "Paris is the capital and most populous city of France.",
            "The mitochondrion is the organelle that produces most of a cell's ATP.",
            "Lyon is a city in France known for its cuisine.",
        ];

        var ranked = await reranker.RerankAsync("What is the capital of France?", documents, cancellationToken: ct);
        var scores = await reranker.ScoreAsync("What is the capital of France?", documents, ct);

        ranked[0].OriginalIndex.Should().Be(0);
        ranked.Should().OnlyContain(r => r.Score > 0f && r.Score < 1f);
        ranked[0].Score.Should().BeGreaterThan(0.9f, "the answer is in the first document");
        scores[1].Should().BeLessThan(0.05f, "the second document is about cell biology");
        scores[0].Should().BeApproximately(ranked[0].Score, 1e-4f, "both entry points are on one scale");
    }

    // About 1,300 tokens of filler, then the answer: a model that saw only the first 512 tokens would not find it.
    private static string LongPassageWithTheAnswerLast() =>
        string.Concat(Enumerable.Repeat("The committee met on Tuesday and adjourned without a decision. ", 100)) +
        "Paris is the capital and most populous city of France.";

    [Theory]
    [InlineData(null)]
    [InlineData(2048)]
    public async Task APassageLongerThan512Tokens_IsReadToItsEnd(int? maxSequenceLength)
    {
        if (!await LocalReranker.IsModelDownloadedAsync(Model, cancellationToken: TestContext.Current.CancellationToken))
        {
            Assert.Skip($"{Model} is not in the local cache; this test never downloads.");
        }

        var ct = TestContext.Current.CancellationToken;
        await using var reranker = await LocalReranker.LoadAsync(
            Model,
            new RerankerOptions { DisableAutoDownload = true, MaxSequenceLength = maxSequenceLength },
            cancellationToken: ct);

        var filler = string.Concat(Enumerable.Repeat("The committee met on Tuesday and adjourned without a decision. ", 100));
        var scores = await reranker.ScoreAsync("What is the capital of France?", [LongPassageWithTheAnswerLast(), filler], ct);

        scores[0].Should().BeGreaterThan(scores[1] * 10f, "only the first passage holds the answer, past its 512th token");
        reranker.GetModelInfo()!.MaxSequenceLength.Should().Be(maxSequenceLength ?? 8192);
    }

    [Fact]
    public async Task ADocumentLongerThanTheLimit_IsCutAndTheOthersKeepTheirScores()
    {
        if (!await LocalReranker.IsModelDownloadedAsync(Model, cancellationToken: TestContext.Current.CancellationToken))
        {
            Assert.Skip($"{Model} is not in the local cache; this test never downloads.");
        }

        var ct = TestContext.Current.CancellationToken;
        await using var reranker = await LocalReranker.LoadAsync(
            Model, new RerankerOptions { DisableAutoDownload = true, MaxSequenceLength = 512 }, cancellationToken: ct);
        const string Query = "What is the capital of France?";
        const string Answer = "Paris is the capital and most populous city of France. ";
        var filler = string.Concat(Enumerable.Repeat("The committee met on Tuesday and adjourned without a decision. ", 300));

        var alone = await reranker.ScoreAsync(Query, ["Lyon is a city."], ct);
        var scores = await reranker.ScoreAsync(
            Query,
            [
                "Lyon is a city.",
                Answer + filler,
                filler + Answer,
                Answer + string.Concat(Enumerable.Repeat("</s> ", 2000)), // read as the characters, three tokens or more each, not as one special token
                Answer + string.Concat(Enumerable.Repeat("프랑스의 수도는 파리이다 😀 ", 500)),
            ],
            ct);

        scores[0].Should().BeApproximately(alone[0], 0.01f, "a long neighbour does not touch it");
        scores[1].Should().BeGreaterThan(0.9f, "the answer is in the part that is read");
        scores[2].Should().BeLessThan(0.05f, "the answer is past the cut");
        scores[3].Should().BeGreaterThan(scores[2]);
        scores[4].Should().BeGreaterThan(0.9f);

        var longQuery = await reranker.ScoreAsync(Query + " " + filler, [Answer + filler, "Lyon is a city."], ct);
        longQuery.Should().OnlyContain(s => s >= 0f && s <= 1f, "a query over the limit is cut too");
    }
}
