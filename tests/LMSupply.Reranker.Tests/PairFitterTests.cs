using AwesomeAssertions;
using LMSupply.Reranker.Inference;

namespace LMSupply.Reranker.Tests;

/// <summary>The fitter with a tokenizer whose tokens are known: a letter is one, a digit is three.</summary>
public sealed class PairFitterTests
{
    private const int MaxLength = 1004; // 1,000 beside the special tokens
    private int _calls;

    private static int Tokens(string text) => text.Sum(c => char.IsDigit(c) ? 3 : 1);

    private Task<(string Query, IReadOnlyList<string> Documents)> FitAsync(string query, params string[] documents) =>
        new PairFitter((text, _) => { _calls++; return Task.FromResult(Tokens(text)); }, MaxLength)
            .FitAsync(query, documents, TestContext.Current.CancellationToken);

    [Fact]
    public async Task TextsThatSurelyFit_AreNotCounted()
    {
        var (query, documents) = await FitAsync("query", new string('a', 900));

        (query, documents[0].Length, _calls).Should().Be(("query", 900, 0));
    }

    [Theory]
    [InlineData(5_000, 0)]
    [InlineData(2_000_000, 0)]
    [InlineData(900, 100_000)] // the dense part comes after the cheap one
    [InlineData(0, 100_000)]
    public async Task ALongDocument_IsCutCloseToTheRoomInFewCounts(int letters, int digits)
    {
        var text = new string('a', letters) + new string('7', digits);

        var (query, documents) = await FitAsync("query", "short", text);

        query.Should().Be("query");
        documents[0].Should().Be("short");
        text.Should().StartWith(documents[1]);
        Tokens(documents[1]).Should().BeInRange(980, 995);
        _calls.Should().BeLessThan(60);
        TestContext.Current.TestOutputHelper!.WriteLine($"{_calls} counts");
    }

    [Fact]
    public async Task AQueryOverHalf_IsCutToHalfBesideALongDocument()
    {
        var (query, documents) = await FitAsync(new string('q', 4_000), new string('a', 4_000), "short");

        query.Length.Should().BeInRange(490, 500);
        documents[0].Length.Should().BeInRange(490, 500);
        documents[1].Should().Be("short");
    }

    [Fact]
    public async Task ASurrogatePair_IsNotCutInTwo()
    {
        var (_, documents) = await FitAsync("query", string.Concat(Enumerable.Repeat("😀", 3_000)), "a" + string.Concat(Enumerable.Repeat("😀", 3_000)));

        documents.Should().OnlyContain(d => d.Length > 900 && !char.IsHighSurrogate(d[d.Length - 1]));
    }

    [Fact]
    public async Task NoRoomAtAll_LeavesNothing()
    {
        var fitter = new PairFitter((text, _) => Task.FromResult(Tokens(text)), 2);

        var (query, documents) = await fitter.FitAsync("query", ["text"], TestContext.Current.CancellationToken);

        (query, documents[0]).Should().Be((string.Empty, string.Empty));
    }
}
