using AwesomeAssertions;
using LMSupply.Reranker.Core;

namespace LMSupply.Reranker.Tests;

/// <summary>One long document no longer makes a whole batch as long as itself, with memory growing as the square of it.</summary>
public class PairBatchesTests
{
    [Fact]
    public void InputsUpTo512Tokens_AreBatchedByCountAlone()
    {
        var batches = PairBatches.Split([.. Enumerable.Repeat(512, 70)], 32);

        batches.Select(b => b.Length).Should().Equal(32, 32, 6);
    }

    [Fact]
    public void ALongInput_IsScoredAlone_AndTheShortOnesTogether()
    {
        PairBatches.Split([20, 8192, 40, 30], 32).Should().BeEquivalentTo<int[]>([[0, 3, 2], [1]], o => o.WithStrictOrdering());
    }

    [Theory]
    [InlineData(1024, 8)]
    [InlineData(2048, 2)]
    [InlineData(4096, 1)]
    public void ABatch_TakesNoMoreMemoryThanOneOf512Tokens(int length, int together)
    {
        PairBatches.Split([.. Enumerable.Repeat(length, 16)], 32).Should().OnlyContain(b => b.Length == together);
    }

    [Fact]
    public void OnTheCpu_ABatchHoldsLittlePadding_AndInputsOfOneLengthStayTogether()
    {
        var random = new Random(7);
        int[] lengths = [.. Enumerable.Range(0, 100).Select(_ => random.Next(20, 500))];

        var batches = PairBatches.Split(lengths, 32, PairBatches.MaxPaddedOnCpu);

        batches.Should().OnlyContain(b => b.Length * b.Max(i => lengths[i]) <= 1.1 * b.Sum(i => lengths[i]));
        batches.SelectMany(b => b).Order().Should().Equal(Enumerable.Range(0, 100));
        PairBatches.Split([.. Enumerable.Repeat(300, 40)], 32, PairBatches.MaxPaddedOnCpu).Select(b => b.Length).Should().Equal(32, 8);
    }

    [Fact]
    public void EveryInput_IsInOneBatch()
    {
        var random = new Random(7);
        int[] lengths = [.. Enumerable.Range(0, 200).Select(_ => random.Next(1, 9000))];

        PairBatches.Split(lengths, 32).SelectMany(b => b).Order().Should().Equal(Enumerable.Range(0, 200));
        PairBatches.Split([], 32).Should().BeEmpty();
    }
}
