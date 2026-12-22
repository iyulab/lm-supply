using AwesomeAssertions;
using LMSupply.Reranker.Inference;

namespace LMSupply.Reranker.Tests;

/// <summary>The sequence length a GGUF load serves — the caller's, else the file's, bounded.</summary>
public sealed class GgufSequenceLengthTests
{
    [Theory]
    [InlineData(null, 8192, 8192)]
    [InlineData(null, 1024, 1024)]
    [InlineData(null, 40960, 8192)] // a longer trained length is not taken unasked
    [InlineData(null, null, 512)]
    [InlineData(null, 0, 512)]
    [InlineData(256, 8192, 256)]
    [InlineData(16384, 40960, 16384)] // asked for, it is
    public void TheCallersLengthWins_ThenTheFiles(int? requested, int? trained, int expected) =>
        LlamaServerRerankerModel.SequenceLengthFor(requested, trained).Should().Be(expected);
}
