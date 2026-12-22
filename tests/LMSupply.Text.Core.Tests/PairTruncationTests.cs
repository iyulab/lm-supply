using AwesomeAssertions;
using LMSupply.Text;

namespace LMSupply.Text.Core.Tests;

public sealed class PairTruncationTests
{
    [Theory]
    [InlineData(8, 100, 509, 8, 100)] // fits: nothing is cut
    [InlineData(8, 501, 509, 8, 501)]
    [InlineData(8, 3000, 509, 8, 501)] // a short query is kept whole beside a long passage
    [InlineData(3000, 8, 509, 501, 8)]
    [InlineData(400, 3000, 509, 255, 254)] // both long: half each
    [InlineData(254, 256, 509, 254, 255)]
    [InlineData(5, 5, 0, 0, 0)]
    [InlineData(5, 5, -1, 0, 0)]
    public void TheLongerTextIsCutFirst(int first, int second, int available, int keptFirst, int keptSecond) =>
        PairTruncation.Fit(first, second, available).Should().Be((keptFirst, keptSecond));
}
