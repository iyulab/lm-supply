namespace LMSupply.Text;

/// <summary>How a pair of texts that does not fit a model is cut.</summary>
internal static class PairTruncation
{
    /// <summary>
    /// The number of tokens kept of each text so that both fit <paramref name="available"/>: tokens are taken from the longer
    /// text until the pair fits, as the tokenizers cross-encoders are trained with do by default. A short query is
    /// therefore kept whole beside a long passage.
    /// </summary>
    public static (int First, int Second) Fit(int first, int second, int available)
    {
        if (first + second <= available)
            return (first, second);

        available = Math.Max(0, available);
        var half = available / 2;
        return first <= half ? (first, available - first)
            : second <= half ? (available - second, second)
            : (available - half, half);
    }
}
