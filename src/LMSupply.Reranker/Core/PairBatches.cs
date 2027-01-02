namespace LMSupply.Reranker.Core;

/// <summary>Which inputs a cross-encoder scores together.</summary>
internal static class PairBatches
{
    /// <summary>The input length <see cref="RerankerOptions.BatchSize"/> counts in.</summary>
    internal const int ReferenceLength = 512;

    /// <summary>
    /// What a batch may grow to by padding when the CPU scores it, as a multiple of the tokens its inputs hold. A CPU works through a
    /// padded token like any other and gains almost nothing from scoring inputs together, so padding is time lost. An accelerator
    /// does gain, and has no such limit.
    /// </summary>
    internal const double MaxPaddedOnCpu = 1.1;

    /// <summary>
    /// Splits inputs of <paramref name="lengths"/> tokens into batches, shortest first, as indexes into the list. A batch is padded
    /// to its longest input and attention takes memory with the square of that length, so a batch holds at most
    /// <paramref name="batchSize"/> inputs and no more memory than that many of <see cref="ReferenceLength"/> tokens would take;
    /// an input that alone takes more is scored alone. Padded, a batch holds at most <paramref name="maxPadded"/> times the tokens of
    /// its inputs.
    /// </summary>
    internal static List<int[]> Split(IReadOnlyList<int> lengths, int batchSize, double maxPadded = double.PositiveInfinity)
    {
        var budget = (long)batchSize * ReferenceLength * ReferenceLength;
        var batches = new List<int[]>();
        var current = new List<int>();
        var tokens = 0L;

        foreach (var index in Enumerable.Range(0, lengths.Count).OrderBy(i => lengths[i]))
        {
            long length = lengths[index];
            if (current.Count > 0
                && (current.Count >= batchSize
                    || (current.Count + 1) * length * length > budget
                    || (current.Count + 1) * length > maxPadded * (tokens + length)))
            {
                batches.Add([.. current]);
                current.Clear();
                tokens = 0;
            }

            current.Add(index);
            tokens += length;
        }

        if (current.Count > 0)
            batches.Add([.. current]);
        return batches;
    }
}
