using System.Text;
using LMSupply.Text;

namespace LMSupply.Reranker.Inference;

/// <summary>
/// Cuts a query and its passages to the tokens a server reads in one piece, by the rule the ONNX path uses
/// (<see cref="PairTruncation"/>). The server refuses a longer pair, and the passages that do fit with it.
/// </summary>
/// <param name="countTokens">The tokens the model's own tokenizer gives a text as the rerank endpoint reads it, without the ones put around it.</param>
/// <param name="maxLength">The tokens the server reads of a pair, special ones included.</param>
internal sealed class PairFitter(Func<string, CancellationToken, Task<int>> countTokens, int maxLength)
{
    // At most what the server puts around the two texts: BOS, EOS, SEP, EOS. A model without a separator uses one less.
    private const int SpecialTokens = 4;

    // A cut that leaves at most this share of the room unused is taken; each closer one costs another count.
    private const int UnusedShare = 100;

    public async Task<(string Query, IReadOnlyList<string> Documents)> FitAsync(
        string query, IReadOnlyList<string> documents, CancellationToken cancellationToken)
    {
        var available = maxLength - SpecialTokens;
        // A token stands for at least one byte, but for the word marker some tokenizers put before a text. What has no more
        // bytes than there is room for tokens fits without asking the server.
        var queryBytes = Encoding.UTF8.GetByteCount(query) + 1;
        if (documents.All(d => queryBytes + Encoding.UTF8.GetByteCount(d) + 1 <= available))
            return (query, documents);

        var queryTokens = await countTokens(query, cancellationToken).ConfigureAwait(false);
        // One query is sent with all the passages, so it is cut to what the longest of them leaves it, never below half
        var counts = new int[documents.Count];
        for (var i = 0; i < counts.Length; i++)
            counts[i] = await countTokens(documents[i], cancellationToken).ConfigureAwait(false);

        var (queryKept, _) = PairTruncation.Fit(queryTokens, counts.Max(), available);
        if (queryKept < queryTokens)
        {
            query = await CutAsync(query, queryTokens, queryKept, cancellationToken).ConfigureAwait(false);
            queryTokens = queryKept;
        }

        var fitted = new string[documents.Count];
        for (var i = 0; i < fitted.Length; i++)
        {
            fitted[i] = queryTokens + counts[i] <= available
                ? documents[i]
                : await CutAsync(documents[i], counts[i], available - queryTokens, cancellationToken).ConfigureAwait(false);
        }

        return (query, fitted);
    }

    /// <summary>The start of <paramref name="text"/> that has at most <paramref name="keep"/> tokens, and close to that many.</summary>
    private async Task<string> CutAsync(string text, int tokens, int keep, CancellationToken cancellationToken)
    {
        // The text is cut, not its tokens: a tokenizer normalizes, so the text of its tokens is not always the text it was given
        var (fits, fitsTokens) = (0, 0);
        var (over, overTokens) = (text.Length, tokens);
        while (over - fits > 1 && keep - fitsTokens > keep / UnusedShare)
        {
            // Where the count would reach the limit if it grew evenly, aimed a little below so that the first cut is often taken.
            // An uneven text can hold that guess at one end of the range, so it is kept off the ends.
            var guess = fits + (int)((long)(over - fits) * Math.Max(0, keep - fitsTokens - (keep / (2 * UnusedShare))) / Math.Max(1, overTokens - fitsTokens));
            var margin = Math.Max(1, (over - fits) / 16);
            var at = Math.Clamp(guess, fits + margin, Math.Max(fits + margin, over - margin));
            if (char.IsLowSurrogate(text[at]) && --at == fits)
                break;

            var count = await countTokens(text[..at], cancellationToken).ConfigureAwait(false);
            if (count <= keep)
                (fits, fitsTokens) = (at, count);
            else
                (over, overTokens) = (at, count);
        }

        return text[..fits];
    }
}
