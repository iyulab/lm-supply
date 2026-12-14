using AwesomeAssertions;
using LMSupply.Translator.Decoding;

namespace LMSupply.Translator.Tests.Decoding;

/// <summary>
/// Scoring of <see cref="BeamSearchDecoder"/> over a scripted decoder step. Token 0 ends the sequence,
/// token 5 is padding and the decoder start token (as in Marian models).
/// </summary>
public class BeamSearchScoringTests
{
    private const int Eos = 0, A = 1, B = 2, C = 3, D = 4, Pad = 5;

    // After the start token the sequence can end at once (log p = -1.0) or begin A B C D, each step -0.4,
    // and end after D. The early end has the larger sum (-1.0 against -1.6 - 0.01) and the smaller mean per
    // token (-1.0 against about -0.32).
    private static Task<float[]> Script(List<long> prefix, CancellationToken _)
    {
        var lp = Enumerable.Repeat(-20f, 6).ToArray();
        var generated = prefix.Skip(1).ToList();
        switch (generated.Count)
        {
            case 0: lp[Eos] = -1.0f; lp[A] = -0.4f; break;
            case 1: lp[B] = -0.4f; break;
            case 2: lp[C] = -0.4f; break;
            case 3: lp[D] = -0.4f; break;
            default: lp[Eos] = -0.01f; break;
        }

        return Task.FromResult(lp);
    }

    [Fact]
    public async Task DefaultLengthPenalty_ScoresTheMeanPerToken_SoAnEarlyEndDoesNotWinOnFewerTerms()
    {
        var decoder = new BeamSearchDecoder(beamSize: 2, maxLength: 16, eosTokenId: Eos, padTokenId: Pad);

        var ids = await decoder.DecodeAsync([Pad], Script, TestContext.Current.CancellationToken);

        ids.Should().Equal(Pad, A, B, C, D, Eos);
    }

    [Fact]
    public async Task ZeroLengthPenalty_ScoresTheSum()
    {
        var decoder = new BeamSearchDecoder(beamSize: 2, maxLength: 16, eosTokenId: Eos, padTokenId: Pad, lengthPenalty: 0f);

        var ids = await decoder.DecodeAsync([Pad], Script, TestContext.Current.CancellationToken);

        ids.Should().Equal(Pad, Eos);
    }

    [Fact]
    public async Task PaddingTokenIsNeverOutput()
    {
        var decoder = new BeamSearchDecoder(beamSize: 2, maxLength: 4, eosTokenId: Eos, padTokenId: Pad);

        Task<float[]> PrefersPad(List<long> prefix, CancellationToken _)
        {
            var lp = Enumerable.Repeat(-20f, 6).ToArray();
            lp[Pad] = -0.01f;
            lp[prefix.Count < 3 ? A : Eos] = -0.5f;
            return Task.FromResult(lp);
        }

        var ids = await decoder.DecodeAsync([Pad], PrefersPad, TestContext.Current.CancellationToken);

        ids.Skip(1).Should().NotContain(Pad);
        ids.Should().Equal(Pad, A, A, Eos);
    }

    [Fact]
    public async Task AnEndBelowTheBestBeamSizeCandidates_DoesNotCompleteAHypothesis()
    {
        // Beam size 1: the end token is the second candidate at the first step, so it does not complete;
        // the search continues with A and ends after it.
        var decoder = new BeamSearchDecoder(beamSize: 1, maxLength: 8, eosTokenId: Eos, padTokenId: Pad);

        Task<float[]> Step(List<long> prefix, CancellationToken _)
        {
            var lp = Enumerable.Repeat(-20f, 6).ToArray();
            if (prefix.Count == 1) { lp[A] = -2.0f; lp[Eos] = -2.1f; }
            else lp[Eos] = -3.0f;
            return Task.FromResult(lp);
        }

        var ids = await decoder.DecodeAsync([Pad], Step, TestContext.Current.CancellationToken);

        ids.Should().Equal(Pad, A, Eos);
    }
}
