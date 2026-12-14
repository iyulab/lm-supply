using LMSupply.Inference;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace LMSupply.Translator.Decoding;

/// <summary>
/// Beam search decoding for sequence generation.
/// Maintains multiple hypotheses and selects the best overall sequences.
/// </summary>
internal sealed class BeamSearchDecoder
{

    private readonly int _beamSize;
    private readonly int _maxLength;
    private readonly int _eosTokenId;
    private readonly int _padTokenId;
    private readonly float _lengthPenalty;
    private readonly float _repetitionPenalty;

    /// <summary>
    /// Initializes a new instance of the BeamSearchDecoder.
    /// </summary>
    /// <param name="beamSize">Number of beams to maintain.</param>
    /// <param name="maxLength">Maximum output sequence length.</param>
    /// <param name="eosTokenId">End of sequence token ID.</param>
    /// <param name="padTokenId">Padding token ID.</param>
    /// <param name="lengthPenalty">Length penalty exponent (alpha): a finished hypothesis scores sum(log p) / length^alpha. 1.0 is the mean per token; larger values favor longer sequences, 0 sums without normalization.</param>
    /// <param name="repetitionPenalty">Repetition penalty factor. Values > 1.0 penalize repeated tokens.</param>
    public BeamSearchDecoder(
        int beamSize = 4,
        int maxLength = 512,
        int eosTokenId = 0,
        int padTokenId = 0,
        float lengthPenalty = 1.0f,
        float repetitionPenalty = 1.0f)
    {
        _beamSize = beamSize;
        _maxLength = maxLength;
        _eosTokenId = eosTokenId;
        _padTokenId = padTokenId;
        _lengthPenalty = lengthPenalty;
        _repetitionPenalty = repetitionPenalty;
    }

    /// <summary>
    /// Performs beam search decoding.
    /// </summary>
    /// <param name="encoderOutput">Encoder hidden states.</param>
    /// <param name="encoderAttentionMask">Encoder attention mask.</param>
    /// <param name="startTokenIds">Initial decoder input token IDs.</param>
    /// <param name="decoderSession">
    /// Decoder session. Each decode step runs through its recovery path: a provider crash or a hang
    /// inside one step moves the session to the next provider and retries that step — beam state is
    /// on the managed side, so the switch is transparent to the search.
    /// </param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>Best decoded sequence.</returns>
    public Task<long[]> DecodeAsync(
        DenseTensor<float> encoderOutput,
        long[] encoderAttentionMask,
        long[] startTokenIds,
        RecoverableOnnxSession decoderSession,
        CancellationToken cancellationToken = default)
    {
        // No KV caching: a merged export still needs use_cache_branch=false and a stand-in for every past input.
        // Metadata is identical on every provider, so reading it once is safe across recoveries.
        var noCacheInputs = new NoCacheDecoderInputs(decoderSession.Session.InputMetadata);

        return DecodeAsync(
            startTokenIds,
            (tokenIds, ct) => RunDecoderStepAsync(tokenIds, encoderOutput, encoderAttentionMask, noCacheInputs, decoderSession, ct),
            cancellationToken);
    }

    /// <summary>
    /// Beam search over a decoder step that returns the next token's log-probabilities for a prefix.
    /// Scoring follows the usual definition for sequence-to-sequence models: a hypothesis's score is the
    /// sum of its log-probabilities divided by (generated length)^lengthPenalty, where the generated length
    /// counts the end-of-sequence token and not the decoder start tokens. With the default penalty of 1.0
    /// that is the mean log-probability per token, so a hypothesis that ends early does not win only
    /// because it has fewer terms in its sum.
    /// </summary>
    internal async Task<long[]> DecodeAsync(
        long[] startTokenIds,
        Func<List<long>, CancellationToken, Task<float[]>> decoderStep,
        CancellationToken cancellationToken = default)
    {
        var promptLength = startTokenIds.Length;
        var running = new List<BeamHypothesis> { new(startTokenIds.ToList(), score: 0.0f) };
        var finished = new List<BeamHypothesis>();

        for (var generated = 0; generated < _maxLength && running.Count > 0; generated++)
        {
            cancellationToken.ThrowIfCancellationRequested();

            // Candidates over all running beams; the best 2 × beam size of them are kept, as in the
            // reference implementation, so that up to beam size of them can end and as many continue.
            var candidates = new List<(BeamHypothesis Parent, long TokenId, float Score)>();
            foreach (var beam in running)
            {
                var logProbs = await decoderStep(beam.TokenIds, cancellationToken);

                ApplyRepetitionPenalty(logProbs, beam.TokenIds);

                // The padding token is also the decoder start token of Marian models; it is never output.
                if (_padTokenId != _eosTokenId && _padTokenId >= 0 && _padTokenId < logProbs.Length)
                    logProbs[_padTokenId] = float.NegativeInfinity;

                foreach (var (tokenId, logProb) in GetTopK(logProbs, _beamSize * 2))
                    candidates.Add((beam, tokenId, beam.Score + logProb));
            }

            var next = new List<BeamHypothesis>(_beamSize);
            var rank = 0;
            foreach (var (parent, tokenId, score) in candidates.OrderByDescending(c => c.Score).Take(_beamSize * 2))
            {
                if (float.IsNegativeInfinity(score))
                    break;

                var tokenIds = new List<long>(parent.TokenIds) { tokenId };
                if (tokenId == _eosTokenId)
                {
                    // Only an end among the best beam-size candidates completes a hypothesis.
                    if (rank < _beamSize)
                        AddFinished(finished, new BeamHypothesis(tokenIds, Normalize(score, tokenIds.Count - promptLength)));
                }
                else if (next.Count < _beamSize)
                {
                    next.Add(new BeamHypothesis(tokenIds, score));
                }

                rank++;
            }

            running = next;

            // Stop when the pool of finished hypotheses is full and the best running one, scored at its
            // current length, cannot beat the worst finished one.
            if (finished.Count >= _beamSize && running.Count > 0)
            {
                var bestRunning = Normalize(running[0].Score, running[0].TokenIds.Count - promptLength);
                if (bestRunning <= finished.Min(b => b.Score))
                {
                    running.Clear();
                    break;
                }
            }
        }

        // Hypotheses still running at the length limit compete as if they had ended there.
        foreach (var beam in running)
        {
            var tokenIds = new List<long>(beam.TokenIds) { _eosTokenId };
            AddFinished(finished, new BeamHypothesis(tokenIds, Normalize(beam.Score, tokenIds.Count - promptLength)));
        }

        var best = finished.OrderByDescending(b => b.Score).FirstOrDefault();
        return best?.TokenIds.ToArray() ?? startTokenIds;
    }

    private void AddFinished(List<BeamHypothesis> finished, BeamHypothesis hypothesis)
    {
        finished.Add(hypothesis);
        if (finished.Count > _beamSize)
            finished.Remove(finished.MinBy(b => b.Score)!);
    }

    /// <summary>
    /// One bounded, recoverable decoder step. Returns the last position's log-probabilities.
    /// </summary>
    private static Task<float[]> RunDecoderStepAsync(
        List<long> inputIds,
        DenseTensor<float> encoderOutput,
        long[] encoderAttentionMask,
        NoCacheDecoderInputs noCacheInputs,
        RecoverableOnnxSession decoderSession,
        CancellationToken cancellationToken)
    {
        var decoderInputIds = new DenseTensor<long>(inputIds.ToArray(), [1, inputIds.Count]);
        var encoderAttention = new DenseTensor<long>(encoderAttentionMask, [1, encoderAttentionMask.Length]);

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input_ids", decoderInputIds),
            NamedOnnxValue.CreateFromTensor("encoder_attention_mask", encoderAttention),
            NamedOnnxValue.CreateFromTensor("encoder_hidden_states", encoderOutput)
        };

        noCacheInputs.AddTo(inputs);

        var lastPosition = inputIds.Count - 1;

        return decoderSession.RunWithRecoveryAsync((session, runOptions) =>
        {
            using var outputs = session.Run(inputs, [session.OutputNames[0]], runOptions);
            var logitsTensor = outputs[0].AsTensor<float>();

            // Get logits for last position
            var vocabSize = (int)logitsTensor.Dimensions[2];
            var logits = new float[vocabSize];

            for (int v = 0; v < vocabSize; v++)
            {
                logits[v] = logitsTensor[0, lastPosition, v];
            }

            // Convert to log probabilities (log softmax)
            var maxLogit = logits.Max();
            var expSum = logits.Select(x => MathF.Exp(x - maxLogit)).Sum();
            var logSumExp = maxLogit + MathF.Log(expSum);

            for (int i = 0; i < vocabSize; i++)
            {
                logits[i] = logits[i] - logSumExp;
            }

            return logits;
        }, cancellationToken: cancellationToken);
    }

    private void ApplyRepetitionPenalty(float[] logits, List<long> previousTokens)
    {
        if (_repetitionPenalty == 1.0f)
            return;

        var tokenSet = previousTokens.ToHashSet();

        foreach (var tokenId in tokenSet)
        {
            if (tokenId >= 0 && tokenId < logits.Length)
            {
                var idx = (int)tokenId;
                if (logits[idx] > 0)
                {
                    logits[idx] /= _repetitionPenalty;
                }
                else
                {
                    logits[idx] *= _repetitionPenalty;
                }
            }
        }
    }

    private float Normalize(float score, int generatedLength)
        => score / MathF.Pow(Math.Max(generatedLength, 1), _lengthPenalty);

    private static List<(long TokenId, float LogProb)> GetTopK(float[] logProbs, int k)
    {
        return logProbs
            .Select((prob, idx) => (TokenId: (long)idx, LogProb: prob))
            .OrderByDescending(x => x.LogProb)
            .Take(k)
            .ToList();
    }

    /// <summary>
    /// Represents a beam hypothesis during beam search.
    /// </summary>
    private sealed class BeamHypothesis
    {
        public List<long> TokenIds { get; }
        public float Score { get; }
        public BeamHypothesis(List<long> tokenIds, float score)
        {
            TokenIds = tokenIds;
            Score = score;
        }
    }
}
