using Microsoft.ML.OnnxRuntime;

namespace LMSupply.Transcriber.Decoding;

/// <summary>
/// The attention keys and values of the tokens decoded so far in one window, so that a step computes one token instead of
/// the whole prefix. The keys over the encoder output are computed once, by the first step.
/// </summary>
/// <remarks>
/// Held in main memory and tied to the session that computed it: after a provider switch the next step decodes the whole
/// prefix again and refills it. Not used while a GPU runs the decoder, where every step would copy the encoder's keys
/// and values (hundreds of megabytes for the large models) to the device.
/// </remarks>
internal sealed class WhisperDecoderCache : IDisposable
{
    private Dictionary<string, OrtValue> _past = [];
    private bool _running;

    /// <summary>The session that computed <see cref="Past"/>, or null when there is nothing to continue from.</summary>
    public InferenceSession? Session { get; private set; }

    /// <summary>By the name of the input that takes it.</summary>
    public IReadOnlyDictionary<string, OrtValue> Past => _past;

    public void BeginStep() => _running = true;

    /// <summary>Takes over what the step computed. A cached step returns only the decoder's own keys and values.</summary>
    public void EndStep(InferenceSession? session, Dictionary<string, OrtValue> present)
    {
        // Another session means that the previous one crashed or hung, and a hung call may still read its inputs: those are
        // left to the finalizer.
        var sameSession = ReferenceEquals(session, Session);
        foreach (var (name, value) in _past)
        {
            if (present.TryAdd(name, value))
                continue;
            if (sameSession)
                value.Dispose();
        }

        _past = present;
        Session = session;
        _running = false;
    }

    public void Dispose()
    {
        // A step that never ended (a timeout, a cancellation) may still be reading them.
        if (_running)
            return;

        foreach (var value in _past.Values)
            value.Dispose();
        _past = [];
        Session = null;
    }
}
